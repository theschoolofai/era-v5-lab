use ahash::{AHashMap, AHashSet};
use blake2::digest::consts::U8;
use blake2::{Blake2b, Digest};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader};

const MULTI_FLAG: u32 = 0x8000_0000;

#[pyclass]
pub struct FpIndex {
    tables: Vec<(usize, AHashMap<u64, u32>)>,
    overflow: Vec<Vec<u32>>,
}

impl FpIndex {
    #[inline]
    fn insert_owner(
        table: &mut AHashMap<u64, u32>,
        overflow: &mut Vec<Vec<u32>>,
        k: u64,
        idx: u32,
    ) {
        match table.get_mut(&k) {
            None => {
                table.insert(k, idx);
            }
            Some(slot) => {
                if (*slot & MULTI_FLAG) == 0 {
                    let prev = *slot;
                    let ov_idx = overflow.len() as u32;
                    overflow.push(vec![prev, idx]);
                    *slot = MULTI_FLAG | ov_idx;
                } else {
                    let ov_idx = (*slot & !MULTI_FLAG) as usize;
                    overflow[ov_idx].push(idx);
                }
            }
        }
    }
}

#[pymethods]
impl FpIndex {
    #[staticmethod]
    fn from_shards(shard_specs: Vec<(usize, String)>) -> PyResult<(Self, Vec<String>, Vec<usize>)> {
        let mut refs: Vec<String> = Vec::new();
        let mut size: Vec<usize> = Vec::new();
        let mut ref_index: AHashMap<String, u32> = AHashMap::new();
        let mut tables_map: HashMap<usize, AHashMap<u64, u32>> = HashMap::new();
        let mut overflow: Vec<Vec<u32>> = Vec::new();

        for (length, path) in shard_specs {
            let table = tables_map.entry(length).or_default();
            let file = File::open(&path)
                .map_err(|e| PyValueError::new_err(format!("cannot open {path}: {e}")))?;
            let mut reader = BufReader::with_capacity(256 * 1024, file);
            let mut line = String::new();
            while reader
                .read_line(&mut line)
                .map_err(|e| PyValueError::new_err(format!("read error in {path}: {e}")))?
                > 0
            {
                let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
                if let Some((ref_str, hs_str)) = trimmed.split_once('\t') {
                    let idx = if let Some(&existing) = ref_index.get(ref_str) {
                        existing
                    } else {
                        let new_idx = refs.len() as u32;
                        let owned = ref_str.to_string();
                        refs.push(owned.clone());
                        size.push(0);
                        ref_index.insert(owned, new_idx);
                        new_idx
                    };
                    let mut count = 0usize;
                    for h in hs_str.split(' ') {
                        if h.is_empty() {
                            continue;
                        }
                        let k = u64::from_str_radix(h, 16)
                            .map_err(|e| PyValueError::new_err(format!("bad hex {h}: {e}")))?;
                        Self::insert_owner(table, &mut overflow, k, idx);
                        count += 1;
                    }
                    size[idx as usize] += count;
                }
                line.clear();
            }
        }

        let mut tables: Vec<(usize, AHashMap<u64, u32>)> = tables_map.into_iter().collect();
        tables.sort_by_key(|(n, _)| *n);

        Ok((Self { tables, overflow }, refs, size))
    }

    fn check_words(&self, py: Python<'_>, words: Vec<(String, usize)>) -> Vec<(usize, usize, usize)> {
        py.allow_threads(|| {
            if words.is_empty() {
                return Vec::new();
            }
            let total_bytes: usize = words.iter().map(|(w, _)| w.len() + 1).sum();
            let mut buf = Vec::with_capacity(total_bytes);
            let mut starts = Vec::with_capacity(words.len());
            let mut ends = Vec::with_capacity(words.len());

            for (idx, (w, _)) in words.iter().enumerate() {
                if idx > 0 {
                    buf.push(b' ');
                }
                starts.push(buf.len());
                buf.extend_from_slice(w.as_bytes());
                ends.push(buf.len());
            }

            let mut matched: AHashMap<u32, usize> = AHashMap::new();
            let mut first: AHashMap<u32, usize> = AHashMap::new();
            let mut seen: AHashSet<u64> = AHashSet::new();

            for (n, table) in &self.tables {
                if *n == 0 || words.len() < *n {
                    continue;
                }
                seen.clear();
                let limit = words.len() - *n + 1;
                for i in 0..limit {
                    let j = i + *n - 1;
                    let digest = Blake2b::<U8>::digest(&buf[starts[i]..ends[j]]);
                    let k = u64::from_be_bytes(digest.into());
                    if let Some(&slot) = table.get(&k) {
                        if !seen.insert(k) {
                            continue;
                        }
                        let off = words[i].1;
                        if (slot & MULTI_FLAG) == 0 {
                            *matched.entry(slot).or_insert(0) += 1;
                            first
                                .entry(slot)
                                .and_modify(|v| {
                                    if off < *v {
                                        *v = off;
                                    }
                                })
                                .or_insert(off);
                        } else {
                            let ov_idx = (slot & !MULTI_FLAG) as usize;
                            for &idx in &self.overflow[ov_idx] {
                                *matched.entry(idx).or_insert(0) += 1;
                                first
                                    .entry(idx)
                                    .and_modify(|v| {
                                        if off < *v {
                                            *v = off;
                                        }
                                    })
                                    .or_insert(off);
                            }
                        }
                    }
                }
            }

            matched
                .into_iter()
                .map(|(idx, c)| (idx as usize, c, first[&idx]))
                .collect()
        })
    }

    fn export_owner(&self) -> HashMap<usize, Vec<(u64, Vec<usize>)>> {
        let mut out = HashMap::with_capacity(self.tables.len());
        for (n, table) in &self.tables {
            let mut entries = Vec::with_capacity(table.len());
            for (&k, &slot) in table {
                if (slot & MULTI_FLAG) == 0 {
                    entries.push((k, vec![slot as usize]));
                } else {
                    let ov_idx = (slot & !MULTI_FLAG) as usize;
                    let idxs = self.overflow[ov_idx].iter().map(|&x| x as usize).collect();
                    entries.push((k, idxs));
                }
            }
            out.insert(*n, entries);
        }
        out
    }
}

#[pymodule]
fn fpset_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<FpIndex>()?;
    Ok(())
}
