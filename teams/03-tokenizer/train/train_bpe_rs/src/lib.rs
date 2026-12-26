use ahash::{AHashMap, AHashSet};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use std::cmp::Ordering;
use std::collections::BinaryHeap;

#[derive(Clone, Copy, Eq, PartialEq)]
struct HeapEntry {
    count: i64,
    a: u32,
    b: u32,
}

impl Ord for HeapEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        // Max count first; tie-break by smallest a, then smallest b (matches Python (-c, a, b)).
        self.count
            .cmp(&other.count)
            .then_with(|| other.a.cmp(&self.a))
            .then_with(|| other.b.cmp(&self.b))
    }
}

impl PartialOrd for HeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[inline]
fn pack_pair(a: u32, b: u32) -> u64 {
    ((a as u64) << 32) | (b as u64)
}

#[inline]
fn unpack_pair(p: u64) -> (u32, u32) {
    ((p >> 32) as u32, p as u32)
}

#[inline]
fn script_range(script: &str) -> Option<(u32, u32)> {
    match script {
        "Devanagari" => Some((0x0900, 0x097F)),
        "Bengali" => Some((0x0980, 0x09FF)),
        "Gurmukhi" => Some((0x0A00, 0x0A7F)),
        "Gujarati" => Some((0x0A80, 0x0AFF)),
        "Oriya" => Some((0x0B00, 0x0B7F)),
        "Tamil" => Some((0x0B80, 0x0BFF)),
        "Telugu" => Some((0x0C00, 0x0C7F)),
        "Kannada" => Some((0x0C80, 0x0CFF)),
        "Malayalam" => Some((0x0D00, 0x0D7F)),
        "Sinhala" => Some((0x0D80, 0x0DFF)),
        "Arabic" => Some((0x0600, 0x06FF)),
        _ => None,
    }
}

#[inline]
fn fast_only_script_or_ascii(bytes: &[u8], range: Option<(u32, u32)>) -> bool {
    let Ok(s) = std::str::from_utf8(bytes) else {
        return false;
    };
    let Some((lo, hi)) = range else {
        return false;
    };
    for ch in s.chars() {
        let cp = ch as u32;
        if cp < 0x80 && !ch.is_ascii_alphabetic() {
            continue;
        }
        if cp < lo || cp > hi {
            return false;
        }
    }
    true
}

#[pyfunction]
fn learn_merges_rs(
    py: Python<'_>,
    mut words: Vec<Vec<u32>>,
    freqs: Vec<i64>,
    id_bytes_in: Vec<(u32, Vec<u8>)>,
    vocab_bytes_in: Vec<Vec<u8>>,
    script: String,
    max_bytes: usize,
    new_ids: Vec<u32>,
    scripts_of_fn: PyObject,
) -> PyResult<(Vec<(u32, u32, u32, i64)>, Vec<(u32, Vec<u8>)>)> {
    let n_merges = new_ids.len();
    let range = script_range(&script);

    let mut id_bytes: AHashMap<u32, Vec<u8>> = id_bytes_in.into_iter().collect();
    let mut vocab_bytes: AHashSet<Vec<u8>> = vocab_bytes_in.into_iter().collect();

    let mut pair_count: AHashMap<u64, i64> = AHashMap::new();
    let mut pair_words: AHashMap<u64, AHashSet<usize>> = AHashMap::new();

    for (wi, w) in words.iter().enumerate() {
        if w.len() < 2 {
            continue;
        }
        let f = freqs[wi];
        for win in w.windows(2) {
            let p = pack_pair(win[0], win[1]);
            *pair_count.entry(p).or_insert(0) += f;
            pair_words.entry(p).or_default().insert(wi);
        }
    }

    let mut heap: BinaryHeap<HeapEntry> = pair_count
        .iter()
        .map(|(&p, &c)| {
            let (a, b) = unpack_pair(p);
            HeapEntry { count: c, a, b }
        })
        .collect();

    let mut banned: AHashSet<u64> = AHashSet::new();
    let mut merges: Vec<(u32, u32, u32, i64)> = Vec::with_capacity(n_merges);
    let mut new_id_bytes: Vec<(u32, Vec<u8>)> = Vec::with_capacity(n_merges);
    let mut touched: AHashSet<u64> = AHashSet::new();
    let mut id_idx = 0usize;

    while merges.len() < n_merges {
        let Some(entry) = heap.pop() else {
            return Err(PyRuntimeError::new_err(format!(
                "ERROR: {script} ran out of pairs after {} merges; lower its slots or add corpus.",
                merges.len()
            )));
        };
        let p = pack_pair(entry.a, entry.b);
        if entry.count <= 0 || banned.contains(&p) {
            continue;
        }
        let cur_c = pair_count.get(&p).copied().unwrap_or(0);
        if entry.count != cur_c {
            continue;
        }

        let ba = &id_bytes[&entry.a];
        let bb = &id_bytes[&entry.b];
        if ba.len() + bb.len() > max_bytes {
            banned.insert(p);
            continue;
        }
        let mut new_tok = Vec::with_capacity(ba.len() + bb.len());
        new_tok.extend_from_slice(ba);
        new_tok.extend_from_slice(bb);

        if vocab_bytes.contains(&new_tok) {
            banned.insert(p);
            continue;
        }

        if !fast_only_script_or_ascii(&new_tok, range) {
            let py_b = PyBytes::new(py, &new_tok);
            let extra: bool = scripts_of_fn.call1(py, (py_b,))?.extract(py)?;
            if extra {
                banned.insert(p);
                continue;
            }
        }

        let nid = new_ids[id_idx];
        id_idx += 1;
        id_bytes.insert(nid, new_tok.clone());
        vocab_bytes.insert(new_tok.clone());
        new_id_bytes.push((nid, new_tok));
        merges.push((entry.a, entry.b, nid, entry.count));

        touched.clear();
        if let Some(wis) = pair_words.remove(&p) {
            for wi in wis {
                let w = &words[wi];
                if w.len() < 2 {
                    continue;
                }
                let mut out = Vec::with_capacity(w.len());
                let mut i = 0usize;
                let mut hit = false;
                while i < w.len() {
                    if i + 1 < w.len() && w[i] == entry.a && w[i + 1] == entry.b {
                        out.push(nid);
                        i += 2;
                        hit = true;
                    } else {
                        out.push(w[i]);
                        i += 1;
                    }
                }
                if !hit {
                    continue;
                }
                let f = freqs[wi];
                for win in w.windows(2) {
                    let op = pack_pair(win[0], win[1]);
                    if let Some(c) = pair_count.get_mut(&op) {
                        *c -= f;
                    }
                    touched.insert(op);
                }
                for win in out.windows(2) {
                    let np = pack_pair(win[0], win[1]);
                    *pair_count.entry(np).or_insert(0) += f;
                    pair_words.entry(np).or_default().insert(wi);
                    touched.insert(np);
                }
                words[wi] = out;
            }
        }
        pair_count.remove(&p);
        for &tp in &touched {
            if let Some(&c) = pair_count.get(&tp) {
                if c > 0 {
                    let (ta, tb) = unpack_pair(tp);
                    heap.push(HeapEntry {
                        count: c,
                        a: ta,
                        b: tb,
                    });
                }
            }
        }
    }

    Ok((merges, new_id_bytes))
}

#[pymodule]
fn train_bpe_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(learn_merges_rs, m)?)?;
    Ok(())
}
