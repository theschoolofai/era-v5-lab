use pyo3::prelude::*;
use rayon::prelude::*;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use unicode_normalization::UnicodeNormalization;

#[inline]
fn is_py_whitespace(c: char) -> bool {
    // Python str.split() splits on Unicode White_Space plus ASCII U+001C..=U+001F.
    c.is_whitespace() || matches!(c, '\u{001c}'..='\u{001f}')
}

#[inline]
fn exact_key_bytes(text: &str) -> [u8; 32] {
    let nfc: String = text.nfc().collect();
    let mut hasher = Sha256::new();
    let mut first = true;
    for part in nfc.split(is_py_whitespace).filter(|s| !s.is_empty()) {
        if !first {
            hasher.update(b" ");
        }
        first = false;
        hasher.update(part.as_bytes());
    }
    hasher.finalize().into()
}

#[inline]
fn extract_words(text: &str) -> Vec<String> {
    let nfc_lower: String = text.nfc().flat_map(|c| c.to_lowercase()).collect();
    let mut words = Vec::new();
    let bytes = nfc_lower.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_lowercase() || bytes[i].is_ascii_digit() {
            let start = i;
            i += 1;
            while i < bytes.len() && (bytes[i].is_ascii_lowercase() || bytes[i].is_ascii_digit()) {
                i += 1;
            }
            words.push(nfc_lower[start..i].to_string());
        } else {
            i += 1;
        }
    }
    words
}

#[inline]
fn norm_key_bytes(words: &[String]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    for (idx, w) in words.iter().enumerate() {
        if idx > 0 {
            hasher.update(b" ");
        }
        hasher.update(w.as_bytes());
    }
    hasher.finalize().into()
}

#[inline]
fn write_shingle_bytes(window: &[String], buf: &mut Vec<u8>) {
    // 0xFF separator is impossible in [a-z0-9]+, making the byte representation unambiguous.
    buf.clear();
    for (idx, w) in window.iter().enumerate() {
        if idx > 0 {
            buf.push(0xff);
        }
        buf.extend_from_slice(w.as_bytes());
    }
}

#[inline]
fn unique_shingles(words: &[String], n: usize) -> Vec<Box<[u8]>> {
    if n == 0 || words.len() < n {
        return Vec::new();
    }
    let count = words.len() - n + 1;
    let mut seen: HashSet<Box<[u8]>> = HashSet::with_capacity(count);
    let mut out = Vec::with_capacity(count);
    let mut buf = Vec::new();
    for w in words.windows(n) {
        write_shingle_bytes(w, &mut buf);
        if !seen.contains(buf.as_slice()) {
            let boxed: Box<[u8]> = buf.as_slice().into();
            seen.insert(boxed.clone());
            out.push(boxed);
        }
    }
    out
}

#[pyfunction]
fn match_overlap(
    py: Python<'_>,
    rl_texts: Vec<String>,
    pack_texts: Vec<String>,
    n: usize,
    confirm: f64,
    possible: f64,
    low: f64,
) -> PyResult<Vec<(usize, usize, u8, f64)>> {
    if rl_texts.is_empty() || pack_texts.is_empty() {
        return Ok(Vec::new());
    }

    let results = py.allow_threads(move || {
        // Build RL indices in parallel, then merge into an interned posting list.
        let rl_prepped: Vec<(usize, [u8; 32], [u8; 32], Vec<Box<[u8]>>)> = rl_texts
            .par_iter()
            .enumerate()
            .map(|(idx, text)| {
                let ek = exact_key_bytes(text);
                let w = extract_words(text);
                let nk = norm_key_bytes(&w);
                let sh = unique_shingles(&w, n);
                (idx, ek, nk, sh)
            })
            .collect();

        let mut rl_exact: HashMap<[u8; 32], Vec<usize>> = HashMap::with_capacity(rl_prepped.len());
        let mut rl_norm: HashMap<[u8; 32], Vec<usize>> = HashMap::with_capacity(rl_prepped.len());
        let mut rl_sh_len: Vec<usize> = vec![0; rl_prepped.len()];
        let mut shingle_to_id: HashMap<Box<[u8]>, u32> = HashMap::new();
        let mut index: Vec<Vec<usize>> = Vec::new();

        for (idx, ek, nk, sh) in rl_prepped {
            rl_exact.entry(ek).or_default().push(idx);
            rl_norm.entry(nk).or_default().push(idx);
            rl_sh_len[idx] = sh.len();
            for s in sh {
                let sid = match shingle_to_id.get(&s) {
                    Some(&id) => id,
                    None => {
                        let id = index.len() as u32;
                        index.push(Vec::new());
                        shingle_to_id.insert(s, id);
                        id
                    }
                };
                index[sid as usize].push(idx);
            }
        }

        // Match pack items in parallel.
        pack_texts
            .par_iter()
            .enumerate()
            .flat_map_iter(|(pk_idx, text)| {
                let ek = exact_key_bytes(text);
                let w = extract_words(text);
                let nk = norm_key_bytes(&w);

                let mut matched_rl: HashMap<usize, (u8, f64)> = HashMap::new();
                if let Some(rids) = rl_exact.get(&ek) {
                    for &rid in rids {
                        matched_rl.insert(rid, (0, 1.0));
                    }
                }
                if let Some(rids) = rl_norm.get(&nk) {
                    for &rid in rids {
                        matched_rl.entry(rid).or_insert((1, 1.0));
                    }
                }

                if n > 0 && w.len() >= n {
                    let mut buf = Vec::new();
                    let mut seen_sids: HashSet<u32> = HashSet::new();
                    for win in w.windows(n) {
                        write_shingle_bytes(win, &mut buf);
                        if let Some(&sid) = shingle_to_id.get(buf.as_slice()) {
                            seen_sids.insert(sid);
                        }
                    }
                    if !seen_sids.is_empty() {
                        let mut hits: HashMap<usize, usize> = HashMap::new();
                        for sid in seen_sids {
                            for &rid in &index[sid as usize] {
                                *hits.entry(rid).or_insert(0) += 1;
                            }
                        }
                        for (rid, h) in hits {
                            if matched_rl.contains_key(&rid) {
                                continue;
                            }
                            let cov = h as f64 / rl_sh_len[rid] as f64;
                            if cov >= confirm {
                                matched_rl.insert(rid, (2, cov));
                            } else if cov >= possible {
                                matched_rl.insert(rid, (3, cov));
                            } else if cov >= low {
                                matched_rl.insert(rid, (4, cov));
                            }
                        }
                    }
                }

                matched_rl
                    .into_iter()
                    .map(move |(rid, (tier, cov))| (rid, pk_idx, tier, cov))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>()
    });

    Ok(results)
}

#[pymodule]
fn cross_stage_overlap_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(match_overlap, m)?)?;
    Ok(())
}
