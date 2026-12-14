use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use unicode_normalization::UnicodeNormalization;

#[inline]
fn exact_key_bytes(text: &str) -> [u8; 32] {
    let nfc: String = text.nfc().collect();
    let mut hasher = Sha256::new();
    let mut first = true;
    for part in nfc.split_whitespace() {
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
fn shingle_hash(window: &[String]) -> u128 {
    // 128-bit FNV-1a with 0xFF word separator (impossible in [a-z0-9]+).
    const FNV_OFFSET: u128 = 0x6c62272e07bb014262b821756295c58d;
    const FNV_PRIME: u128 = 0x0000000001000000000000000000013b;
    let mut h = FNV_OFFSET;
    for (idx, w) in window.iter().enumerate() {
        if idx > 0 {
            h ^= 0xff;
            h = h.wrapping_mul(FNV_PRIME);
        }
        for &b in w.as_bytes() {
            h ^= b as u128;
            h = h.wrapping_mul(FNV_PRIME);
        }
    }
    h
}

#[inline]
fn unique_shingles(words: &[String], n: usize) -> Vec<u128> {
    if n == 0 || words.len() < n {
        return Vec::new();
    }
    let count = words.len() - n + 1;
    let mut seen = HashSet::with_capacity(count);
    let mut out = Vec::with_capacity(count);
    for w in words.windows(n) {
        let h = shingle_hash(w);
        if seen.insert(h) {
            out.push(h);
        }
    }
    out
}

#[pyfunction]
fn match_overlap(
    py: Python<'_>,
    rl: Bound<'_, PyDict>,
    pack: Bound<'_, PyDict>,
    n: usize,
    confirm: f64,
    possible: f64,
    low: f64,
) -> PyResult<Vec<(usize, usize, u8, f64)>> {
    let mut rl_items: Vec<(usize, String)> = Vec::with_capacity(rl.len());
    for (idx, (_k, v)) in rl.iter().enumerate() {
        rl_items.push((idx, v.extract::<String>()?));
    }
    let mut pack_items: Vec<(usize, String)> = Vec::with_capacity(pack.len());
    for (idx, (_k, v)) in pack.iter().enumerate() {
        pack_items.push((idx, v.extract::<String>()?));
    }

    let results = py.allow_threads(move || {
        // Build RL indices in parallel, then merge.
        let rl_prepped: Vec<(usize, [u8; 32], [u8; 32], Vec<u128>)> = rl_items
            .par_iter()
            .map(|(idx, text)| {
                let ek = exact_key_bytes(text);
                let w = extract_words(text);
                let nk = norm_key_bytes(&w);
                let sh = unique_shingles(&w, n);
                (*idx, ek, nk, sh)
            })
            .collect();

        let mut rl_exact: HashMap<[u8; 32], Vec<usize>> = HashMap::with_capacity(rl_prepped.len());
        let mut rl_norm: HashMap<[u8; 32], Vec<usize>> = HashMap::with_capacity(rl_prepped.len());
        let mut rl_sh_len: Vec<usize> = vec![0; rl_prepped.len()];
        let mut index: HashMap<u128, Vec<usize>> = HashMap::new();

        for (idx, ek, nk, sh) in rl_prepped {
            rl_exact.entry(ek).or_default().push(idx);
            rl_norm.entry(nk).or_default().push(idx);
            rl_sh_len[idx] = sh.len();
            for h in sh {
                index.entry(h).or_default().push(idx);
            }
        }

        // Match pack items in parallel.
        pack_items
            .par_iter()
            .flat_map_iter(|(pk_idx, text)| {
                let ek = exact_key_bytes(text);
                let w = extract_words(text);
                let nk = norm_key_bytes(&w);
                let sh = unique_shingles(&w, n);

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
                let mut hits: HashMap<usize, usize> = HashMap::new();
                for h in sh {
                    if let Some(rids) = index.get(&h) {
                        for &rid in rids {
                            *hits.entry(rid).or_insert(0) += 1;
                        }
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
                matched_rl
                    .into_iter()
                    .map(move |(rid, (tier, cov))| (rid, *pk_idx, tier, cov))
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
