mod casefold_table;

use blake2::digest::{Update, VariableOutput};
use blake2::Blake2bVar;
use casefold_table::{CASEFOLD, DECIMAL_RANGES};
use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use sha2::{Digest, Sha256};
use unicode_normalization::UnicodeNormalization;

const POSITION: [u64; 8] = [
    0x9E3779B97F4A7C15,
    0xC2B2AE3D27D4EB4F,
    0x165667B19E3779F9,
    0xD6E8FEB86659FD93,
    0xFF51AFD7ED558CCD,
    0xC4CEB9FE1A85EC53,
    0x27D4EB2F165667C5,
    0x94D049BB133111EB,
];

#[inline(always)]
fn sipround(v0: &mut u64, v1: &mut u64, v2: &mut u64, v3: &mut u64) {
    *v0 = v0.wrapping_add(*v1);
    *v1 = v1.rotate_left(13);
    *v1 ^= *v0;
    *v0 = v0.rotate_left(32);
    *v2 = v2.wrapping_add(*v3);
    *v3 = v3.rotate_left(16);
    *v3 ^= *v2;
    *v0 = v0.wrapping_add(*v3);
    *v3 = v3.rotate_left(21);
    *v3 ^= *v0;
    *v2 = v2.wrapping_add(*v1);
    *v1 = v1.rotate_left(17);
    *v1 ^= *v2;
    *v2 = v2.rotate_left(32);
}

/// SipHash-2-4 with pandas default key `b"0123456789123456"`.
#[inline]
fn siphash24_pandas(data: &[u8]) -> u64 {
    let k0 = u64::from_le_bytes(*b"01234567");
    let k1 = u64::from_le_bytes(*b"89123456");
    let mut v0 = k0 ^ 0x736f6d6570736575;
    let mut v1 = k1 ^ 0x646f72616e646f6d;
    let mut v2 = k0 ^ 0x6c7967656e657261;
    let mut v3 = k1 ^ 0x7465646279746573;

    let mut i = 0;
    while i + 8 <= data.len() {
        let m = u64::from_le_bytes(data[i..i + 8].try_into().unwrap());
        v3 ^= m;
        sipround(&mut v0, &mut v1, &mut v2, &mut v3);
        sipround(&mut v0, &mut v1, &mut v2, &mut v3);
        v0 ^= m;
        i += 8;
    }

    let mut last = ((data.len() as u64) & 0xff) << 56;
    let rem = &data[i..];
    for (idx, &b) in rem.iter().enumerate() {
        last |= (b as u64) << (idx * 8);
    }
    v3 ^= last;
    sipround(&mut v0, &mut v1, &mut v2, &mut v3);
    sipround(&mut v0, &mut v1, &mut v2, &mut v3);
    v0 ^= last;

    v2 ^= 0xff;
    for _ in 0..4 {
        sipround(&mut v0, &mut v1, &mut v2, &mut v3);
    }
    v0 ^ v1 ^ v2 ^ v3
}

#[inline(always)]
fn splitmix64(mut z: u64) -> u64 {
    z ^= z >> 30;
    z = z.wrapping_mul(0xBF58476D1CE4E5B9);
    z ^= z >> 27;
    z = z.wrapping_mul(0x94D049BB133111EB);
    z ^= z >> 31;
    z
}

fn gram_hashes_bytes(units: &[&str], k: usize) -> Vec<u8> {
    if k == 0 || units.len() < k || k > POSITION.len() {
        return Vec::new();
    }
    let n = units.len() - k + 1;
    let hashes: Vec<u64> = units.iter().map(|u| siphash24_pandas(u.as_bytes())).collect();
    let mut grams = Vec::with_capacity(n);
    for i in 0..n {
        let mut z = 0u64;
        for j in 0..k {
            z = z.wrapping_add(hashes[i + j].wrapping_mul(POSITION[j]));
        }
        grams.push(splitmix64(z));
    }
    grams.sort_unstable();
    grams.dedup();
    let mut out = Vec::with_capacity(grams.len() * 8);
    for g in grams {
        out.extend_from_slice(&g.to_le_bytes());
    }
    out
}

fn shingles_u64(key: &str, k: usize) -> (Vec<u64>, usize) {
    if key.is_empty() {
        return (Vec::new(), 0);
    }
    let words: Vec<&str> = key.split(' ').collect();
    let n_words = words.len();
    let bytes = if n_words >= k {
        gram_hashes_bytes(&words, k)
    } else {
        gram_hashes_bytes(&[key], 1)
    };
    let mut u64s = Vec::with_capacity(bytes.len() / 8);
    for chunk in bytes.chunks_exact(8) {
        u64s.push(u64::from_le_bytes(chunk.try_into().unwrap()));
    }
    (u64s, n_words)
}

#[inline(always)]
fn is_decimal_digit(ch: char) -> bool {
    if ch.is_ascii() {
        return ch.is_ascii_digit();
    }
    let cp = ch as u32;
    DECIMAL_RANGES
        .binary_search_by(|&(a, b)| {
            if cp < a {
                std::cmp::Ordering::Greater
            } else if cp > b {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_ok()
}

fn numbers_digest_bytes(key: &str) -> [u8; 16] {
    let chars: Vec<(usize, char)> = key.char_indices().collect();
    let n = chars.len();
    let mut counts: FxHashMap<&str, usize> = FxHashMap::default();
    let mut i = 0;
    while i < n {
        let ch = chars[i].1;
        let has_sign = ch == '+' || ch == '-' || ch == '−';
        let start_idx = i;
        let mut j = if has_sign { i + 1 } else { i };
        if j >= n {
            break;
        }
        let mut matched = false;
        if is_decimal_digit(chars[j].1) {
            matched = true;
            while j < n && is_decimal_digit(chars[j].1) {
                j += 1;
            }
            while j + 1 < n
                && (chars[j].1 == '.' || chars[j].1 == ',')
                && is_decimal_digit(chars[j + 1].1)
            {
                j += 1;
                while j < n && is_decimal_digit(chars[j].1) {
                    j += 1;
                }
            }
        } else if chars[j].1 == '.' && j + 1 < n && is_decimal_digit(chars[j + 1].1) {
            matched = true;
            j += 1;
            while j < n && is_decimal_digit(chars[j].1) {
                j += 1;
            }
        }

        if matched {
            if j + 1 < n && (chars[j].1 == 'e' || chars[j].1 == 'E') {
                let mut k = j + 1;
                if k < n && (chars[k].1 == '+' || chars[k].1 == '-') {
                    k += 1;
                }
                if k < n && is_decimal_digit(chars[k].1) {
                    j = k;
                    while j < n && is_decimal_digit(chars[j].1) {
                        j += 1;
                    }
                }
            }
            let b_start = chars[start_idx].0;
            let b_end = if j < n { chars[j].0 } else { key.len() };
            *counts.entry(&key[b_start..b_end]).or_insert(0) += 1;
            i = j;
        } else {
            i += 1;
        }
    }

    let mut items: Vec<(&str, usize)> = counts.into_iter().collect();
    items.sort_unstable_by(|a, b| a.0.cmp(b.0));

    let mut json = String::with_capacity(2 + items.len() * 12);
    json.push('[');
    for (idx, (num, cnt)) in items.iter().enumerate() {
        if idx > 0 {
            json.push(',');
        }
        json.push_str("[\"");
        for ch in num.chars() {
            if ch.is_ascii() {
                json.push(ch);
            } else {
                let cp = ch as u32;
                if cp <= 0xFFFF {
                    use std::fmt::Write;
                    let _ = write!(json, "\\u{:04x}", cp);
                } else {
                    let cp2 = cp - 0x10000;
                    let hi = 0xD800 + (cp2 >> 10);
                    let lo = 0xDC00 + (cp2 & 0x3FF);
                    use std::fmt::Write;
                    let _ = write!(json, "\\u{:04x}\\u{:04x}", hi, lo);
                }
            }
        }
        json.push_str("\",");
        json.push_str(&cnt.to_string());
        json.push(']');
    }
    json.push(']');

    let mut hasher = Blake2bVar::new(16).unwrap();
    hasher.update(json.as_bytes());
    let mut out = [0u8; 16];
    hasher.finalize_variable(&mut out).unwrap();
    out
}

#[inline(always)]
fn py_casefold_char(ch: char, out: &mut String) {
    if ch.is_ascii() {
        out.push(ch.to_ascii_lowercase());
        return;
    }
    let cp = ch as u32;
    match CASEFOLD.binary_search_by_key(&cp, |&(k, _)| k) {
        Ok(idx) => out.push_str(CASEFOLD[idx].1),
        Err(_) => out.push(ch),
    }
}

#[inline(always)]
fn is_a1_or_a2(ch: char) -> bool {
    let cp = ch as u32;
    // A2 controls (except \t=0x09, \n=0x0A, \r=0x0D handled before)
    (cp <= 0x08)
        || (cp == 0x0B || cp == 0x0C)
        || (0x0E..=0x1F).contains(&cp)
        || (0x7F..=0x9F).contains(&cp)
        // A1 invisible chars
        || cp == 0x200B
        || cp == 0xFEFF
        || cp == 0x00AD
        || (0x202A..=0x202E).contains(&cp)
        || (0x2066..=0x2069).contains(&cp)
}

#[inline(always)]
fn is_compat_fold(ch: char) -> bool {
    let cp = ch as u32;
    (0xFB00..=0xFB06).contains(&cp)
        || (0xFF01..=0xFF5E).contains(&cp)
        || (0x00BC..=0x00BE).contains(&cp)
        || (0x2150..=0x215F).contains(&cp)
        || cp == 0x2189
        || (0xFB50..=0xFDFF).contains(&cp)
        || (0xFE70..=0xFEFF).contains(&cp)
}

/// Returns `None` if an uncommon HTML named entity `&name;` is encountered (rare fallback to Python).
fn h1_key_inner(text: &str) -> Option<String> {
    // Fast ASCII path
    if text.is_ascii() && !text.contains('&') {
        let mut out = String::with_capacity(text.len());
        let mut in_space = true;
        for &b in text.as_bytes() {
            if b <= 0x08 || b == 0x0B || b == 0x0C || (0x0E..=0x1F).contains(&b) || b == 0x7F {
                continue;
            }
            if b == b' ' || b == b'\t' || b == b'\n' || b == b'\r' {
                if !in_space {
                    out.push(' ');
                    in_space = true;
                }
            } else {
                out.push((b as char).to_ascii_lowercase());
                in_space = false;
            }
        }
        if out.ends_with(' ') {
            out.pop();
        }
        return Some(out);
    }

    // Check for HTML entities &...;
    if text.contains('&') {
        let bytes = text.as_bytes();
        for i in 0..bytes.len() {
            if bytes[i] == b'&' {
                // Scan for ';'
                let mut j = i + 1;
                while j < bytes.len() && j - i <= 32 {
                    if bytes[j] == b';' {
                        // Found &...; - if it matches &(#...|#[xX]...|[A-Za-z][A-Za-z0-9]*);
                        let inner = &bytes[i + 1..j];
                        if !inner.is_empty()
                            && (inner[0] == b'#'
                                || (inner[0].is_ascii_alphabetic()
                                    && inner.iter().all(|c| c.is_ascii_alphanumeric())))
                        {
                            return None;
                        }
                        break;
                    }
                    j += 1;
                }
            }
        }
    }

    // Step 1: \r\n / \r -> \n, strip A2 & A1
    let mut s1 = String::with_capacity(text.len());
    let mut prev_cr = false;
    for ch in text.chars() {
        if ch == '\r' {
            s1.push('\n');
            prev_cr = true;
            continue;
        }
        if prev_cr && ch == '\n' {
            prev_cr = false;
            continue;
        }
        prev_cr = false;
        if !is_a1_or_a2(ch) {
            s1.push(ch);
        }
    }

    // Step 2: NFC -> atomic ZWJ -> compat folds -> casefold -> NFKC -> casefold -> whitespace collapse
    let nfc1: String = s1.nfc().collect();
    let nfc1 = nfc1
        .replace("\u{0d23}\u{0d4d}\u{200d}", "\u{0d7a}")
        .replace("\u{0d28}\u{0d4d}\u{200d}", "\u{0d7b}")
        .replace("\u{0d30}\u{0d4d}\u{200d}", "\u{0d7c}")
        .replace("\u{0d32}\u{0d4d}\u{200d}", "\u{0d7d}")
        .replace("\u{0d33}\u{0d4d}\u{200d}", "\u{0d7e}")
        .replace("\u{0d15}\u{0d4d}\u{200d}", "\u{0d7f}")
        .replace("\u{09a4}\u{09cd}\u{200d}", "\u{09ce}");

    let mut folded = String::with_capacity(nfc1.len());
    for ch in nfc1.chars() {
        if is_compat_fold(ch) {
            for c2 in ch.nfkc() {
                folded.push(c2);
            }
        } else {
            folded.push(ch);
        }
    }

    let mut cf1 = String::with_capacity(folded.len());
    for ch in folded.chars() {
        py_casefold_char(ch, &mut cf1);
    }
    let nfkc_str: String = cf1.nfkc().collect();
    let mut cf2 = String::with_capacity(nfkc_str.len());
    for ch in nfkc_str.chars() {
        py_casefold_char(ch, &mut cf2);
    }

    let mut out = String::with_capacity(cf2.len());
    for part in cf2.split_whitespace() {
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(part);
    }
    Some(out)
}

fn signature_inner(shingles: &[u64], a: &[u64], b: &[u64]) -> Vec<u64> {
    let h = a.len();
    let mut out = vec![u64::MAX; h];
    if shingles.is_empty() {
        return out;
    }
    for &s in shingles {
        for idx in 0..h {
            let v = splitmix64(s.wrapping_mul(a[idx]).wrapping_add(b[idx]));
            if v < out[idx] {
                out[idx] = v;
            }
        }
    }
    out
}

#[pyfunction]
fn h1_key_rs(text: &str) -> Option<String> {
    h1_key_inner(text)
}

#[pyfunction]
fn gram_hashes_rs<'py>(py: Python<'py>, units: Vec<String>, k: usize) -> Bound<'py, PyBytes> {
    let refs: Vec<&str> = units.iter().map(|s| s.as_str()).collect();
    let bytes = gram_hashes_bytes(&refs, k);
    PyBytes::new(py, &bytes)
}

#[pyfunction]
fn shingles_rs<'py>(py: Python<'py>, key: &str, k: usize) -> (Bound<'py, PyBytes>, usize) {
    if key.is_empty() {
        return (PyBytes::new(py, &[]), 0);
    }
    let words: Vec<&str> = key.split(' ').collect();
    let n_words = words.len();
    let bytes = if n_words >= k {
        gram_hashes_bytes(&words, k)
    } else {
        gram_hashes_bytes(&[key], 1)
    };
    (PyBytes::new(py, &bytes), n_words)
}

#[pyfunction]
fn numbers_digest_rs<'py>(py: Python<'py>, key: &str) -> Bound<'py, PyBytes> {
    let d = numbers_digest_bytes(key);
    PyBytes::new(py, &d)
}

#[pyfunction]
fn signature_rs<'py>(
    py: Python<'py>,
    shingles: PyReadonlyArray1<'py, u64>,
    a: PyReadonlyArray1<'py, u64>,
    b: PyReadonlyArray1<'py, u64>,
) -> PyResult<Bound<'py, PyArray1<u64>>> {
    let s_s = shingles.as_slice()?;
    let a_s = a.as_slice()?;
    let b_s = b.as_slice()?;
    let out = signature_inner(s_s, a_s, b_s);
    Ok(PyArray1::from_vec(py, out))
}

#[pyfunction]
fn sign_prose_batch_rs<'py>(
    py: Python<'py>,
    texts: Vec<String>,
    k: usize,
    a: PyReadonlyArray1<'py, u64>,
    b: PyReadonlyArray1<'py, u64>,
) -> PyResult<Vec<Option<(usize, Vec<u64>, Vec<u64>, [u8; 32], [u8; 16])>>> {
    let a_vec = a.as_slice()?.to_vec();
    let b_vec = b.as_slice()?.to_vec();
    let res = py.allow_threads(|| {
        texts
            .par_iter()
            .map(|t| {
                let key = h1_key_inner(t)?;
                let (wsh, n_words) = shingles_u64(&key, k);
                let sig = signature_inner(&wsh, &a_vec, &b_vec);
                let sha: [u8; 32] = Sha256::digest(key.as_bytes()).into();
                let numd = numbers_digest_bytes(&key);
                Some((n_words, wsh, sig, sha, numd))
            })
            .collect()
    });
    Ok(res)
}

#[pymodule]
fn dedup_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(h1_key_rs, m)?)?;
    m.add_function(wrap_pyfunction!(gram_hashes_rs, m)?)?;
    m.add_function(wrap_pyfunction!(shingles_rs, m)?)?;
    m.add_function(wrap_pyfunction!(numbers_digest_rs, m)?)?;
    m.add_function(wrap_pyfunction!(signature_rs, m)?)?;
    m.add_function(wrap_pyfunction!(sign_prose_batch_rs, m)?)?;
    Ok(())
}
