mod unicode_tables;

use once_cell::sync::Lazy;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;
use rustc_hash::FxHashSet;
use unicode_tables::{INDIC_WORDS, LM_RANGES, L_RANGES, SCRIPT_BLOCKS, SCRIPT_NAMES};

static INDIC_SET: Lazy<FxHashSet<&'static str>> = Lazy::new(|| INDIC_WORDS.iter().copied().collect());

#[inline(always)]
fn in_ranges(cp: u32, ranges: &[(u32, u32)]) -> bool {
    ranges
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

#[inline(always)]
fn is_alpha(ch: char) -> bool {
    if ch.is_ascii() {
        return ch.is_ascii_alphabetic();
    }
    in_ranges(ch as u32, L_RANGES)
}

#[inline(always)]
fn is_lm(ch: char) -> bool {
    if ch.is_ascii() {
        return ch.is_ascii_alphabetic();
    }
    in_ranges(ch as u32, LM_RANGES)
}

#[inline(always)]
fn is_iast(ch: char) -> bool {
    matches!(
        ch,
        'ā' | 'ī'
            | 'ū'
            | 'ṛ'
            | 'ṝ'
            | 'ḷ'
            | 'ṃ'
            | 'ṁ'
            | 'ṅ'
            | 'ñ'
            | 'ṭ'
            | 'ḍ'
            | 'ṇ'
            | 'ś'
            | 'ṣ'
            | 'ḥ'
            | 'Ā'
            | 'Ī'
            | 'Ū'
            | 'Ṛ'
            | 'Ṝ'
            | 'Ḷ'
            | 'Ṃ'
            | 'Ṁ'
            | 'Ṅ'
            | 'Ñ'
            | 'Ṭ'
            | 'Ḍ'
            | 'Ṇ'
            | 'Ś'
            | 'Ṣ'
            | 'Ḥ'
    )
}

#[inline(always)]
fn is_word_char(ch: char) -> bool {
    ch.is_ascii_alphabetic() || is_iast(ch)
}

#[inline(always)]
fn is_latin_letter(ch: char) -> bool {
    let cp = ch as u32;
    (0x41..=0x5A).contains(&cp)
        || (0x61..=0x7A).contains(&cp)
        || (0x00C0..=0x024F).contains(&cp)
        || (0x1E00..=0x1EFF).contains(&cp)
}

#[inline(always)]
fn is_py_upper(s: &str) -> bool {
    let mut has_cased = false;
    for ch in s.chars() {
        if ch.is_lowercase() {
            return false;
        }
        if ch.is_uppercase() {
            has_cased = true;
        }
    }
    has_cased
}

#[inline(always)]
fn is_py_word_char(ch: char) -> bool {
    ch.is_alphanumeric() || ch == '_'
}

/// Mask `https?://\S+|www\.\S+|\S+@\S+|[@#]\w+` with ASCII spaces (preserving char count),
/// and record each char's byte offset in `text`.
fn mask_noise(text: &str) -> (Vec<char>, Vec<usize>) {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let n = chars.len();
    let mut masked: Vec<char> = chars.iter().map(|&(_, c)| c).collect();
    let mut byte_offs: Vec<usize> = Vec::with_capacity(n + 1);
    for &(b, _) in &chars {
        byte_offs.push(b);
    }
    byte_offs.push(text.len());

    let mut i = 0;
    while i < n {
        // Check https?://\S+ or www.\S+
        let rem_is_http = i + 7 <= n
            && masked[i] == 'h'
            && masked[i + 1] == 't'
            && masked[i + 2] == 't'
            && masked[i + 3] == 'p'
            && ((masked[i + 4] == ':' && masked[i + 5] == '/' && masked[i + 6] == '/')
                || (i + 8 <= n
                    && masked[i + 4] == 's'
                    && masked[i + 5] == ':'
                    && masked[i + 6] == '/'
                    && masked[i + 7] == '/'));
        let rem_is_www = i + 4 <= n
            && masked[i] == 'w'
            && masked[i + 1] == 'w'
            && masked[i + 2] == 'w'
            && masked[i + 3] == '.';

        if rem_is_http {
            let mut j = i + if masked[i + 4] == 's' { 8 } else { 7 };
            if j <= n {
                // \S+ requires at least 1 non-whitespace char after ://
                if j < n && !masked[j].is_whitespace() {
                    while j < n && !masked[j].is_whitespace() {
                        j += 1;
                    }
                    for k in i..j {
                        masked[k] = ' ';
                    }
                    i = j;
                    continue;
                }
            }
        } else if rem_is_www {
            let mut j = i + 4;
            if j < n && !masked[j].is_whitespace() {
                while j < n && !masked[j].is_whitespace() {
                    j += 1;
                }
                for k in i..j {
                    masked[k] = ' ';
                }
                i = j;
                continue;
            }
        }

        // Check \S+@\S+ starting at i
        if !masked[i].is_whitespace() {
            // Scan forward within this \S+ run to see if '@' appears with >=1 \S after it and >=1 \S before it
            let mut j = i;
            let mut has_at_with_rhs = false;
            while j < n && !masked[j].is_whitespace() {
                if masked[j] == '@' && j > i && j + 1 < n && !masked[j + 1].is_whitespace() {
                    has_at_with_rhs = true;
                }
                j += 1;
            }
            if has_at_with_rhs {
                // Wait: what if `http://` or `www.` or `[@#]\w+` appeared earlier? We already checked http/www at i!
                // What if `@` or `#` is at `i`?
                if masked[i] == '@' || masked[i] == '#' {
                    // `[@#]\w+` vs `\S+@\S+`: if i is @/#, `\S+@\S+` requires >=1 \S before @.
                    // If `masked[i]` is `@` and there is another `@` later, `\S+@\S+` matches from i.
                    // But if `i` is `@user` with no second `@`, `has_at_with_rhs` is false (since j > i was false for @ at i).
                }
                for k in i..j {
                    masked[k] = ' ';
                }
                i = j;
                continue;
            }
        }

        // Check [@#]\w+
        if (masked[i] == '@' || masked[i] == '#') && i + 1 < n && is_py_word_char(masked[i + 1]) {
            let mut j = i + 1;
            while j < n && is_py_word_char(masked[j]) {
                j += 1;
            }
            for k in i..j {
                masked[k] = ' ';
            }
            i = j;
            continue;
        }

        i += 1;
    }

    (masked, byte_offs)
}

#[inline(always)]
fn is_sent_end(ch: char) -> bool {
    matches!(ch, '.' | '?' | '!' | '।' | '॥' | '|')
}

struct SegAnalysis {
    total_words: usize,
    latin_words: usize,
    rom_words: usize,
    rom_segments: usize,
    total_segments: usize,
    contains: bool,
    intervals: Vec<(usize, usize)>,
    latin_subwords: Vec<String>,
}

fn analyze_segments(text: &str, collect_latin_subwords: bool) -> SegAnalysis {
    let (masked, byte_offs) = mask_noise(text);
    let n = masked.len();

    let mut total_words = 0usize;
    let mut latin_words_total = 0usize;
    let mut rom_words = 0usize;
    let mut rom_segments = 0usize;
    let mut total_segments = 0usize;
    let mut contains = false;
    let mut intervals: Vec<(usize, usize)> = Vec::new();
    let mut latin_subwords: Vec<String> = Vec::new();

    // Split on \n+ or (?<=[.?!।॥|])\s+
    let mut seg_start = 0usize;
    let mut i = 0usize;

    let mut process_seg = |a_raw: usize, b_raw: usize| {
        // Trim whitespace
        let mut a = a_raw;
        while a < b_raw && masked[a].is_whitespace() {
            a += 1;
        }
        let mut b = b_raw;
        while b > a && masked[b - 1].is_whitespace() {
            b -= 1;
        }
        if a >= b {
            return;
        }
        total_segments += 1;

        // Count words and latin_words in masked[a..b]
        let mut seg_words = 0usize;
        let mut seg_latin = 0usize;
        let mut idx = a;
        let mut seg_str_buf = String::new();
        while idx < b {
            while idx < b && masked[idx].is_whitespace() {
                idx += 1;
            }
            if idx >= b {
                break;
            }
            let w_start = idx;
            let mut has_alpha = false;
            let mut all_latin_alpha = true;
            let mut alpha_cnt = 0usize;
            seg_str_buf.clear();
            while idx < b && !masked[idx].is_whitespace() {
                let ch = masked[idx];
                seg_str_buf.push(ch);
                if is_alpha(ch) {
                    has_alpha = true;
                    alpha_cnt += 1;
                    if !(ch.is_ascii() || is_iast(ch)) {
                        all_latin_alpha = false;
                    }
                }
                idx += 1;
            }
            if has_alpha {
                seg_words += 1;
                if all_latin_alpha && !(alpha_cnt > 1 && is_py_upper(&seg_str_buf)) {
                    seg_latin += 1;
                    if collect_latin_subwords {
                        // Extract WORD matches inside this latin word
                        let mut k = w_start;
                        while k < idx {
                            if is_word_char(masked[k]) {
                                let mut sub = String::new();
                                while k < idx && is_word_char(masked[k]) {
                                    sub.push(masked[k]);
                                    k += 1;
                                }
                                latin_subwords.push(sub.to_lowercase());
                            } else {
                                k += 1;
                            }
                        }
                    }
                }
            }
        }

        // wordlist_segment: WORD.findall(seg)
        let mut distinct: FxHashSet<String> = FxHashSet::default();
        let mut iast_cnt = 0usize;
        let mut k = a;
        let mut wbuf = String::new();
        while k < b {
            if is_word_char(masked[k]) {
                wbuf.clear();
                let mut char_len = 0usize;
                let mut local_iast = 0usize;
                while k < b && is_word_char(masked[k]) {
                    let ch = masked[k];
                    wbuf.push(ch);
                    char_len += 1;
                    if is_iast(ch) {
                        local_iast += 1;
                    }
                    k += 1;
                }
                if !(char_len > 1 && is_py_upper(&wbuf)) {
                    let lw = wbuf.to_lowercase();
                    if INDIC_SET.contains(lw.as_str()) {
                        distinct.insert(lw);
                    }
                    if char_len >= 2 {
                        iast_cnt += local_iast;
                    }
                }
            } else {
                k += 1;
            }
        }

        let is_rom = distinct.len() >= 2 || iast_cnt >= 2;
        total_words += seg_words;
        latin_words_total += seg_latin;
        if is_rom {
            rom_segments += 1;
            rom_words += seg_latin;
            if seg_latin > 0 {
                contains = true;
                intervals.push((byte_offs[a], byte_offs[b]));
            }
        }
    };

    while i < n {
        if masked[i] == '\n' {
            process_seg(seg_start, i);
            while i < n && masked[i] == '\n' {
                i += 1;
            }
            seg_start = i;
        } else if masked[i].is_whitespace() && i > 0 && is_sent_end(masked[i - 1]) {
            process_seg(seg_start, i);
            while i < n && masked[i].is_whitespace() {
                i += 1;
            }
            seg_start = i;
        } else {
            i += 1;
        }
    }
    if seg_start <= n {
        process_seg(seg_start, n);
    }

    SegAnalysis {
        total_words,
        latin_words: latin_words_total,
        rom_words,
        rom_segments,
        total_segments,
        contains,
        intervals,
        latin_subwords,
    }
}

fn count_overlapping_tokens(lens: &[i64], intervals: &[(usize, usize)]) -> i64 {
    let mut seg_idx = 0usize;
    let mut hits = 0i64;
    let mut pos = 0usize;
    for &len in lens {
        let start = pos;
        let end = pos + (len.max(0) as usize);
        pos = end;
        while seg_idx < intervals.len() && intervals[seg_idx].1 <= start {
            seg_idx += 1;
        }
        if seg_idx < intervals.len() && intervals[seg_idx].0 < end && intervals[seg_idx].1 > start {
            hits += 1;
        }
    }
    hits
}

#[pyfunction]
fn decide_rs(text: &str, majority: f64) -> PyResult<(bool, bool, f64, usize, usize, usize, usize)> {
    if !majority.is_finite() {
        return Err(PyValueError::new_err("majority must be finite"));
    }
    let a = analyze_segments(text, false);
    let share = if a.total_words > 0 {
        a.rom_words as f64 / a.total_words as f64
    } else {
        0.0
    };
    let romanised = share > majority;
    let rounded_share = (share * 10000.0).round_ties_even() / 10000.0;
    Ok((
        romanised,
        a.contains,
        rounded_share,
        a.rom_words,
        a.total_words,
        a.rom_segments,
        a.total_segments,
    ))
}

#[pyfunction]
fn segment_tokens_rs(text: &str, lens: Vec<i64>) -> PyResult<(i64, usize)> {
    if lens.iter().any(|&l| l < 0) {
        return Err(PyValueError::new_err("token lengths must be non-negative"));
    }
    let a = analyze_segments(text, false);
    let hits = count_overlapping_tokens(&lens, &a.intervals);
    Ok((hits, a.intervals.len()))
}

#[pyfunction]
#[pyo3(signature = (text, lens, english_heavy_min_share, english_min_function_share, codemix_min_share, codemix_min_latin_words, function_words))]
fn count_doc_rs(
    text: &str,
    lens: Option<Vec<i64>>,
    english_heavy_min_share: f64,
    english_min_function_share: f64,
    codemix_min_share: f64,
    codemix_min_latin_words: usize,
    function_words: FxHashSet<String>,
) -> PyResult<(String, bool, Option<i64>)> {
    if let Some(ref ls) = lens {
        if ls.iter().any(|&l| l < 0) {
            return Err(PyValueError::new_err("token lengths must be non-negative"));
        }
    }
    let a = analyze_segments(text, true);
    let share_rom = if a.total_words > 0 {
        a.rom_words as f64 / a.total_words as f64
    } else {
        0.0
    };
    let label = if share_rom > 0.5 {
        "romanised".to_string()
    } else {
        let other = a.latin_words.saturating_sub(a.rom_words);
        let share = if a.total_words > 0 {
            other as f64 / a.total_words as f64
        } else {
            0.0
        };
        if share > english_heavy_min_share {
            let n_runs = a.latin_subwords.len();
            let fw_hits = a
                .latin_subwords
                .iter()
                .filter(|w| function_words.contains(w.as_str()))
                .count();
            let fw = if n_runs > 0 {
                fw_hits as f64 / n_runs as f64
            } else {
                0.0
            };
            if fw >= english_min_function_share {
                "english_heavy".to_string()
            } else {
                "latin_other".to_string()
            }
        } else if share >= codemix_min_share && other >= codemix_min_latin_words {
            "code_mixed".to_string()
        } else {
            "native".to_string()
        }
    };
    let seg = match lens {
        Some(ls) if a.contains => Some(count_overlapping_tokens(&ls, &a.intervals)),
        _ => None,
    };
    Ok((label, a.contains, seg))
}

#[pyfunction]
fn letter_columns_rs(text: &str) -> (usize, usize, Vec<usize>) {
    let mut letters = 0usize;
    let mut latin_letters = 0usize;
    let mut scripts = vec![0usize; SCRIPT_NAMES.len()];
    for ch in text.chars() {
        if !is_lm(ch) {
            continue;
        }
        letters += 1;
        if is_latin_letter(ch) {
            latin_letters += 1;
        } else {
            let cp = ch as u32;
            for (idx, blocks) in SCRIPT_BLOCKS.iter().enumerate() {
                if blocks.iter().any(|&(a, b)| cp >= a && cp <= b) {
                    scripts[idx] += 1;
                    break;
                }
            }
        }
    }
    (letters, latin_letters, scripts)
}

#[pyfunction]
fn letter_columns_batch_rs(py: Python<'_>, texts: Vec<String>) -> Vec<(usize, usize, Vec<usize>)> {
    py.allow_threads(|| {
        texts
            .par_iter()
            .map(|t| letter_columns_rs(t))
            .collect()
    })
}

#[pymodule]
fn romanised_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(decide_rs, m)?)?;
    m.add_function(wrap_pyfunction!(segment_tokens_rs, m)?)?;
    m.add_function(wrap_pyfunction!(count_doc_rs, m)?)?;
    m.add_function(wrap_pyfunction!(letter_columns_rs, m)?)?;
    m.add_function(wrap_pyfunction!(letter_columns_batch_rs, m)?)?;
    Ok(())
}
