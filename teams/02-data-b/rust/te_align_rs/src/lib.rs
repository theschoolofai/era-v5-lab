use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use unicode_normalization::UnicodeNormalization;

#[inline(always)]
fn tv_map(c: char) -> Option<u8> {
    match c {
        'క' | 'ఖ' => Some(b'k'),
        'గ' | 'ఘ' => Some(b'g'),
        'ఙ' | 'ఞ' | 'ణ' | 'న' | 'ం' => Some(b'n'),
        'చ' | 'ఛ' | 'ౘ' => Some(b'c'),
        'జ' | 'ఝ' | 'ౙ' => Some(b'j'),
        'ట' | 'ఠ' | 'త' | 'థ' => Some(b't'),
        'డ' | 'ఢ' | 'ద' | 'ధ' => Some(b'd'),
        'ప' | 'ఫ' => Some(b'p'),
        'బ' | 'భ' => Some(b'b'),
        'మ' => Some(b'm'),
        'య' => Some(b'y'),
        'ర' | 'ఱ' => Some(b'r'),
        'ల' | 'ళ' => Some(b'l'),
        'వ' => Some(b'v'),
        'శ' | 'ష' | 'స' => Some(b's'),
        'హ' | 'ః' => Some(b'h'),
        _ => None,
    }
}

fn tskel_inner(s: &str, rm: i32) -> Vec<u8> {
    let nfc: String = s.nfc().collect();
    let s1 = nfc.replace("క్ష", "ks").replace("జ్ఞ", "G");
    let chars: Vec<char> = s1
        .chars()
        .map(|c| if c == 'ృ' || c == 'ౄ' { 'ర' } else { c })
        .collect();
    let n = chars.len();
    // re.sub(r'ం(?=$|[పఫబభమ])', 'మ', s) and re.sub(r'వు$', '', s)
    let end_limit = if n >= 2 && chars[n - 2] == 'వ' && chars[n - 1] == 'ు' {
        n - 2
    } else {
        n
    };
    let mut out = Vec::with_capacity(end_limit);
    let mut prev = 0u8;
    for i in 0..end_limit {
        let mut c = chars[i];
        if c == 'ం' {
            let next_is_labial = if i + 1 >= n {
                true
            } else {
                matches!(chars[i + 1], 'ప' | 'ఫ' | 'బ' | 'భ' | 'మ')
            };
            if next_is_labial {
                c = 'మ';
            }
        }
        if rm != 0 && c == 'డ' {
            c = 'ర';
        }
        let mapped = match c {
            'k' => Some(b'k'),
            's' => Some(b's'),
            'G' => Some(b'G'),
            _ => tv_map(c),
        };
        if let Some(b) = mapped {
            if b != b'h' && b != b'y' && b != prev {
                out.push(b);
                prev = b;
            }
        }
    }
    out
}

#[inline(always)]
fn is_vowel(b: u8) -> bool {
    matches!(b, b'a' | b'e' | b'i' | b'o' | b'u')
}

fn replace_bytes(src: &[u8], pat: &[u8], rep: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len());
    let mut i = 0;
    while i < src.len() {
        if i + pat.len() <= src.len() && &src[i..i + pat.len()] == pat {
            out.extend_from_slice(rep);
            i += pat.len();
        } else {
            out.push(src[i]);
            i += 1;
        }
    }
    out
}

fn lskel_from_base(base: &[u8], mode: u32) -> Vec<u8> {
    let mut buf = replace_bytes(base, b"zh", b"l");
    if mode & 1 != 0 {
        let mut next = Vec::with_capacity(buf.len());
        let mut i = 0;
        while i < buf.len() {
            if i + 3 <= buf.len() && &buf[i..i + 3] == b"dny" {
                next.push(b'G');
                i += 3;
            } else if i + 2 <= buf.len() && (&buf[i..i + 2] == b"gy" || &buf[i..i + 2] == b"jn") {
                next.push(b'G');
                i += 2;
            } else {
                next.push(buf[i]);
                i += 1;
            }
        }
        buf = next;
    }
    if mode & 2 != 0 {
        for i in 0..buf.len().saturating_sub(1) {
            if buf[i] == b'g' && (buf[i + 1] == b'e' || buf[i + 1] == b'i') {
                buf[i] = b'j';
            }
        }
    }
    if mode & 4 != 0 {
        for i in 0..buf.len().saturating_sub(1) {
            if buf[i] == b'm' && !is_vowel(buf[i + 1]) {
                buf[i] = b'n';
            }
        }
    }
    if mode & 16 != 0 {
        for b in &mut buf {
            if *b == b'b' {
                *b = b'v';
            }
        }
    }
    if mode & 8 != 0 {
        let mut next = Vec::with_capacity(buf.len());
        for i in 0..buf.len() {
            let skip = i > 0
                && i + 1 < buf.len()
                && (buf[i] == b'v' || buf[i] == b'w')
                && is_vowel(buf[i - 1])
                && is_vowel(buf[i + 1]);
            if !skip {
                next.push(buf[i]);
            }
        }
        buf = next;
    }
    if mode & 32 != 0 {
        let mut next = buf.clone();
        for i in 1..buf.len().saturating_sub(1) {
            if buf[i] == b's' && is_vowel(buf[i - 1]) && is_vowel(buf[i + 1]) {
                next[i] = b'j';
            }
        }
        buf = next;
    }
    if mode & 64 != 0 {
        for b in &mut buf {
            if *b == b'z' {
                *b = b's';
            }
        }
    }
    for &(pat, rep) in &[
        (b"chh".as_slice(), b"C".as_slice()),
        (b"sh", b"s"),
        (b"ch", b"C"),
        (b"th", b"t"),
        (b"dh", b"d"),
        (b"bh", b"b"),
        (b"ph", b"p"),
        (b"gh", b"g"),
        (b"jh", b"j"),
        (b"kh", b"k"),
        (b"ck", b"k"),
        (b"w", b"v"),
        (b"z", b"j"),
        (b"q", b"k"),
        (b"f", b"p"),
        (b"x", b"ks"),
    ] {
        buf = replace_bytes(&buf, pat, rep);
    }
    for i in 0..buf.len().saturating_sub(1) {
        if buf[i] == b'c' && matches!(buf[i + 1], b'e' | b'i' | b'y') {
            buf[i] = b's';
        }
    }
    let mut out = Vec::with_capacity(buf.len());
    let mut prev = 0u8;
    for mut b in buf {
        if b == b'c' {
            b = b'k';
        } else if b == b'C' {
            b = b'c';
        }
        if is_vowel(b) || b == b'h' || b == b'y' {
            continue;
        }
        if b != prev {
            out.push(b);
            prev = b;
        }
    }
    out
}

fn lskel_base(s: &str) -> Vec<u8> {
    let lower = s.to_lowercase();
    let mut out = Vec::with_capacity(lower.len());
    for c in lower.nfkd() {
        if c.is_alphabetic() && c.is_ascii() {
            out.push(c as u8);
        }
    }
    out
}

/// Exact Ratcliff-Obershelp similarity matching Python's `difflib.SequenceMatcher(None, a, b).ratio()`.
fn seq_matcher_ratio(a: &[u8], b: &[u8]) -> f64 {
    let total = a.len() + b.len();
    if total == 0 {
        return 1.0;
    }
    let mut stack = vec![(0usize, a.len(), 0usize, b.len())];
    let mut matched = 0usize;
    let mut j2len = vec![0usize; b.len() + 1];
    let mut newj2len = vec![0usize; b.len() + 1];

    while let Some((alo, ahi, blo, bhi)) = stack.pop() {
        let mut best_i = alo;
        let mut best_j = blo;
        let mut best_size = 0usize;

        for x in &mut j2len[blo..=bhi] {
            *x = 0;
        }
        for i in alo..ahi {
            for x in &mut newj2len[blo..=bhi] {
                *x = 0;
            }
            for j in blo..bhi {
                if a[i] == b[j] {
                    let k = j2len[j] + 1;
                    newj2len[j + 1] = k;
                    if k > best_size {
                        best_i = i + 1 - k;
                        best_j = j + 1 - k;
                        best_size = k;
                    }
                }
            }
            std::mem::swap(&mut j2len, &mut newj2len);
        }

        if best_size > 0 {
            matched += best_size;
            if alo < best_i && blo < best_j {
                stack.push((alo, best_i, blo, best_j));
            }
            if best_i + best_size < ahi && best_j + best_size < bhi {
                stack.push((best_i + best_size, ahi, best_j + best_size, bhi));
            }
        }
    }
    2.0 * (matched as f64) / (total as f64)
}

fn let_matches(l_char: char, d: &str) -> bool {
    match l_char {
        'a' => matches!(d, "ఎ" | "ఏ" | "అ" | "ఆ"),
        'b' => matches!(d, "బి" | "బీ"),
        'c' => matches!(d, "సి" | "సీ"),
        'd' => matches!(d, "డి" | "డీ"),
        'e' => matches!(d, "ఇ" | "ఈ"),
        'f' => matches!(d, "ఎఫ్"),
        'g' => matches!(d, "జి" | "జీ"),
        'h' => matches!(d, "హెచ్"),
        'i' => matches!(d, "ఐ"),
        'j' => matches!(d, "జె" | "జే"),
        'k' => matches!(d, "కె" | "కే"),
        'l' => matches!(d, "ఎల్"),
        'm' => matches!(d, "ఎం" | "ఎమ్"),
        'n' => matches!(d, "ఎన్"),
        'o' => matches!(d, "ఒ" | "ఓ"),
        'p' => matches!(d, "పి" | "పీ"),
        'q' => matches!(d, "క్యూ"),
        'r' => matches!(d, "ఆర్"),
        's' => matches!(d, "ఎస్"),
        't' => matches!(d, "టి" | "టీ"),
        'u' => matches!(d, "యు" | "యూ"),
        'v' => matches!(d, "వి" | "వీ"),
        'w' => matches!(d, "డబ్ల్యు" | "డబ్ల్యూ" | "డబ్లియు"),
        'x' => matches!(d, "ఎక్స్"),
        'y' => matches!(d, "వై"),
        'z' => matches!(d, "జెడ్" | "జడ్"),
        _ => false,
    }
}

fn is_let_all(s: &str) -> bool {
    matches!(
        s,
        "ఎ" | "ఏ"
            | "అ"
            | "ఆ"
            | "బి"
            | "బీ"
            | "సి"
            | "సీ"
            | "డి"
            | "డీ"
            | "ఇ"
            | "ఈ"
            | "ఎఫ్"
            | "జి"
            | "జీ"
            | "హెచ్"
            | "ఐ"
            | "జె"
            | "జే"
            | "కె"
            | "కే"
            | "ఎల్"
            | "ఎం"
            | "ఎమ్"
            | "ఎన్"
            | "ఒ"
            | "ఓ"
            | "పి"
            | "పీ"
            | "క్యూ"
            | "ఆర్"
            | "ఎస్"
            | "టి"
            | "టీ"
            | "యు"
            | "యూ"
            | "వి"
            | "వీ"
            | "డబ్ల్యు"
            | "డబ్ల్యూ"
            | "డబ్లియు"
            | "ఎక్స్"
            | "వై"
            | "జెడ్"
            | "జడ్"
    )
}

static LET_ALL_SORTED: &[&str] = &[
    "డబ్ల్యూ", "డబ్ల్యు", "డబ్లియు", "హెచ్", "క్యూ", "ఎక్స్", "జెడ్", "ఎఫ్", "ఎల్", "ఎమ్", "ఎన్", "ఆర్", "ఎస్",
    "జడ్", "ఎం", "బి", "బీ", "సి", "సీ", "డి", "డీ", "జి", "జీ", "జె", "జే", "కె", "కే", "పి", "పీ", "టి",
    "టీ", "యు", "యూ", "వి", "వీ", "వై", "ఎ", "ఏ", "అ", "ఆ", "ఇ", "ఈ", "ఐ", "ఒ", "ఓ",
];

fn split_initials_inner(w: &str) -> Option<Vec<String>> {
    let w2 = w.replace("మ్మె", "మ్ఎ").replace("న్నె", "న్ఎ");
    let mut out = Vec::new();
    let mut i = 0;
    while i < w2.len() {
        let rem = &w2[i..];
        let mut matched = None;
        for &t in LET_ALL_SORTED {
            if rem.starts_with(t) {
                matched = Some(t);
                break;
            }
        }
        match matched {
            Some(t) => {
                out.push(t.to_string());
                i += t.len();
            }
            None => return None,
        }
    }
    if out.len() > 1 {
        Some(out)
    } else {
        None
    }
}

fn tsim_inner(d: &str, l: &str) -> f64 {
    let l_chars: Vec<char> = l.chars().collect();
    if l_chars.len() == 1 {
        let lc = l_chars[0].to_lowercase().next().unwrap_or(l_chars[0]);
        if let_matches(lc, d) {
            return 1.0;
        }
        let k = tskel_inner(d, 0);
        if d.chars().count() <= 3 && k.len() == 1 {
            let mut la = l.to_string();
            la.push('a');
            let lb = lskel_from_base(&lskel_base(&la), 0);
            if !lb.is_empty() && k[0] == lb[0] {
                return 1.0;
            }
        }
        return 0.0;
    }

    let a0 = tskel_inner(d, 0);
    let a1 = tskel_inner(d, 1);
    let a_variants: Vec<&[u8]> = if a0 == a1 {
        vec![a0.as_slice()]
    } else {
        vec![a0.as_slice(), a1.as_slice()]
    };

    let base = lskel_base(l);
    let mut seen: FxHashSet<Vec<u8>> = FxHashSet::default();
    let mut best = 0.0f64;

    for mode in 0..128u32 {
        let b = lskel_from_base(&base, mode);
        if !seen.insert(b.clone()) {
            continue;
        }
        for &a in &a_variants {
            if a.is_empty() && b.is_empty() {
                return 1.0;
            }
            if !a.is_empty() && !b.is_empty() {
                best = best.max(seq_matcher_ratio(a, &b));
            }
        }
    }
    best
}

fn aligned_inner(te: &str, latin: &str, th: f64) -> bool {
    let te_nfc: String = te.nfc().collect();
    let mut d_toks = Vec::new();
    for t in te_nfc.split(|c: char| c.is_whitespace() || c == '.' || c == '-') {
        if t.is_empty() {
            continue;
        }
        if let Some(parts) = split_initials_inner(t) {
            d_toks.extend(parts);
        } else {
            d_toks.push(t.to_string());
        }
    }

    let lat_clean = latin.replace('\'', "").replace('’', "");
    let mut l_toks = Vec::new();
    for t in lat_clean.split(|c: char| c.is_whitespace() || c == '.' || c == '-') {
        if t.is_empty() {
            continue;
        }
        let tc = t.chars().count();
        if (2..=4).contains(&tc) && t.chars().all(|c| c.is_ascii_uppercase()) && d_toks.len() > 1 {
            for ch in t.chars() {
                l_toks.push(ch.to_string());
            }
        } else {
            l_toks.push(t.to_string());
        }
    }

    let n = d_toks.len();
    let m = l_toks.len();
    if n == 0 || m == 0 {
        return false;
    }

    const MERGE_TH: f64 = 0.9;
    let mut memo: FxHashMap<(usize, usize), bool> = FxHashMap::default();

    fn dp(
        i: usize,
        j: usize,
        n: usize,
        m: usize,
        d_toks: &[String],
        l_toks: &[String],
        th: f64,
        memo: &mut FxHashMap<(usize, usize), bool>,
    ) -> bool {
        if i == n && j == m {
            return true;
        }
        if let Some(&res) = memo.get(&(i, j)) {
            return res;
        }
        for di in 1..=3 {
            for dj in 1..=3 {
                if (di > 1 && dj > 1) || i + di > n || j + dj > m {
                    continue;
                }
                if dj > 1 && l_toks[j..j + dj].iter().any(|x| x.chars().count() == 1) {
                    continue;
                }
                if di > 1 && l_toks[j].chars().count() == 1 {
                    continue;
                }
                if di > 1 && d_toks[i..i + di].iter().any(|x| is_let_all(x)) {
                    continue;
                }
                let d_join: String = d_toks[i..i + di].concat();
                let l_join: String = l_toks[j..j + dj].concat();
                let req = if di == 1 && dj == 1 { th } else { MERGE_TH };
                if tsim_inner(&d_join, &l_join) >= req
                    && dp(i + di, j + dj, n, m, d_toks, l_toks, th, memo)
                {
                    memo.insert((i, j), true);
                    return true;
                }
            }
        }
        memo.insert((i, j), false);
        false
    }

    dp(0, 0, n, m, &d_toks, &l_toks, th, &mut memo)
}

#[pyfunction]
fn tskel_rs(s: &str, rm: i32) -> String {
    String::from_utf8(tskel_inner(s, rm)).unwrap_or_default()
}

#[pyfunction]
fn lskel_rs(s: &str, mode: u32) -> String {
    String::from_utf8(lskel_from_base(&lskel_base(s), mode)).unwrap_or_default()
}

#[pyfunction]
fn tsim_rs(d: &str, l: &str) -> f64 {
    tsim_inner(d, l)
}

#[pyfunction]
fn aligned_rs(te: &str, latin: &str, th: f64) -> PyResult<bool> {
    if !th.is_finite() {
        return Err(PyValueError::new_err("threshold th must be finite"));
    }
    Ok(aligned_inner(te, latin, th))
}

#[pyfunction]
fn aligned_batch_rs(py: Python<'_>, pairs: Vec<(String, String)>, th: f64) -> PyResult<Vec<bool>> {
    if !th.is_finite() {
        return Err(PyValueError::new_err("threshold th must be finite"));
    }
    Ok(py.allow_threads(|| {
        pairs
            .par_iter()
            .map(|(te, lat)| aligned_inner(te, lat, th))
            .collect()
    }))
}

#[pymodule]
fn te_align_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(tskel_rs, m)?)?;
    m.add_function(wrap_pyfunction!(lskel_rs, m)?)?;
    m.add_function(wrap_pyfunction!(tsim_rs, m)?)?;
    m.add_function(wrap_pyfunction!(aligned_rs, m)?)?;
    m.add_function(wrap_pyfunction!(aligned_batch_rs, m)?)?;
    Ok(())
}
