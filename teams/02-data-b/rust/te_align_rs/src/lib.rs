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

fn replace_chars(src: &[char], pat: &[char], rep: &[char]) -> Vec<char> {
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

#[inline(always)]
fn is_vowel_char(c: char) -> bool {
    matches!(c, 'a' | 'e' | 'i' | 'o' | 'u')
}

fn lskel_from_base(base: &[char], mode: u32) -> Vec<char> {
    let mut buf = replace_chars(base, &['z', 'h'], &['l']);
    if mode & 1 != 0 {
        let mut next = Vec::with_capacity(buf.len());
        let mut i = 0;
        while i < buf.len() {
            if i + 3 <= buf.len() && buf[i..i + 3] == ['d', 'n', 'y'] {
                next.push('G');
                i += 3;
            } else if i + 2 <= buf.len()
                && (buf[i..i + 2] == ['g', 'y'] || buf[i..i + 2] == ['j', 'n'])
            {
                next.push('G');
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
            if buf[i] == 'g' && (buf[i + 1] == 'e' || buf[i + 1] == 'i') {
                buf[i] = 'j';
            }
        }
    }
    if mode & 4 != 0 {
        for i in 0..buf.len().saturating_sub(1) {
            if buf[i] == 'm' && !is_vowel_char(buf[i + 1]) {
                buf[i] = 'n';
            }
        }
    }
    if mode & 16 != 0 {
        for c in &mut buf {
            if *c == 'b' {
                *c = 'v';
            }
        }
    }
    if mode & 8 != 0 {
        let mut next = Vec::with_capacity(buf.len());
        for i in 0..buf.len() {
            let skip = i > 0
                && i + 1 < buf.len()
                && (buf[i] == 'v' || buf[i] == 'w')
                && is_vowel_char(buf[i - 1])
                && is_vowel_char(buf[i + 1]);
            if !skip {
                next.push(buf[i]);
            }
        }
        buf = next;
    }
    if mode & 32 != 0 {
        let mut next = buf.clone();
        for i in 1..buf.len().saturating_sub(1) {
            if buf[i] == 's' && is_vowel_char(buf[i - 1]) && is_vowel_char(buf[i + 1]) {
                next[i] = 'j';
            }
        }
        buf = next;
    }
    if mode & 64 != 0 {
        for c in &mut buf {
            if *c == 'z' {
                *c = 's';
            }
        }
    }
    for &(pat, rep) in &[
        (['c', 'h', 'h'].as_slice(), ['C'].as_slice()),
        (&['s', 'h'], &['s']),
        (&['c', 'h'], &['C']),
        (&['t', 'h'], &['t']),
        (&['d', 'h'], &['d']),
        (&['b', 'h'], &['b']),
        (&['p', 'h'], &['p']),
        (&['g', 'h'], &['g']),
        (&['j', 'h'], &['j']),
        (&['k', 'h'], &['k']),
        (&['c', 'k'], &['k']),
        (&['w'], &['v']),
        (&['z'], &['j']),
        (&['q'], &['k']),
        (&['f'], &['p']),
        (&['x'], &['k', 's']),
    ] {
        buf = replace_chars(&buf, pat, rep);
    }
    for i in 0..buf.len().saturating_sub(1) {
        if buf[i] == 'c' && matches!(buf[i + 1], 'e' | 'i' | 'y') {
            buf[i] = 's';
        }
    }
    let mut out = Vec::with_capacity(buf.len());
    let mut prev = '\0';
    for mut c in buf {
        if c == 'c' {
            c = 'k';
        } else if c == 'C' {
            c = 'c';
        }
        if is_vowel_char(c) || c == 'h' || c == 'y' {
            continue;
        }
        if c != prev {
            out.push(c);
            prev = c;
        }
    }
    out
}

fn lskel_base(s: &str) -> Vec<char> {
    let lower = s.to_lowercase();
    lower.nfkd().filter(|c| c.is_alphabetic()).collect()
}

/// Exact Ratcliff-Obershelp similarity matching Python's `difflib.SequenceMatcher(None, a, b).ratio()`,
/// including the `b2j` index and `n >= 200` autojunk heuristic.
fn seq_matcher_ratio(a: &[char], b: &[char]) -> f64 {
    let total = a.len() + b.len();
    if total == 0 {
        return 1.0;
    }
    let mut b2j: FxHashMap<char, Vec<usize>> = FxHashMap::default();
    for (j, &elt) in b.iter().enumerate() {
        b2j.entry(elt).or_default().push(j);
    }
    if b.len() >= 200 {
        let ntest = b.len() / 100 + 1;
        b2j.retain(|_, idxs| idxs.len() <= ntest);
    }

    let mut stack = vec![(0usize, a.len(), 0usize, b.len())];
    let mut matched = 0usize;

    while let Some((alo, ahi, blo, bhi)) = stack.pop() {
        let mut best_i = alo;
        let mut best_j = blo;
        let mut best_size = 0usize;

        let mut j2len: FxHashMap<usize, usize> = FxHashMap::default();
        for i in alo..ahi {
            let mut newj2len: FxHashMap<usize, usize> = FxHashMap::default();
            if let Some(indices) = b2j.get(&a[i]) {
                for &j in indices {
                    if j < blo {
                        continue;
                    }
                    if j >= bhi {
                        break;
                    }
                    let k = j
                        .checked_sub(1)
                        .and_then(|jm1| j2len.get(&jm1).copied())
                        .unwrap_or(0)
                        + 1;
                    newj2len.insert(j, k);
                    if k > best_size {
                        best_i = i + 1 - k;
                        best_j = j + 1 - k;
                        best_size = k;
                    }
                }
            }
            j2len = newj2len;
        }

        while best_i > alo && best_j > blo && a[best_i - 1] == b[best_j - 1] {
            best_i -= 1;
            best_j -= 1;
            best_size += 1;
        }
        while best_i + best_size < ahi
            && best_j + best_size < bhi
            && a[best_i + best_size] == b[best_j + best_size]
        {
            best_size += 1;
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
            if !lb.is_empty() && (k[0] as char) == lb[0] {
                return 1.0;
            }
        }
        return 0.0;
    }

    let a0: Vec<char> = tskel_inner(d, 0).into_iter().map(|b| b as char).collect();
    let a1: Vec<char> = tskel_inner(d, 1).into_iter().map(|b| b as char).collect();
    let a_variants: Vec<&[char]> = if a0 == a1 {
        vec![a0.as_slice()]
    } else {
        vec![a0.as_slice(), a1.as_slice()]
    };

    let base = lskel_base(l);
    let mut seen: FxHashSet<Vec<char>> = FxHashSet::default();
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
    lskel_from_base(&lskel_base(s), mode).into_iter().collect()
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
