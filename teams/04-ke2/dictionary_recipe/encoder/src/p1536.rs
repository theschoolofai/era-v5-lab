//! p1536 mode: the frozen HF byte-level BPE (tokenizer.json) re-implemented for speed, output must equal `tokenizers` exactly.
use ahash::AHashMap;
use aho_corasick::{AhoCorasick, MatchKind};
use regex_automata::{meta::Regex, Anchored, Input};
use std::cell::RefCell;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use unicode_normalization::UnicodeNormalization;

pub struct P1536 {
    vocab: AHashMap<Vec<u8>, u32>,
    byte_id: [u32; 256],
    merges: AHashMap<(u32, u32), (u32, u32)>, // (a,b) -> (rank, new_id)
    specials: AhoCorasick,
    special_ids: Vec<u32>,
    replaces: Vec<(String, String)>,
    pre: Regex,
}

fn byte_to_char() -> [char; 256] {
    let mut bs: Vec<u32> = (33..=126).chain(161..=172).chain(174..=255).collect();
    let mut cs: Vec<u32> = bs.clone();
    let mut n = 0;
    for b in 0..256u32 {
        if !bs.contains(&b) { bs.push(b); cs.push(256 + n); n += 1; }
    }
    let mut t = ['\0'; 256];
    for (b, c) in bs.iter().zip(cs.iter()) { t[*b as usize] = char::from_u32(*c).unwrap(); }
    t
}

thread_local! { static CACHE: RefCell<AHashMap<Vec<u8>, Vec<u32>>> = RefCell::new(AHashMap::new()); }

impl P1536 {
    pub fn load(path: &str) -> P1536 {
        let j: serde_json::Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        let b2c = byte_to_char();
        let mut c2b: AHashMap<char, u8> = AHashMap::new();
        for b in 0..256usize { c2b.insert(b2c[b], b as u8); }
        let tobytes = |s: &str| -> Vec<u8> { s.chars().map(|c| c2b[&c]).collect() };
        let mut vocab: AHashMap<Vec<u8>, u32> = AHashMap::new();
        for (k, v) in j["model"]["vocab"].as_object().unwrap() { vocab.insert(tobytes(k), v.as_u64().unwrap() as u32); }
        let mut byte_id = [0u32; 256];
        for b in 0..256usize { byte_id[b] = vocab[&vec![b as u8]]; }
        let mut merges = AHashMap::new();
        for (rank, m) in j["model"]["merges"].as_array().unwrap().iter().enumerate() {
            let a = tobytes(m[0].as_str().unwrap()); let b = tobytes(m[1].as_str().unwrap());
            let mut ab = a.clone(); ab.extend_from_slice(&b);
            merges.insert((vocab[&a], vocab[&b]), (rank as u32, vocab[&ab]));
        }
        let mut pats = vec![]; let mut special_ids = vec![];
        for t in j["added_tokens"].as_array().unwrap() { pats.push(t["content"].as_str().unwrap().to_string()); special_ids.push(t["id"].as_u64().unwrap() as u32); }
        let specials = AhoCorasick::builder().match_kind(MatchKind::LeftmostLongest).build(&pats).unwrap();
        let mut replaces = vec![];
        for n in j["normalizer"]["normalizers"].as_array().unwrap() {
            if n["type"] == "Replace" { replaces.push((n["pattern"]["String"].as_str().unwrap().to_string(), n["content"].as_str().unwrap().to_string())); }
        }
        let pat = j["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"].as_str().unwrap();
        // the pattern ends with `|\s*[\r\n]+|\s+(?!\S)|\s+`: the last two alternatives are done by hand (the regex crate has no lookahead)
        let cut = pat.rfind("|\\s+(?!\\S)|\\s+").expect("pattern tail");
        let head = &pat[..cut];
        let pre = Regex::new(head).unwrap();
        P1536 { vocab, byte_id, merges, specials, special_ids, replaces, pre }
    }

    pub fn normalize_pub(&self, s: &str) -> String { self.normalize(s) }
    fn normalize(&self, s: &str) -> String {
        let mut t: String = if s.is_ascii() { return s.to_string(); } else { s.nfc().collect() };
        for (a, b) in &self.replaces { if t.contains(a.as_str()) { t = t.replace(a.as_str(), b); } }
        t
    }

    fn bpe(&self, word: &[u8], out: &mut Vec<u32>) {
        if let Some(&id) = self.vocab.get(word) { out.push(id); return; } // ignore_merges
        let n = word.len();
        if n == 1 { out.push(self.byte_id[word[0] as usize]); return; }
        let mut id: Vec<u32> = word.iter().map(|&b| self.byte_id[b as usize]).collect();
        let mut prev: Vec<i32> = (0..n as i32).map(|i| i - 1).collect();
        let mut next: Vec<i32> = (0..n as i32).map(|i| if i + 1 < n as i32 { i + 1 } else { -1 }).collect();
        let mut alive = vec![true; n];
        let mut heap: BinaryHeap<(Reverse<u32>, Reverse<usize>, u32)> = BinaryHeap::new();
        for i in 0..n - 1 { if let Some(&(r, nid)) = self.merges.get(&(id[i], id[i + 1])) { heap.push((Reverse(r), Reverse(i), nid)); } }
        while let Some((_, Reverse(pos), nid)) = heap.pop() {
            if !alive[pos] { continue; }
            let nx = next[pos]; if nx < 0 { continue; }
            let nx = nx as usize;
            match self.merges.get(&(id[pos], id[nx])) { Some(&(_, new_id)) if new_id == nid => {}, _ => continue }
            id[pos] = nid; alive[nx] = false; next[pos] = next[nx];
            if next[nx] >= 0 { prev[next[nx] as usize] = pos as i32; }
            if prev[pos] >= 0 { let p = prev[pos] as usize; if let Some(&(r, nn)) = self.merges.get(&(id[p], id[pos])) { heap.push((Reverse(r), Reverse(p), nn)); } }
            if next[pos] >= 0 { let q = next[pos] as usize; if let Some(&(r, nn)) = self.merges.get(&(id[pos], id[q])) { heap.push((Reverse(r), Reverse(pos), nn)); } }
        }
        let mut i = 0i32; while i >= 0 { if alive[i as usize] { out.push(id[i as usize]); } i = next[i as usize]; }
    }

    fn word(&self, w: &[u8], out: &mut Vec<u32>) {
        CACHE.with(|c| {
            let mut c = c.borrow_mut();
            if let Some(v) = c.get(w) { out.extend_from_slice(v); return; }
            let mut v = Vec::new(); self.bpe(w, &mut v);
            out.extend_from_slice(&v);
            if c.len() > 2_000_000 { c.clear(); }
            c.insert(w.to_vec(), v);
        });
    }

    fn pretok(&self, s: &str, out: &mut Vec<u32>) {
        let h = s.as_bytes(); let n = h.len(); let mut p = 0usize;
        while p < n {
            let input = Input::new(h).span(p..n).anchored(Anchored::Yes);
            if let Some(m) = self.pre.search(&input) {
                let e = m.end().max(p + 1); self.word(&h[p..e], out); p = e; continue;
            }
            // not matched by the regex part: whitespace handled by `\s+(?!\S)|\s+`
            let rest = &s[p..];
            let c0 = rest.chars().next().unwrap();
            if !c0.is_whitespace() { let l = c0.len_utf8(); self.word(&h[p..p + l], out); p += l; continue; }
            let mut e = p; let mut last_start = p;
            for (i, c) in rest.char_indices() { if c.is_whitespace() { last_start = p + i; e = p + i + c.len_utf8(); } else { break; } }
            let piece_end = if e == n { e } else if last_start > p { last_start } else { e };
            self.word(&h[p..piece_end], out); p = piece_end;
        }
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 4);
        let mut last = 0usize;
        for m in self.specials.find_iter(text) {
            if m.start() > last { let seg = self.normalize(&text[last..m.start()]); self.pretok(&seg, &mut out); }
            out.push(self.special_ids[m.pattern().as_usize()]);
            last = m.end();
        }
        if last < text.len() { let seg = self.normalize(&text[last..]); self.pretok(&seg, &mut out); }
        out
    }
}
