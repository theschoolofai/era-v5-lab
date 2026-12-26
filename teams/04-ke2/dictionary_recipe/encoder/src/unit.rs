//! unit mode: the top-K dictionary encoder (port of unit_encode_topk.py: atoms -> pieces -> merge rounds -> expansion), exact.
use crate::p1536::P1536;
use ahash::AHashMap;
use regex_automata::meta::Regex;
use std::cell::RefCell;
use unicode_general_category::{get_general_category, GeneralCategory};
use unicode_normalization::char::canonical_combining_class;

pub struct Unit {
    pub p: P1536,
    pat: Regex,
    fpat: Option<Regex>,          // forced placeholders ( ?<NAME>), matched first, anywhere; the text between them is atomised by pat
    atoms: AtomHt,                                // open-addressing hash of the atom strings (id + 1; 0 = empty), over the arena
    atom_start: &'static [u32], atom_len: &'static [u32], arena: &'static [u8],
    left: &'static [u32], right: &'static [u32], rowpos: &'static [u32], inv: &'static [u32],   // mmap of the table files: shared by every process on the node
    nr: usize, rules_path: String, rounds_cell: std::sync::OnceLock<Vec<(Vec<u64>, Vec<u32>)>>,   // per round: sorted keys, new ids (the numpy `sel`, `ids`); only the slow reference path needs them
    slots: &'static [Slot], shift: u32, flat: &'static [(u32, u32)],    // open-addressing: key -> (off,len) into flat of (round,new id) ascending by round
    maxid: u32, cap: usize, t_long: usize, dbg: bool, prof: bool,
}

#[repr(C)] #[derive(Clone, Copy)] pub struct Slot { k: u64, off: u32, len: u32 }
pub struct AtomHt { t: &'static [u32] }
fn hash_bytes(b: &[u8]) -> u64 {
    let mut x: u64 = 0x9E3779B97F4A7C15 ^ (b.len() as u64); let mut c = b;
    while c.len() >= 8 { x = (x ^ u64::from_le_bytes(c[..8].try_into().unwrap())).wrapping_mul(0xff51afd7ed558ccd).rotate_left(29); c = &c[8..]; }
    if !c.is_empty() { let mut t = [0u8; 8]; t[..c.len()].copy_from_slice(c); x = (x ^ u64::from_le_bytes(t)).wrapping_mul(0xff51afd7ed558ccd).rotate_left(29); }
    x
}
fn mmap_file(path: &str) -> &'static [u8] {
    let f = std::fs::File::open(path).unwrap_or_else(|e| panic!("{}: {}", path, e));
    let m = unsafe { memmap2::Mmap::map(&f).unwrap() };
    let b: &'static [u8] = unsafe { std::slice::from_raw_parts(m.as_ptr(), m.len()) };
    std::mem::forget(m); b
}
fn mmap_u32(path: &str) -> &'static [u32] {
    let b = mmap_file(path); assert!(cfg!(target_endian = "little") && b.len() % 4 == 0 && (b.as_ptr() as usize) % 4 == 0, "{}: cannot be read as little-endian u32", path);
    unsafe { std::slice::from_raw_parts(b.as_ptr() as *const u32, b.len() / 4) }
}
struct Built { slots: Vec<Slot>, shift: u32, flat: Vec<(u32, u32)>, atom_start: Vec<u32>, atom_len: Vec<u32>, ht: Vec<u32>, nr: usize }
const IDX_MAGIC: u64 = 0x31_5844_4954_5553;   // "SUTIDX1"
fn layout_ok() -> bool {
    let t = (1u32, 2u32); let a: [u32; 2] = unsafe { std::mem::transmute(t) };
    cfg!(target_endian = "little") && std::mem::size_of::<Slot>() == 16 && std::mem::size_of::<(u32, u32)>() == 8 && a == [1, 2]
}
fn align64(n: usize) -> usize { (n + 63) & !63 }
fn write_index(path: &str, atoms_len: u64, rules_len: u64, maxid: u32, b: &Built) -> std::io::Result<()> {
    use std::io::Write;
    let tmp = format!("{}.tmp{}", path, std::process::id());
    let mut f = std::io::BufWriter::new(std::fs::File::create(&tmp)?);
    let hdr = [IDX_MAGIC, atoms_len, rules_len, maxid as u64, b.nr as u64, b.slots.len() as u64, b.flat.len() as u64, b.atom_start.len() as u64, b.ht.len() as u64, b.shift as u64];
    for h in hdr { f.write_all(&h.to_le_bytes())?; }
    let mut pos = hdr.len() * 8; let pad = |f: &mut std::io::BufWriter<std::fs::File>, pos: &mut usize| -> std::io::Result<()> { let n = align64(*pos) - *pos; f.write_all(&vec![0u8; n])?; *pos += n; Ok(()) };
    pad(&mut f, &mut pos)?;
    for s in &b.slots { f.write_all(&s.k.to_le_bytes())?; f.write_all(&s.off.to_le_bytes())?; f.write_all(&s.len.to_le_bytes())?; } pos += 16 * b.slots.len(); pad(&mut f, &mut pos)?;
    for x in &b.flat { f.write_all(&x.0.to_le_bytes())?; f.write_all(&x.1.to_le_bytes())?; } pos += 8 * b.flat.len(); pad(&mut f, &mut pos)?;
    for x in &b.atom_start { f.write_all(&x.to_le_bytes())?; } pos += 4 * b.atom_start.len(); pad(&mut f, &mut pos)?;
    for x in &b.atom_len { f.write_all(&x.to_le_bytes())?; } pos += 4 * b.atom_len.len(); pad(&mut f, &mut pos)?;
    for x in &b.ht { f.write_all(&x.to_le_bytes())?; }
    f.flush()?; drop(f); std::fs::rename(&tmp, path)?; Ok(())
}
#[allow(clippy::type_complexity)]
fn try_index(path: &str, atoms_len: u64, rules_len: u64, maxid: u32, nr: usize) -> Option<(&'static [Slot], u32, &'static [(u32, u32)], &'static [u32], &'static [u32], AtomHt)> {
    if !layout_ok() || !std::path::Path::new(path).is_file() { return None; }
    let m = mmap_file(path); if m.len() < 80 { return None; }
    let h = |i: usize| u64::from_le_bytes(m[i * 8..i * 8 + 8].try_into().unwrap());
    if h(0) != IDX_MAGIC || h(1) != atoms_len || h(2) != rules_len || h(3) != maxid as u64 || h(4) != nr as u64 { return None; }
    let (ns, nf, na, nh, shift) = (h(5) as usize, h(6) as usize, h(7) as usize, h(8) as usize, h(9) as u32);
    let mut pos = align64(80); let o_slots = pos; pos = align64(pos + 16 * ns); let o_flat = pos; pos = align64(pos + 8 * nf); let o_as = pos; pos = align64(pos + 4 * na); let o_al = pos; pos = align64(pos + 4 * na); let o_ht = pos; pos += 4 * nh;
    if pos != m.len() { return None; }
    let base = m.as_ptr();
    unsafe { Some((std::slice::from_raw_parts(base.add(o_slots) as *const Slot, ns), shift, std::slice::from_raw_parts(base.add(o_flat) as *const (u32, u32), nf),
        std::slice::from_raw_parts(base.add(o_as) as *const u32, na), std::slice::from_raw_parts(base.add(o_al) as *const u32, na), AtomHt { t: std::slice::from_raw_parts(base.add(o_ht) as *const u32, nh) })) }
}

fn rd_u32(p: &str) -> Vec<u32> { let b = std::fs::read(p).unwrap(); b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() }
pub struct Uni { m: Vec<(u32, u32)>, c9: Vec<(u32, u32)>, w: String, s: String }
static UNI: std::sync::OnceLock<Uni> = std::sync::OnceLock::new();
fn inr(t: &[(u32, u32)], c: u32) -> bool { match t.binary_search_by(|&(a, b)| if c < a { std::cmp::Ordering::Greater } else if c > b { std::cmp::Ordering::Less } else { std::cmp::Ordering::Equal }) { Ok(_) => true, Err(_) => false } }
fn load_uni(dir: &str) {
    let txt = std::fs::read_to_string(format!("{}/uni.txt", dir)).unwrap();
    let (mut m, mut c9, mut w, mut s) = (vec![], vec![], String::new(), String::new());
    for l in txt.lines() { let f: Vec<&str> = l.split(' ').collect(); let a: u32 = f[1].parse().unwrap(); let b: u32 = f[2].parse().unwrap();
        match f[0] { "M" => m.push((a, b)), "C9" => c9.push((a, b)), "W" => w.push_str(&format!("\\x{{{:x}}}-\\x{{{:x}}}", a, b)), "S" => s.push_str(&format!("\\x{{{:x}}}-\\x{{{:x}}}", a, b)), _ => {} } }
    let _ = UNI.set(Uni { m, c9, w, s });
}
fn is_m(c: char) -> bool { inr(&UNI.get().unwrap().m, c as u32) }
fn ccc9(c: char) -> bool { inr(&UNI.get().unwrap().c9, c as u32) }
fn is_zw(c: char) -> bool { c == '\u{200c}' || c == '\u{200d}' }
fn indic(s: &str) -> bool { s.chars().any(|c| (0x0900..=0x0DFF).contains(&(c as u32))) }

pub fn aksharas(s: &str) -> Vec<String> {
    let mut out: Vec<String> = vec![]; let mut cur = String::new();
    for ch in s.chars() {
        if !cur.is_empty() && !(is_m(ch) || is_zw(ch) || ccc9(cur.chars().last().unwrap())) { out.push(std::mem::take(&mut cur)); cur.push(ch); } else { cur.push(ch); }
    }
    if !cur.is_empty() { out.push(cur); }
    if out.len() > 1 && out[0] == " " { let m = format!(" {}", out[1]); let mut o = vec![m]; o.extend(out.drain(2..)); out = o; }
    out
}

pub fn split_cap(s: &str, cap: usize) -> Vec<String> {
    if s.len() <= cap { return vec![s.to_string()]; }
    let ch: Vec<char> = s.chars().collect(); let n = ch.len();
    let ok = |k: usize| -> bool { let c = ch[k]; let p = ch[k - 1]; !(is_m(c) || is_zw(c) || ccc9(p)) };
    let mut out = vec![]; let mut i = 0;
    while i < n {
        let mut j = i; let mut b = 0;
        while j < n && b + ch[j].len_utf8() <= cap { b += ch[j].len_utf8(); j += 1; }
        if j >= n { out.push(ch[i..].iter().collect::<String>()); break; }
        let mut k = j;
        while k > i + 1 && !ok(k) { k -= 1; }
        if !(k > i && ok(k)) { k = j; }
        out.push(ch[i..k].iter().collect::<String>()); i = k;
    }
    out
}

pub static T_NORM: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static T_SPLIT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static T_MERGE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static T_OUT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
use std::sync::atomic::Ordering::Relaxed;
thread_local! { static ACACHE: RefCell<Vec<u32>> = RefCell::new(vec![u32::MAX; 1 << 18]); }
thread_local! { static EXP: RefCell<AHashMap<u32, Vec<u32>>> = RefCell::new(AHashMap::new()); }

impl Unit {
    pub fn load(tok: &str, dir: &str) -> Unit {
        let meta: serde_json::Value = serde_json::from_slice(&std::fs::read(format!("{}/meta.json", dir)).unwrap()).unwrap();
        let maxid = meta["maxid"].as_u64().unwrap() as u32;
        let nr = meta["rounds"].as_u64().unwrap() as usize;
        // the four id tables are memory-mapped: N worker processes on one node share one copy in the page cache (no heap copy, no parse)
        let left = mmap_u32(&format!("{}/left.u32", dir)); let right = mmap_u32(&format!("{}/right.u32", dir));
        let rowpos = mmap_u32(&format!("{}/rowpos.u32", dir)); let inv = mmap_u32(&format!("{}/inv.u32", dir));
        let rules_path = format!("{}/rules.u32", dir);
        let atoms_path = format!("{}/atoms.bin", dir);
        let arena: &'static [u8] = mmap_file(&atoms_path);
        let (atoms_len, rules_len) = (arena.len() as u64, std::fs::metadata(&rules_path).unwrap().len());
        let idx_path = std::env::var("SUPERTOK_INDEX").unwrap_or_else(|_| format!("{}/unit_index.bin", dir));   // a read-only tables folder: point this at a writable file
        let (slots, shift, flat, atom_start, atom_len, atoms) = match try_index(&idx_path, atoms_len, rules_len, maxid, nr) {
            Some(x) => x,
            None => {   // first load on this node (or the tables changed): build the indexes from rules.u32 and atoms.bin, then write unit_index.bin for every later process
                let b = Self::build(&rules_path, arena, nr, maxid);
                if layout_ok() { if let Err(e) = write_index(&idx_path, atoms_len, rules_len, maxid, &b) { eprintln!("unit index not written ({}): {}", idx_path, e); } }
                let sl: &'static [Slot] = Box::leak(b.slots.into_boxed_slice()); let fl: &'static [(u32, u32)] = Box::leak(b.flat.into_boxed_slice());
                let st: &'static [u32] = Box::leak(b.atom_start.into_boxed_slice()); let ln: &'static [u32] = Box::leak(b.atom_len.into_boxed_slice()); let ht: &'static [u32] = Box::leak(b.ht.into_boxed_slice());
                (sl, b.shift, fl, st, ln, AtomHt { t: ht })
            }
        };
        load_uni(dir); let u = UNI.get().unwrap(); let w = u.w.clone(); let sp = u.s.clone();
        let pat = Regex::new(&format!(r"\n+[ \t]*|\\[A-Za-z]+| ?[{w}]+(?:[.\-:/@][{w}]+)*| ?[^{sp}{w}]+| +|[{sp}]")).unwrap();
        let fnames: Vec<String> = meta["forced"].as_array().map(|a| a.iter().filter_map(|v| v.as_str()).filter(|x| !x.starts_with(' ')).map(|x| x[1..x.len() - 1].to_string()).collect()).unwrap_or_default();
        let fpat = if fnames.is_empty() { None } else { Some(Regex::new(&format!(r" ?<(?:{})>", fnames.join("|"))).unwrap()) };
        Unit { p: P1536::load(tok), pat, fpat, atoms, atom_start, atom_len, arena, left, right, rowpos, inv, nr, rules_path, rounds_cell: std::sync::OnceLock::new(), slots, shift, flat, maxid,
               cap: meta["cap"].as_u64().unwrap() as usize, t_long: meta["t_long"].as_u64().unwrap() as usize, dbg: std::env::var("DBG_ARR").is_ok(), prof: std::env::var("PROF_RE").is_ok() }
    }

    fn read_rounds(rules_path: &str, nr: usize) -> Vec<(Vec<u64>, Vec<u32>)> {
        let flat = rd_u32(rules_path);
        let mut rounds: Vec<(Vec<u64>, Vec<u32>)> = vec![(vec![], vec![]); nr];
        for r in flat.chunks_exact(4) { let k = ((r[1] as u64) << 24) | r[2] as u64; rounds[r[0] as usize].0.push(k); rounds[r[0] as usize].1.push(r[3]); }
        // numpy `sel` is sorted ascending; keep that order (the export wrote them sorted by key already; assert)
        for (k, _) in &rounds { assert!(k.windows(2).all(|w| w[0] < w[1]), "rule keys must be sorted per round"); }
        rounds
    }
    fn rounds(&self) -> &Vec<(Vec<u64>, Vec<u32>)> { self.rounds_cell.get_or_init(|| Self::read_rounds(&self.rules_path, self.nr)) }

    fn build(rules_path: &str, arena: &'static [u8], nr: usize, maxid: u32) -> Built {
        let rounds = Self::read_rounds(rules_path, nr);
        let mut tmp: AHashMap<u64, Vec<(u32, u32)>> = AHashMap::with_capacity(2_000_000);
        for (r, (ks, ids)) in rounds.iter().enumerate() { for (k, id) in ks.iter().zip(ids.iter()) { tmp.entry(*k).or_default().push((r as u32, *id)); } }
        let nk = tmp.len(); let mut bits = 1u32; while (1usize << bits) < nk * 2 { bits += 1; }
        let mut slots: Vec<Slot> = vec![Slot { k: 0, off: 0, len: 0 }; 1usize << bits]; let shift = 64 - bits; let mut flat: Vec<(u32, u32)> = Vec::new();
        for (k, v) in tmp.into_iter() { let mut h = (k.wrapping_mul(0x9E3779B97F4A7C15) >> shift) as usize; while slots[h].k != 0 { h = (h + 1) & ((1usize << bits) - 1); } slots[h] = Slot { k, off: flat.len() as u32, len: v.len() as u32 }; flat.extend_from_slice(&v); }
        let mut atom_start = vec![u32::MAX; maxid as usize + 2]; let mut atom_len = vec![0u32; maxid as usize + 2];
        let mut n_atoms = 0usize; let mut p = 0usize;
        while p < arena.len() { let len = u32::from_le_bytes(arena[p + 4..p + 8].try_into().unwrap()) as usize; n_atoms += 1; p += 8 + len; }
        let mut hb = 1u32; while (1usize << hb) < n_atoms * 2 { hb += 1; }
        let mask = (1usize << hb) - 1; let mut ht = vec![0u32; 1usize << hb];
        p = 0;
        while p < arena.len() {
            let id = u32::from_le_bytes(arena[p..p + 4].try_into().unwrap()); let len = u32::from_le_bytes(arena[p + 4..p + 8].try_into().unwrap()) as usize;
            let st = p + 8; let sbytes = &arena[st..st + len];
            atom_start[id as usize] = st as u32; atom_len[id as usize] = len as u32;
            let x = hash_bytes(sbytes); let mut h = ((x ^ (x >> 32)) as usize) & mask;
            loop {
                let e = ht[h];
                if e == 0 { ht[h] = id + 1; break; }
                let o = (e - 1) as usize; let (os, ol) = (atom_start[o] as usize, atom_len[o] as usize);
                if ol == len && &arena[os..os + ol] == sbytes { break; }      // the first id of a string wins (as AHashMap::entry().or_insert did)
                h = (h + 1) & mask;
            }
            p += 8 + len;
        }
        Built { slots, shift, flat, atom_start, atom_len, ht, nr }
    }

    #[inline(always)]
    fn atom_get(&self, b: &[u8], x: u64) -> Option<u32> {
        let t = self.atoms.t; let mask = t.len() - 1; let mut h = ((x ^ (x >> 32)) as usize) & mask;
        loop { let e = unsafe { *t.get_unchecked(h) }; if e == 0 { return None; } if self.arena_eq(e - 1, b) { return Some(e - 1); } h = (h + 1) & mask; }
    }

    #[inline(always)]
    fn rg(&self, k: u64) -> Option<&[(u32, u32)]> {
        let mask = self.slots.len() - 1; let mut h = (k.wrapping_mul(0x9E3779B97F4A7C15) >> self.shift) as usize;
        loop { let s = unsafe { self.slots.get_unchecked(h) }; if s.k == k { return Some(&self.flat[s.off as usize..(s.off + s.len) as usize]); } if s.k == 0 { return None; } h = (h + 1) & mask; }
    }

    #[inline(always)]
    fn lookup(&self, b: &[u8]) -> Option<u32> {
        let x = hash_bytes(b);
        let slot = ((x ^ (x >> 32)) as usize) & ((1 << 18) - 1);
        ACACHE.with(|c| { let mut c = c.borrow_mut(); let e = c[slot];
            if e != u32::MAX && self.arena_eq(e, b) { return Some(e); }
            match self.atom_get(b, x) { Some(id) => { c[slot] = id; Some(id) } None => None } })
    }
    #[inline(always)]
    fn arena_eq(&self, id: u32, b: &[u8]) -> bool { let s = self.atom_start[id as usize] as usize; let l = self.atom_len[id as usize] as usize; l == b.len() && &self.arena[s..s + l] == b }

    fn atom_str(&self, id: u32) -> &str { let s = self.atom_start[id as usize] as usize; std::str::from_utf8(&self.arena[s..s + self.atom_len[id as usize] as usize]).unwrap() }

    fn expand(&self, i: u32, out: &mut Vec<u32>) {
        let rp0 = self.rowpos[i as usize]; if rp0 != u32::MAX { out.push(self.inv[rp0 as usize]); return; }
        let hit = EXP.with(|c| { if let Some(v) = c.borrow().get(&i) { out.extend_from_slice(v); true } else { false } });
        if hit { return; }
        let mut v = Vec::new();
        let rp = self.rowpos[i as usize];
        if rp != u32::MAX { v.push(self.inv[rp as usize]); }
        else if self.left[i as usize] != 0 { self.expand(self.left[i as usize], &mut v); self.expand(self.right[i as usize], &mut v); }
        else { let ids = self.p.encode(self.atom_str(i)); v.extend(ids.iter().map(|&x| self.inv[x as usize])); }
        out.extend_from_slice(&v);
        EXP.with(|c| { let mut c = c.borrow_mut(); if c.len() > 3_000_000 { c.clear(); } c.insert(i, v); });
    }

    /// exact port of the numpy `apply` of one round
    fn apply(arr: &[u32], sel: &[u64], ids: &[u32]) -> Vec<u32> {
        let n = arr.len(); if n < 2 { return arr.to_vec(); }
        let mut pos = vec![usize::MAX; n - 1];
        for i in 0..n - 1 {
            if arr[i] != 0 && arr[i + 1] != 0 { let key = ((arr[i] as u64) << 24) | arr[i + 1] as u64; if let Ok(p) = sel.binary_search(&key) { pos[i] = p; } }
        }
        let mut new = arr.to_vec(); let mut keep = vec![true; n];
        let mut i = 0;
        while i < n - 1 {
            if pos[i] == usize::MAX { i += 1; continue; }
            let mut j = i; while j < n - 1 && pos[j] != usize::MAX { j += 1; }      // run of consecutive candidates i..j
            let mut o = 0; for k in i..j { if o % 2 == 0 { new[k] = ids[pos[k]]; keep[k + 1] = false; } o += 1; }
            i = j;
        }
        new.iter().zip(keep.iter()).filter(|(_, &k)| k).map(|(&v, _)| v).collect()
    }

    /// bucketed merge: exactly the numpy per-round snapshot semantics (see apply), near linear
    fn merge_fast(&self, arr: &[u32]) -> Vec<u32> {
        let n = arr.len(); if n < 3 { return arr.to_vec(); }
        const NIL: u32 = u32::MAX;
        let mut id: Vec<u32> = arr.to_vec();
        let mut next: Vec<u32> = (0..n as u32).map(|i| if (i as usize) + 1 < n { i + 1 } else { NIL }).collect();
        let mut prev: Vec<u32> = (0..n as u32).map(|i| if i > 0 { i - 1 } else { NIL }).collect();
        let mut alive = vec![true; n];
        let nr = self.nr;
        let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); nr];
        for i in 1..n - 1 { if let Some(rs) = self.rg((((id[i] as u64) << 24) | id[i + 1] as u64)) { for &(r, _) in rs.iter() { buckets[r as usize].push(i as u32); } } }
        let mut cand: Vec<(u32, u32)> = Vec::new(); let mut chosen: Vec<(u32, u32)> = Vec::new();
        for r in 0..nr {
            if buckets[r].is_empty() { continue; }
            let mut b = std::mem::take(&mut buckets[r]); b.sort_unstable(); b.dedup();
            cand.clear();
            for &i in &b {
                if !alive[i as usize] { continue; }
                let j = next[i as usize]; if j == NIL { continue; }
                if id[i as usize] == 0 || id[j as usize] == 0 { continue; }
                if let Some(rs) = self.rg((((id[i as usize] as u64) << 24) | id[j as usize] as u64)) { if let Some(&(_, nid)) = rs.iter().find(|&&(rr, _)| rr as usize == r) { cand.push((i, nid)); } }
            }
            chosen.clear();
            let mut k = 0;
            while k < cand.len() {
                // run of consecutive candidates: cand[k+1].0 == next[cand[k].0]
                let mut o = 0; let mut m = k;
                loop {
                    if o % 2 == 0 { chosen.push(cand[m]); }
                    o += 1;
                    if m + 1 < cand.len() && cand[m + 1].0 == next[cand[m].0 as usize] { m += 1; } else { break; }
                }
                k = m + 1;
            }
            for &(i, nid) in &chosen { let j = next[i as usize]; id[i as usize] = nid; alive[j as usize] = false; let nj = next[j as usize]; next[i as usize] = nj; if nj != NIL { prev[nj as usize] = i; } }
            for &(i, _) in &chosen {
                let p = prev[i as usize]; let nx = next[i as usize];
                if p != NIL && p != 0 { if let Some(rs) = self.rg((((id[p as usize] as u64) << 24) | id[i as usize] as u64)) { for &(rr, _) in rs.iter() { if rr as usize > r { buckets[rr as usize].push(p); } } } }
                if nx != NIL { if let Some(rs) = self.rg((((id[i as usize] as u64) << 24) | id[nx as usize] as u64)) { for &(rr, _) in rs.iter() { if rr as usize > r { buckets[rr as usize].push(i); } } } }
            }
        }
        let mut out = Vec::with_capacity(n); let mut i = 0u32;
        while i != NIL { out.push(id[i as usize]); i = next[i as usize]; }
        out
    }

    /// atom spans of norm: forced placeholders first (leftmost, anywhere), then the property regex on every gap between them
    fn spans(&self, norm: &str) -> Vec<(usize, usize)> {
        let mut v = Vec::new();
        let b = norm.as_bytes();
        match &self.fpat {
            None => { for m in self.pat.find_iter(b) { v.push((m.start(), m.end())); } }
            Some(f) => {
                let mut prev = 0usize;
                for fm in f.find_iter(b) {
                    for m in self.pat.find_iter(&b[prev..fm.start()]) { v.push((prev + m.start(), prev + m.end())); }
                    v.push((fm.start(), fm.end())); prev = fm.end();
                }
                for m in self.pat.find_iter(&b[prev..]) { v.push((prev + m.start(), prev + m.end())); }
            }
        }
        v
    }

    pub fn encode_chunk(&self, text: &str, out_ids: &mut Vec<u32>, slow_only: bool) {
        let t0 = std::time::Instant::now();
        let norm = self.p.normalize_pub(text);
        T_NORM.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed); let t1 = std::time::Instant::now();
        let mut arr: Vec<u32> = vec![0];
        let mut fb: AHashMap<Vec<u8>, u32> = AHashMap::new(); let mut fbv: Vec<String> = vec![];
        let mut push_piece = |p: &str, arr: &mut Vec<u32>, _atoms: &()| {
            if let Some(id) = self.lookup(p.as_bytes()) { arr.push(id); }
            else { let id = *fb.entry(p.as_bytes().to_vec()).or_insert_with(|| { fbv.push(p.to_string()); self.maxid + fbv.len() as u32 }); arr.push(id); }
        };
        for (ms, me) in self.spans(&norm) {
            let a = &norm[ms..me];
            if self.prof { arr.push(me as u32); continue; }
            let in_atoms = self.lookup(a.as_bytes()).is_some();
            if in_atoms && (a.len() <= self.t_long || !indic(a)) { push_piece(a, &mut arr, &()); }
            else if indic(a) { for p in aksharas(a) { push_piece(&p, &mut arr, &()); } }
            else if in_atoms { for p in split_cap(a, self.cap) { push_piece(&p, &mut arr, &()); } }
            else { push_piece(a, &mut arr, &()); }
        }
        if self.dbg { if let Ok(p) = std::env::var("DBG_ARR") { let mut b = Vec::new(); for x in &arr { b.extend_from_slice(&x.to_le_bytes()); } std::fs::write(p, b).unwrap(); } }
        T_SPLIT.fetch_add(t1.elapsed().as_nanos() as u64, Relaxed); let t2 = std::time::Instant::now();
        if self.prof { return; }
        if slow_only { for (sel, ids) in self.rounds() { arr = Self::apply(&arr, sel, ids); } } else { arr = self.merge_fast(&arr); }
        T_MERGE.fetch_add(t2.elapsed().as_nanos() as u64, Relaxed); let t3 = std::time::Instant::now();
        for &x in &arr[1..] {
            if x > self.maxid { for id in self.p.encode(&fbv[(x - self.maxid - 1) as usize]) { out_ids.push(self.inv[id as usize]); } }
            else { self.expand(x, out_ids); }
        }
        T_OUT.fetch_add(t3.elapsed().as_nanos() as u64, Relaxed);
    }
}
