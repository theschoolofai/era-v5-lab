//! sigkernel: the arithmetic of dedup/part_signature.py, byte for byte, as a long-lived worker (evidence for #1803:
//! used by kernel_signer.py in this folder, never by the pipeline).
//!
//! Python keeps what is text work (the H1 key, the number digest, code tokenising) and sends each document's word key
//! or code tokens here; this worker returns the document's distinct 5-gram hashes (sorted, as np.unique gives them)
//! and its MinHash signature. It reproduces, exactly:
//!   - pandas.util.hash_array(object array of str, categorize=False): SipHash-2-4 of each value's UTF-8 bytes with
//!     pandas' default key "0123456789123456", then the splitmix64 finaliser;
//!   - jaccard_matrix.gram_hashes(units, k): per window, the sum of unit hashes times one odd multiplier per position,
//!     then the splitmix64 finaliser; distinct and sorted;
//!   - jaccard_matrix.shingles(key, k): words = key split on single spaces; fewer than k words gives the whole key as
//!     one unit (k = 1); an empty key gives nothing;
//!   - minhash_overlap.signature(s, a, b): for each hash i, the smallest splitmix64(g * a[i] + b[i]) over the grams
//!     (all u64::MAX when there are none). a and b come from Python (numpy's generator), once, at start.
//!
//! Protocol on stdin / stdout, little endian, one process per signer:
//!   start    "SIGK1" | u32 hashes | u32 k | hashes x u64 a | hashes x u64 b
//!   request  u32 n_docs, then per document: u8 kind
//!              kind 0 (word key):     u32 len | key bytes (UTF-8)
//!              kind 1 (code tokens):  u32 n_tokens | per token: u32 len | bytes
//!   reply    per document: u32 n_words (kind 0; 0 for kind 1) | u32 n_grams | n_grams x u64 | hashes x u64
//!   end      u32 0xFFFFFFFF as n_docs, or end of input
use std::io::{self, BufReader, BufWriter, Read, Write};

const POSITION: [u64; 8] = [
    0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9, 0xD6E8FEB86659FD93,
    0xFF51AFD7ED558CCD, 0xC4CEB9FE1A85EC53, 0x27D4EB2F165667C5, 0x94D049BB133111EB,
];
const PANDAS_KEY: &[u8; 16] = b"0123456789123456";

#[inline(always)]
fn mix(mut z: u64) -> u64 {
    z ^= z >> 30;
    z = z.wrapping_mul(0xBF58476D1CE4E5B9);
    z ^= z >> 27;
    z = z.wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

/// SipHash-2-4, as pandas' hashing.pyx computes it (the reference implementation).
struct Sip {
    k0: u64,
    k1: u64,
}

impl Sip {
    fn new(key: &[u8; 16]) -> Sip {
        Sip { k0: u64::from_le_bytes(key[0..8].try_into().unwrap()), k1: u64::from_le_bytes(key[8..16].try_into().unwrap()) }
    }

    #[inline(always)]
    fn round(v: &mut [u64; 4]) {
        v[0] = v[0].wrapping_add(v[1]); v[1] = v[1].rotate_left(13); v[1] ^= v[0]; v[0] = v[0].rotate_left(32);
        v[2] = v[2].wrapping_add(v[3]); v[3] = v[3].rotate_left(16); v[3] ^= v[2];
        v[0] = v[0].wrapping_add(v[3]); v[3] = v[3].rotate_left(21); v[3] ^= v[0];
        v[2] = v[2].wrapping_add(v[1]); v[1] = v[1].rotate_left(17); v[1] ^= v[2]; v[2] = v[2].rotate_left(32);
    }

    fn hash(&self, data: &[u8]) -> u64 {
        let mut v = [self.k0 ^ 0x736f6d6570736575, self.k1 ^ 0x646f72616e646f6d,
                     self.k0 ^ 0x6c7967656e657261, self.k1 ^ 0x7465646279746573];
        let len = data.len();
        let mut chunks = data.chunks_exact(8);
        for c in &mut chunks {
            let m = u64::from_le_bytes(c.try_into().unwrap());
            v[3] ^= m;
            Sip::round(&mut v);
            Sip::round(&mut v);
            v[0] ^= m;
        }
        let rest = chunks.remainder();
        let mut b: u64 = (len as u64) << 56;
        for (i, &byte) in rest.iter().enumerate() {
            b |= (byte as u64) << (8 * i);
        }
        v[3] ^= b;
        Sip::round(&mut v);
        Sip::round(&mut v);
        v[0] ^= b;
        v[2] ^= 0xff;
        for _ in 0..4 {
            Sip::round(&mut v);
        }
        v[0] ^ v[1] ^ v[2] ^ v[3]
    }
}

struct Kernel {
    sip: Sip,
    k: usize,
    a: Vec<u64>,
    b: Vec<u64>,
    unit: Vec<u64>,
    grams: Vec<u64>,
    sig: Vec<u64>,
}

impl Kernel {
    /// jaccard_matrix.gram_hashes over `units` with window `k`, distinct and sorted, into self.grams.
    fn gram_hashes<'a, I: Iterator<Item = &'a [u8]>>(&mut self, units: I, k: usize) {
        self.unit.clear();
        for u in units {
            self.unit.push(mix(self.sip.hash(u)));
        }
        self.grams.clear();
        if self.unit.len() < k {
            return;
        }
        let n = self.unit.len() - k + 1;
        for i in 0..n {
            let mut z: u64 = 0;
            for j in 0..k {
                z = z.wrapping_add(self.unit[i + j].wrapping_mul(POSITION[j]));
            }
            self.grams.push(mix(z));
        }
        self.grams.sort_unstable();
        self.grams.dedup();
    }

    /// minhash_overlap.signature over self.grams, into self.sig.
    fn signature(&mut self) {
        let h = self.a.len();
        self.sig.clear();
        self.sig.resize(h, u64::MAX);
        if self.grams.is_empty() {
            return;
        }
        // Eight hash functions per pass over the grams: independent chains the CPU can overlap.
        let mut i = 0;
        while i + 8 <= h {
            let a: [u64; 8] = self.a[i..i + 8].try_into().unwrap();
            let b: [u64; 8] = self.b[i..i + 8].try_into().unwrap();
            let mut m = [u64::MAX; 8];
            for &g in &self.grams {
                for j in 0..8 {
                    let v = mix(g.wrapping_mul(a[j]).wrapping_add(b[j]));
                    m[j] = m[j].min(v);
                }
            }
            self.sig[i..i + 8].copy_from_slice(&m);
            i += 8;
        }
        while i < h {
            let (a, b) = (self.a[i], self.b[i]);
            let mut m = u64::MAX;
            for &g in &self.grams {
                m = m.min(mix(g.wrapping_mul(a).wrapping_add(b)));
            }
            self.sig[i] = m;
            i += 1;
        }
    }
}

fn read_u32<R: Read>(r: &mut R) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64s<R: Read>(r: &mut R, n: usize) -> io::Result<Vec<u64>> {
    let mut buf = vec![0u8; 8 * n];
    r.read_exact(&mut buf)?;
    Ok(buf.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect())
}

fn serve() -> io::Result<()> {
    let mut r = BufReader::with_capacity(1 << 20, io::stdin().lock());
    let mut w = BufWriter::with_capacity(1 << 20, io::stdout().lock());
    let mut magic = [0u8; 5];
    r.read_exact(&mut magic)?;
    if &magic != b"SIGK1" {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "not a sigkernel start (SIGK1)"));
    }
    let hashes = read_u32(&mut r)? as usize;
    let k = read_u32(&mut r)? as usize;
    if k == 0 || k > POSITION.len() || hashes == 0 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "k must be 1 to 8 and hashes above 0"));
    }
    let a = read_u64s(&mut r, hashes)?;
    let b = read_u64s(&mut r, hashes)?;
    let mut kern = Kernel { sip: Sip::new(PANDAS_KEY), k, a, b, unit: Vec::new(), grams: Vec::new(), sig: Vec::new() };
    let mut payload: Vec<u8> = Vec::new();
    let mut spans: Vec<(usize, usize)> = Vec::new();
    loop {
        let n = match read_u32(&mut r) {
            Ok(n) => n,
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e),
        };
        if n == u32::MAX {
            break;
        }
        for _ in 0..n {
            let mut kind = [0u8; 1];
            r.read_exact(&mut kind)?;
            let n_words: u32;
            match kind[0] {
                0 => {
                    let len = read_u32(&mut r)? as usize;
                    payload.resize(len, 0);
                    r.read_exact(&mut payload)?;
                    if payload.is_empty() {
                        n_words = 0;
                        kern.grams.clear();
                    } else {
                        let words = payload.split(|&c| c == b' ').count();
                        n_words = words as u32;
                        if words >= kern.k {
                            let k = kern.k;
                            let p = std::mem::take(&mut payload);
                            kern.gram_hashes(p.split(|&c| c == b' '), k);
                            payload = p;
                        } else {
                            let p = std::mem::take(&mut payload);
                            kern.gram_hashes(std::iter::once(&p[..]), 1);
                            payload = p;
                        }
                    }
                }
                1 => {
                    let count = read_u32(&mut r)? as usize;
                    payload.clear();
                    spans.clear();
                    for _ in 0..count {
                        let len = read_u32(&mut r)? as usize;
                        let start = payload.len();
                        payload.resize(start + len, 0);
                        r.read_exact(&mut payload[start..])?;
                        spans.push((start, start + len));
                    }
                    n_words = 0;
                    let k = kern.k;
                    let p = std::mem::take(&mut payload);
                    let sp = std::mem::take(&mut spans);
                    kern.gram_hashes(sp.iter().map(|&(s, e)| &p[s..e]), k);
                    payload = p;
                    spans = sp;
                }
                other => {
                    return Err(io::Error::new(io::ErrorKind::InvalidData, format!("unknown document kind {other}")));
                }
            }
            kern.signature();
            w.write_all(&n_words.to_le_bytes())?;
            w.write_all(&(kern.grams.len() as u32).to_le_bytes())?;
            for g in &kern.grams {
                w.write_all(&g.to_le_bytes())?;
            }
            for s in &kern.sig {
                w.write_all(&s.to_le_bytes())?;
            }
        }
        w.flush()?;
    }
    w.flush()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() == 2 && args[1] == "--version" {
        println!("sigkernel 0.1.0 (SIGK1)");
        return;
    }
    if args.len() != 2 || args[1] != "serve" {
        eprintln!("usage: sigkernel serve   (the protocol is in src/main.rs)");
        std::process::exit(2);
    }
    if let Err(e) = serve() {
        eprintln!("sigkernel: {e}");
        std::process::exit(1);
    }
}
