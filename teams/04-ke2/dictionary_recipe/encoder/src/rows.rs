//! Row bytes of the dictionary (units_bytes.pkl, a pickled list of bytes objects) for the decode round-trip check of `serve ... check`.
//! A minimal reader for exactly the pickle opcodes the file uses (protocol 4: PROTO, FRAME, EMPTY_LIST, MARK, SHORT_BINBYTES, BINBYTES, MEMOIZE, BINGET, LONG_BINGET, APPENDS, STOP);
//! any other opcode stops the process with a message (the file is part of the frozen dictionary, so this never happens with a good package).

pub struct Rows { arena: Vec<u8>, start: Vec<u32>, len: Vec<u32> }

impl Rows {
    pub fn load(path: &str) -> Rows {
        let b = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {}", path, e));
        let (mut arena, mut start, mut len): (Vec<u8>, Vec<u32>, Vec<u32>) = (Vec::with_capacity(b.len()), Vec::new(), Vec::new());
        let mut memo: Vec<(u32, u32)> = Vec::new();      // memo index -> (start, len) of the bytes object
        let mut marks: Vec<usize> = Vec::new(); let mut stack: Vec<(u32, u32)> = Vec::new(); let mut last: Option<(u32, u32)> = None;
        let mut p = 0usize;
        let put = |x: &[u8], arena: &mut Vec<u8>| -> (u32, u32) { let s = arena.len() as u32; arena.extend_from_slice(x); (s, x.len() as u32) };
        loop {
            let op = b[p]; p += 1;
            match op {
                0x80 => { p += 1; }                                   // PROTO
                0x95 => { p += 8; }                                   // FRAME
                b']' => { last = Some((0, 0)); }                      // EMPTY_LIST (the list itself is memoized, memo index 0)
                b'(' => { marks.push(stack.len()); }                  // MARK
                b'C' => { let n = b[p] as usize; p += 1; let t = put(&b[p..p + n], &mut arena); p += n; stack.push(t); last = Some(t); }
                b'B' => { let n = u32::from_le_bytes(b[p..p + 4].try_into().unwrap()) as usize; p += 4; let t = put(&b[p..p + n], &mut arena); p += n; stack.push(t); last = Some(t); }
                0x94 => { memo.push(last.expect("MEMOIZE without an object")); }
                b'h' => { let i = b[p] as usize; p += 1; let t = memo[i]; stack.push(t); last = Some(t); }
                b'j' => { let i = u32::from_le_bytes(b[p..p + 4].try_into().unwrap()) as usize; p += 4; let t = memo[i]; stack.push(t); last = Some(t); }
                b'e' => { let m = marks.pop().expect("APPENDS without MARK"); for t in stack.drain(m..) { start.push(t.0); len.push(t.1); } }
                b'.' => break,
                x => panic!("units_bytes.pkl: pickle opcode 0x{:02x} at {} is not supported by the round-trip check", x, p - 1),
            }
        }
        Rows { arena, start, len }
    }
    pub fn n(&self) -> usize { self.start.len() }
    pub fn row(&self, id: u32) -> &[u8] { let s = self.start[id as usize] as usize; &self.arena[s..s + self.len[id as usize] as usize] }
    /// true when the bytes of the rows `ids` are exactly `text`
    pub fn matches(&self, ids: &[u32], text: &[u8]) -> bool {
        let mut pos = 0usize;
        for &i in ids { let r = self.row(i); let e = pos + r.len(); if e > text.len() || &text[pos..e] != r { return false; } pos = e; }
        pos == text.len()
    }
}
