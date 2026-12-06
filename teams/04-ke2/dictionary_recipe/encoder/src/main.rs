mod p1536;
mod rows;
mod unit;
use rayon::prelude::*;
use std::io::Write;

fn chunks(buf: &[u8], target: usize) -> Vec<(usize, usize)> {
    let mut v = vec![]; let mut pos = 0; let n = buf.len();
    while pos < n {
        let mut end = (pos + target).min(n);
        if end < n { end = match buf[end..].iter().position(|&b| b == b' ') { Some(j) => end + j, None => n }; }
        v.push((pos, end)); pos = end;
    }
    v
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    // usage: supertok_enc p1536 TOKENIZER.json INPUT.txt OUT.bin threads chunk (raw | INV.u32)
    let mode = &a[1];
    let threads: usize = if mode == "docs" { a[6].parse().unwrap() } else if mode == "serve" { a[5].parse().unwrap() } else { a.get(5).map(|s| s.parse().unwrap()).unwrap_or(1) };
    let chunk: usize = a.get(6).and_then(|s| s.parse().ok()).unwrap_or(2_000_000);
    rayon::ThreadPoolBuilder::new().num_threads(threads).build_global().unwrap();
    let buf = if mode == "docs" || mode == "serve" { Vec::new() } else { std::fs::read(&a[3]).unwrap() };
    let t0 = std::time::Instant::now();
    match mode.as_str() {
        "p1536" => {
            let tk = p1536::P1536::load(&a[2]);
            let load = t0.elapsed().as_secs_f64();
            let t1 = std::time::Instant::now();
            let cs = chunks(&buf, chunk);
            let parts: Vec<Vec<u32>> = cs.par_iter().map(|&(s, e)| tk.encode(&String::from_utf8_lossy(&buf[s..e]))).collect();
            let secs = t1.elapsed().as_secs_f64();
            let mut f = std::io::BufWriter::new(std::fs::File::create(&a[4]).unwrap());
            let mut cnt = std::io::BufWriter::new(std::fs::File::create(format!("{}.cnt", a[4])).unwrap());
            let mut total = 0usize;
            // LAYOUT (7th argument, required): `raw` = tokenizer ids as they are; or the path of an inv.u32 (from tests/dump_p_layout.py): id -> row of the
            // length-sorted layout that units_bytes.pkl and every E2 data file use. A p1536 file written raw next to a sorted units_bytes.pkl gives wrong bytes per position.
            let layout = a.get(7).expect("p1536 mode needs a 7th argument: `raw` or the path of inv.u32 (the length-sorted layout of units_bytes.pkl)");
            let inv: Option<Vec<u32>> = if layout == "raw" { None } else { let b = std::fs::read(layout).unwrap(); Some(b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()) };
            for p in &parts { for x in p { let y = match &inv { Some(v) => v[*x as usize], None => *x }; f.write_all(&y.to_le_bytes()).unwrap(); } cnt.write_all(&(p.len() as u64).to_le_bytes()).unwrap(); total += p.len(); }
            eprintln!("p1536 load {:.1}s encode {:.2}s threads {} bytes {} tokens {} => {:.2} MB/s total, {:.2} MB/s per thread, {:.2}M tok/s per thread", load, secs, threads, buf.len(), total, buf.len() as f64 / 1e6 / secs, buf.len() as f64 / 1e6 / secs / threads as f64, total as f64 / 1e6 / secs / threads as f64);
        }
        "unit" => {
            // usage: supertok_enc unit TOKENIZER.json INPUT OUT.bin threads chunk TABLES_DIR
            let tk = unit::Unit::load(&a[2], &a[7]);
            let load = t0.elapsed().as_secs_f64();
            let t1 = std::time::Instant::now();
            let cs = chunks(&buf, chunk);
            let parts: Vec<Vec<u32>> = cs.par_iter().map(|&(s, e)| { let mut o = Vec::new(); tk.encode_chunk(&String::from_utf8_lossy(&buf[s..e]), &mut o, std::env::var("SLOW").is_ok()); o }).collect();
            let secs = t1.elapsed().as_secs_f64();
            let mut f = std::io::BufWriter::new(std::fs::File::create(&a[4]).unwrap());
            let mut cnt = std::io::BufWriter::new(std::fs::File::create(format!("{}.cnt", a[4])).unwrap());
            let mut total = 0usize;
            for p in &parts { for x in p { f.write_all(&x.to_le_bytes()).unwrap(); } cnt.write_all(&(p.len() as u64).to_le_bytes()).unwrap(); total += p.len(); }
            { use std::sync::atomic::Ordering::Relaxed; let mb = buf.len() as f64 / 1e6; let f = |x: &std::sync::atomic::AtomicU64| x.load(Relaxed) as f64 / 1e9; eprintln!("stages (summed over threads, seconds / MB/s per thread): normalize {:.2}s ({:.1}) | atom split+pieces {:.2}s ({:.1}) | merge {:.2}s ({:.1}) | expand+fallback {:.2}s ({:.1})", f(&unit::T_NORM), mb / f(&unit::T_NORM).max(1e-9), f(&unit::T_SPLIT), mb / f(&unit::T_SPLIT).max(1e-9), f(&unit::T_MERGE), mb / f(&unit::T_MERGE).max(1e-9), f(&unit::T_OUT), mb / f(&unit::T_OUT).max(1e-9)); }
            eprintln!("unit load {:.1}s encode {:.2}s threads {} bytes {} positions {} => {:.2} MB/s total, {:.3} MB/s per thread", load, secs, threads, buf.len(), total, buf.len() as f64 / 1e6 / secs, buf.len() as f64 / 1e6 / secs / threads as f64);
        }
        "docs" => {
            // usage: supertok_enc docs p1536|unit TOKENIZER.json IN.jsonl OUT.bin THREADS LAYOUT_OR_TABLES [TEXT_FIELD=text] [ID_FIELD=id]
            // Per-document mode for the pipeline: one JSON object per line, each document encoded on its own (no context across documents).
            // OUT.bin = uint32 ids, documents back to back in input order; OUT.bin.idx = one JSON line per document:
            // {"id", "n_tokens", "n_bytes_nfc" (UTF-8 bytes of the normalised text the ids stand for), "n_bytes_raw" (UTF-8 bytes of the input text)}.
            // a[2] is the dictionary mode and a[1]=="docs" selects this branch, so the arguments here are shifted by one against the other modes.
            let kind = a[2].as_str();
            let (tokp, inp, outp) = (&a[3], &a[4], &a[5]);
            let th: usize = a[6].parse().unwrap();
            let lay = &a[7];
            let tf = a.get(8).map(|x| x.as_str()).unwrap_or("text"); let idf = a.get(9).map(|x| x.as_str()).unwrap_or("id");
            let _ = &buf;
            let raw = std::fs::read(inp).unwrap();
            let lines: Vec<&[u8]> = raw.split(|&c| c == b'\n').filter(|l| !l.iter().all(|c| c.is_ascii_whitespace())).collect();
            let t1 = std::time::Instant::now();
            enum Enc { P(p1536::P1536, Option<Vec<u32>>), U(unit::Unit) }
            let enc = if kind == "p1536" {
                let inv: Option<Vec<u32>> = if lay == "raw" { None } else { let b = std::fs::read(lay).unwrap(); Some(b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()) };
                Enc::P(p1536::P1536::load(tokp), inv)
            } else if kind == "unit" { Enc::U(unit::Unit::load(tokp, lay)) } else { panic!("docs mode needs p1536 or unit") };
            let load = t1.elapsed().as_secs_f64(); let t2 = std::time::Instant::now();
            let res: Vec<(String, Vec<u32>, usize, usize)> = lines.par_iter().map(|l| {
                let v: serde_json::Value = serde_json::from_slice(l).expect("a line is not JSON");
                let text = v.get(tf).and_then(|x| x.as_str()).expect("a line has no text field");
                let id = match v.get(idf) { Some(serde_json::Value::String(x)) => format!("{:?}", x), Some(x) => x.to_string(), None => "null".to_string() };
                match &enc {
                    Enc::P(tk, inv) => {
                        let nfc = tk.normalize_pub(text).len();
                        let mut ids = tk.encode(text);
                        if let Some(iv) = inv { for x in ids.iter_mut() { *x = iv[*x as usize]; } }
                        (id, ids, nfc, text.len())
                    }
                    Enc::U(tk) => {
                        let nfc = tk.p.normalize_pub(text).len();
                        let mut o = Vec::new(); tk.encode_chunk(text, &mut o, false);
                        (id, o, nfc, text.len())
                    }
                }
            }).collect();
            let secs = t2.elapsed().as_secs_f64();
            let mut f = std::io::BufWriter::new(std::fs::File::create(outp).unwrap());
            let mut ix = std::io::BufWriter::new(std::fs::File::create(format!("{}.idx", outp)).unwrap());
            let (mut tot, mut tb) = (0usize, 0usize);
            for (id, ids, nfc, rawb) in &res {
                for x in ids { f.write_all(&x.to_le_bytes()).unwrap(); }
                writeln!(ix, "{{\"id\":{},\"n_tokens\":{},\"n_bytes_nfc\":{},\"n_bytes_raw\":{}}}", id, ids.len(), nfc, rawb).unwrap();
                tot += ids.len(); tb += rawb;
            }
            eprintln!("docs {} load {:.1}s encode {:.2}s threads {} documents {} bytes {} tokens {} => {:.2} MB/s total", kind, load, secs, th, res.len(), tb, tot, tb as f64 / 1e6 / secs);
        }
        "serve" => {
            // usage: supertok_enc serve unit TOKENIZER.json TABLES_DIR THREADS [EOS_ID|-1] [TEXT_FIELD=text] [check]
            // v2: with the last argument `check` the process loads the row bytes (TABLES_DIR/units_bytes.pkl) and checks, per document, that the bytes of the ids it emits equal the normalised text
            // (the decode round trip); the reply then uses magic 0x53544b32 and each document record gains a trailing u32 (1 = round trip holds, 0 = it does not). Without `check` the reply is exactly v1.
            // Long-lived worker for the stream pipeline: tables loaded ONCE, then batches over stdin/stdout until EOF on stdin.
            // Input batch: JSON lines (one document each, UTF-8), ended by one EMPTY line. EOF ends the process (exit 0).
            // Output per batch (all little endian): magic u32 0x53544b31, n_docs u32, then n_docs x { n_tokens u32 (EOS counted when EOS_ID >= 0), n_bytes_nfc u64, n_bytes_raw u64 },
            // then the token ids of all documents back to back as u32 (document i occupies n_tokens[i] entries; with EOS_ID >= 0 the last entry of each document is EOS_ID). stderr: one status line per batch.
            // A malformed line (not JSON, no text field) exits with status 2 and an id outside the table with status 3, in both cases BEFORE any output for that batch.
            use std::io::BufRead;
            let tokp = &a[3]; let dir = &a[4];
            let eos: i64 = a.get(6).map(|x| x.parse().unwrap()).unwrap_or(-1);
            let tf = a.get(7).map(|x| x.as_str()).unwrap_or("text");
            let tk = unit::Unit::load(tokp, dir);
            let check = a.get(8).map(|x| x == "check").unwrap_or(false);
            let rws = if check { Some(rows::Rows::load(&format!("{}/units_bytes.pkl", dir))) } else { None };
            let meta: serde_json::Value = serde_json::from_slice(&std::fs::read(format!("{}/meta.json", dir)).unwrap()).unwrap();
            let vmax = meta["V"].as_u64().unwrap() as u32;
            if let Some(r) = &rws { if r.n() != vmax as usize { eprintln!("serve: units_bytes.pkl has {} rows, the dictionary has V {}", r.n(), vmax); std::process::exit(4) } }
            eprintln!("serve ready: load {:.1}s threads {} V {} eos {} check {}", t0.elapsed().as_secs_f64(), threads, vmax, eos, check);
            let stdin = std::io::stdin(); let mut inp = stdin.lock(); let stdout = std::io::stdout(); let mut out = std::io::BufWriter::new(stdout.lock());
            let mut batch: Vec<Vec<u8>> = Vec::new(); let mut nb = 0u64;
            loop {
                let mut line = Vec::new();
                let n = inp.read_until(b'\n', &mut line).unwrap();
                let blank = line.iter().all(|c| c.is_ascii_whitespace());
                if n == 0 || blank {
                    if !batch.is_empty() {
                        let t2 = std::time::Instant::now();
                        let res: Vec<(Vec<u32>, usize, usize, u32)> = batch.par_iter().map(|l| {
                            let v: serde_json::Value = match serde_json::from_slice(l) { Ok(v) => v, Err(_) => { eprintln!("serve: a line is not JSON"); std::process::exit(2) } };
                            let text = match v.get(tf).and_then(|x| x.as_str()) { Some(t) => t, None => { eprintln!("serve: a line has no text field"); std::process::exit(2) } };
                            let normed = tk.p.normalize_pub(text); let nfc = normed.len();
                            let mut o = Vec::new(); tk.encode_chunk(text, &mut o, false);
                            if let Some(bad) = o.iter().find(|&&x| x >= vmax) { eprintln!("serve: id {} outside the table (V {})", bad, vmax); std::process::exit(3) }
                            let rt = match &rws { Some(r) => r.matches(&o, normed.as_bytes()) as u32, None => 1 };
                            if eos >= 0 { o.push(eos as u32); }
                            (o, nfc, text.len(), rt)
                        }).collect();
                        out.write_all(&(if check { 0x53544b32u32 } else { 0x53544b31u32 }).to_le_bytes()).unwrap(); out.write_all(&(res.len() as u32).to_le_bytes()).unwrap();
                        let (mut tot, mut tb) = (0usize, 0usize);
                        for (o, nfc, rb, rt) in &res { out.write_all(&(o.len() as u32).to_le_bytes()).unwrap(); out.write_all(&(*nfc as u64).to_le_bytes()).unwrap(); out.write_all(&(*rb as u64).to_le_bytes()).unwrap(); if check { out.write_all(&rt.to_le_bytes()).unwrap(); } tot += o.len(); tb += *rb; }
                        for (o, _, _, _) in &res { for x in o { out.write_all(&x.to_le_bytes()).unwrap(); } }
                        out.flush().unwrap(); nb += 1;
                        let secs = t2.elapsed().as_secs_f64();
                        eprintln!("serve batch {} docs {} tokens {} bytes {} {:.2} MB/s roundtrip_fail {}", nb, res.len(), tot, tb, tb as f64 / 1e6 / secs.max(1e-9), res.iter().filter(|r| r.3 == 0).count());
                        batch.clear();
                    }
                    if n == 0 { break; }
                } else { batch.push(line); }
            }
        }
        _ => panic!("unknown mode"),
    }
}
