"""Golden test of `supertok_enc serve`: for every document the ids equal those of `docs unit` (+ EOS when asked), counts and byte counts equal the .idx of docs mode,
batches of different sizes give the same bytes, malformed input exits non-zero before output. usage: golden_serve.py (run on the build host; tables_v5pf)"""
import os, sys, json, glob, struct, subprocess
import numpy as np
R = os.environ["SUPERTOK_ENC"]; TOK = os.environ["TOKENIZER_P1536"]
TAB = os.environ["TABLES"]; W = "/tmp/serve_golden"; os.makedirs(W, exist_ok=True)
EOS = 130822
texts = [open(f, encoding="utf8", newline="").read() for f in sorted(glob.glob(os.path.join(os.environ["ENC_DIR"], "tests/forced/*.txt")))]
texts += ["", "a", "Hello, world!\n\n  indented\tline", "é café किताब है മലയാളം 中文 \U0001f600", "x" * 5000, "word " * 3000,
          "Hello <|endoftext|> world <|im_end|> done", "mail <EMAIL> or <EMAIL>x and call <PHONE>."]
RESERVED = (130725, 131071)          # the p1536 special and reserved ids: unit mode never emits one (EOS 130822 is added only by the EOS argument, as the last entry of a document)
specials = [a["content"] for a in json.load(open(TOK, encoding="utf8"))["added_tokens"] if RESERVED[0] <= a["id"] <= RESERVED[1]]
assert len(specials) > 100, len(specials)
texts += [" ".join(specials), "x".join(specials[:40])] + [f"before {s} after" for s in specials[:60]]
docs = [{"id": f"doc{i}", "text": t} for i, t in enumerate(texts)]
with open(f"{W}/in.jsonl", "w", encoding="utf8") as f:
    for d in docs: f.write(json.dumps(d, ensure_ascii=False) + "\n")
subprocess.check_call([R, "docs", "unit", TOK, f"{W}/in.jsonl", f"{W}/ref.bin", "4", TAB], stderr=subprocess.DEVNULL)
ref_ids = np.fromfile(f"{W}/ref.bin", dtype="<u4"); ref_idx = [json.loads(l) for l in open(f"{W}/ref.bin.idx")]
assert len(ref_idx) == len(docs)
assert not ((ref_ids >= RESERVED[0]) & (ref_ids <= RESERVED[1])).any(), "the encoder wrote a reserved id (130725 to 131071) for plain text such as <|endoftext|>"
print("ok: no reserved id", RESERVED, "in", len(ref_ids), "ids of", len(docs), "documents, including the text of", len(specials), "special tokens")


def serve(eos, sizes):
    p = subprocess.Popen([R, "serve", "unit", TOK, TAB, "4", str(eos)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    lines = [json.dumps(d, ensure_ascii=False).encode() + b"\n" for d in docs]; k = 0; got = []; i = 0
    for sz in sizes:
        chunk = lines[k:k + sz]; k += sz
        if not chunk: continue
        p.stdin.write(b"".join(chunk) + b"\n"); p.stdin.flush()
        hdr = p.stdout.read(8); magic, n = struct.unpack("<II", hdr); assert magic == 0x53544b31 and n == len(chunk), (magic, n)
        meta = [struct.unpack("<IQQ", p.stdout.read(20)) for _ in range(n)]
        tot = sum(m[0] for m in meta); ids = np.frombuffer(p.stdout.read(4 * tot), dtype="<u4"); a = 0
        for m in meta: got.append((ids[a:a + m[0]], m[1], m[2])); a += m[0]
    p.stdin.close(); assert p.wait() == 0
    return got


for eos in (-1, EOS):
    for sizes in ([len(docs)], [1] * len(docs), [3, 5, 2, 100]):
        got = serve(eos, sizes); a = 0; bad = 0
        assert len(got) == len(docs)
        for i, (ids, nfc, rawb) in enumerate(got):
            n = ref_idx[i]["n_tokens"]; want = ref_ids[a:a + n]; a += n
            body = ids[:-1] if eos >= 0 else ids
            assert not ((body >= RESERVED[0]) & (body <= RESERVED[1])).any(), ("reserved id in serve output", i)
            if eos >= 0: want = np.concatenate([want, [EOS]]).astype("<u4")
            ok = np.array_equal(ids, want) and nfc == ref_idx[i]["n_bytes_nfc"] and rawb == ref_idx[i]["n_bytes_raw"]
            if not ok: bad += 1; print("MISMATCH doc", i, len(ids), len(want))
        assert bad == 0, (eos, sizes, bad)
        print("ok eos", eos, "batches", sizes[:4], "docs", len(got))
# malformed: not JSON -> exit 2, nothing on stdout
p = subprocess.run([R, "serve", "unit", TOK, TAB, "2", "-1"], input=b'{"id":1,"text":"ok"}\nnot json\n\n', capture_output=True)
assert p.returncode == 2 and p.stdout == b"", (p.returncode, len(p.stdout))
p = subprocess.run([R, "serve", "unit", TOK, TAB, "2", "-1"], input=b'{"id":1,"nope":"ok"}\n\n', capture_output=True)
assert p.returncode == 2 and p.stdout == b"", (p.returncode, len(p.stdout))
print("SERVE_GOLDEN_PASS", len(docs), "documents")
