"""Golden test of the per-document mode: every document's ids from `supertok_enc docs` must equal the ids the flat mode gives for that document alone, the per-document
counts must add up, and n_bytes_raw must be the UTF-8 length of the text. usage: golden_docs.py (run from rust_enc_f, tables in tables_v5pf, layout in /tmp/p_layout)"""
import os, sys, json, glob, subprocess
import numpy as np
R = os.environ["SUPERTOK_ENC"]; TOK = os.environ["TOKENIZER_P1536"]
TAB = os.path.join(os.environ["ENC_DIR"], "tables_v5pf"); INV = "/tmp/p_layout/inv.u32"; W = "/tmp/docs_golden"; os.makedirs(W, exist_ok=True)
if not os.path.exists(INV):
    subprocess.check_call([sys.executable, os.path.join(os.environ["ENC_DIR"], "tests/dump_p_layout.py"), "/tmp/p_layout"])
texts = [open(f, encoding="utf8", newline="").read() for f in sorted(glob.glob(os.path.join(os.environ["ENC_DIR"], "tests/forced/*.txt")))]
texts += ["", "a", "Hello, world!\n\n  indented\tline", "é café किताब है മലയാളം 中文 \U0001f600", "x" * 5000, "word " * 3000]
with open(f"{W}/in.jsonl", "w", encoding="utf8") as f:
    for i, t in enumerate(texts): f.write(json.dumps({"id": f"doc{i}", "text": t}, ensure_ascii=False) + "\n")
bad = 0
for kind, lay in (("p1536", INV), ("unit", TAB)):
    subprocess.check_call([R, "docs", kind, TOK, f"{W}/in.jsonl", f"{W}/{kind}.bin", "4", lay], stderr=subprocess.DEVNULL)
    ids = np.fromfile(f"{W}/{kind}.bin", dtype=np.uint32); idx = [json.loads(l) for l in open(f"{W}/{kind}.bin.idx")]
    assert len(idx) == len(texts), (len(idx), len(texts))
    pos = 0
    for i, (t, r) in enumerate(zip(texts, idx)):
        one = f"{W}/one.txt"; open(one, "w", encoding="utf8", newline="").write(t)
        if kind == "p1536": subprocess.check_call([R, "p1536", TOK, one, f"{W}/one.bin", "1", "2000000", lay], stderr=subprocess.DEVNULL)
        else: subprocess.check_call([R, "unit", TOK, one, f"{W}/one.bin", "1", "2000000", lay], stderr=subprocess.DEVNULL)
        ref = np.fromfile(f"{W}/one.bin", dtype=np.uint32)
        got = ids[pos:pos + r["n_tokens"]]; pos += r["n_tokens"]
        ok = np.array_equal(ref, got) and r["n_bytes_raw"] == len(t.encode()) and r["id"] == f"doc{i}"
        if not ok: bad += 1; print("DIFF", kind, i, len(ref), r)
    assert pos == len(ids)
    print(kind, "documents", len(texts), "tokens", len(ids), "mismatches so far", bad)
print("DOCS_GOLDEN", "PASS" if not bad else f"FAIL {bad}"); sys.exit(1 if bad else 0)
