"""Golden test of `supertok_enc serve unit TOKENIZER TABLES THREADS EOS text check` (the per-document round-trip flag). KE2, 6 Dec 2026.
Reply of check mode: magic u32 0x53544b32, n_docs u32, then per document n_tokens u32, n_bytes_nfc u64, n_bytes_raw u64, roundtrip u32 (1 = the bytes of the emitted ids equal the normalised text, 0 = not), then all ids as u32.
The test asserts: magic, every flag is 1, the ids are equal to the ids of plain `serve` (the flag never changes the ids), and the sha256 of the ids and the flags equal golden/golden_serve_check.json.
usage: golden_serve_check.py [write]    (environment: SUPERTOK_ENC, TOKENIZER_P1536, TABLES = tables dir with units_bytes.pkl, GOLDEN_DIR = the golden folder of this tree). `write` writes the golden json from the current encoder."""
import hashlib, json, os, struct, subprocess, sys
import numpy as np
R = os.environ["SUPERTOK_ENC"]; TOK = os.environ["TOKENIZER_P1536"]; TAB = os.environ["TABLES"]; GD = os.environ["GOLDEN_DIR"]
docs = [json.loads(l) for l in open(os.path.join(GD, "golden_serve_check_in.jsonl"), encoding="utf8")]
lines = [json.dumps(d, ensure_ascii=False).encode() + b"\n" for d in docs]


def run(extra):
    p = subprocess.run([R, "serve", "unit", TOK, TAB, "2", "-1", "text"] + extra, input=b"".join(lines) + b"\n", capture_output=True)
    assert p.returncode == 0, (p.returncode, p.stderr[-300:])
    return p.stdout


def parse(buf, check):
    magic, n = struct.unpack("<II", buf[:8]); assert magic == (0x53544b32 if check else 0x53544b31) and n == len(docs), (hex(magic), n)
    rec = 24 if check else 20; meta = [struct.unpack("<IQQI" if check else "<IQQ", buf[8 + k * rec:8 + (k + 1) * rec]) for k in range(n)]
    tot = sum(m[0] for m in meta); ids = np.frombuffer(buf[8 + n * rec:8 + n * rec + 4 * tot], dtype="<u4"); assert len(buf) == 8 + n * rec + 4 * tot
    return meta, ids


m1, i1 = parse(run([]), False); m2, i2 = parse(run(["check"]), True)
assert np.array_equal(i1, i2) and [m[:3] for m in m1] == [m[:3] for m in m2], "check mode changed the ids or the counts"
flags = [m[3] for m in m2]; assert all(f == 1 for f in flags), [k for k, f in enumerate(flags) if f != 1]
got = {"documents": len(docs), "ids": int(len(i2)), "ids_sha256": hashlib.sha256(i2.astype("<u4").tobytes()).hexdigest(), "roundtrip_flags_all_one": True, "reply_magic": "0x53544b32"}
gp = os.path.join(GD, "golden_serve_check.json")
if len(sys.argv) > 1 and sys.argv[1] == "write": json.dump(got, open(gp, "w"), indent=1); print("written", got)
else:
    want = json.load(open(gp)); assert got == want, (got, want); print("SERVE_CHECK_GOLDEN_PASS", got)
