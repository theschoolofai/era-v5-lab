"""Check Team 1's B4 validation-shard test pack (shard-v1 format) before scoring it.

Usage (Git Bash, from the folder that holds the extracted pack):
    python check_test_pack.py b4-validation-test-pack
    python check_test_pack.py b4-validation-test-pack --tokenizer <path>/tokenizer.json   # also decode the tokens

Reads only; changes nothing. Prints PASS/FAIL per check and the numbers to quote.
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

HEADER_BYTES = 1024
MAGIC, VERSION = 20261025, 2
COLUMNS = ["doc_id", "input_part", "input_row", "n_tokens", "n_chars", "n_bytes", "n_raw_bytes", "lang_label"]

fails = 0


def check(name, ok, detail=""):
    global fails
    fails += 0 if ok else 1
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--tokenizer", help="p1536 tokenizer.json; if given, decode each doc and compare with n_bytes")
    args = ap.parse_args()
    root = Path(args.folder)

    readme = root / "README.txt"
    readme_sha = {}
    if readme.exists():
        for m in re.finditer(r"^([0-9a-f]{64})\s+(\S+\.json)\s*$", readme.read_text(encoding="utf-8"), re.M):
            readme_sha[m.group(2)] = m.group(1)

    tok = None
    if args.tokenizer:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(args.tokenizer)
        tok_sha = sha(args.tokenizer)

    manifests = sorted(p for p in root.glob("*.json") if re.fullmatch(r".+-validation-\d{6}\.json", p.name))
    if not manifests:
        sys.exit(f"no *-validation-*.json manifests in {root}")

    for mpath in manifests:
        j = json.loads(mpath.read_text(encoding="utf-8"))
        sid = j["shard_id"]
        print(f"\n== {sid}  (pack {j['pack_id']}, lane {j['capability_lane']}, split {j['split']})")

        msha = sha(mpath)
        if mpath.name in readme_sha:
            check("manifest sha256 matches README", msha == readme_sha[mpath.name], msha[:12] + "...")
        else:
            print(f"  [INFO] manifest sha256 {msha} (not listed in README)")

        for key in ["payload", "index", "sample_metadata", "quality_report"]:
            f = root / j[f"{key}_uri"]
            check(f"{key} file sha256 matches manifest", f.exists() and sha(f) == j[f"{key}_sha256"], f.name)
        cp = root / "cleaning_pipeline.json"
        if cp.exists():
            check("cleaning_pipeline.json sha256 matches manifest", sha(cp) == j["cleaning_pipeline_sha256"])

        raw = (root / j["payload_uri"]).read_bytes()
        hdr = np.frombuffer(raw[:HEADER_BYTES], dtype="<i4")
        toks = np.frombuffer(raw[HEADER_BYTES:], dtype="<u4")
        check(".bin header magic, version, token count", hdr[0] == MAGIC and hdr[1] == VERSION and hdr[2] == j["token_count"],
              f"{int(hdr[0])}, {int(hdr[1])}, {int(hdr[2])}")
        check(".bin size = 1024 + 4 x token_count", len(raw) == HEADER_BYTES + 4 * j["token_count"], f"{len(raw)} bytes")

        idx = np.load(root / j["index_uri"])
        check(".idx.npy has doc_count + 1 entries, from 0 to token_count",
              len(idx) == j["doc_count"] + 1 and idx[0] == 0 and idx[-1] == j["token_count"] and bool((np.diff(idx) > 0).all()),
              f"{len(idx)} entries")

        t = pq.read_table(root / j["sample_metadata_uri"]).to_pandas()
        check("docs.parquet has all columns", all(c in t.columns for c in COLUMNS), ", ".join(t.columns))
        check("docs.parquet rows = doc_count", len(t) == j["doc_count"], f"{len(t)} rows")
        check("n_tokens per doc = index lengths", bool((np.diff(idx) == t["n_tokens"].to_numpy()).all()),
              f"sum {int(t['n_tokens'].sum())}")

        eos = j["eos_token_id"]
        ends = toks[idx[1:] - 1]
        inside = int((toks == eos).sum()) - len(t)
        check(f"every doc ends with EOS {eos}, none inside", bool((ends == eos).all()) and inside == 0, f"{inside} inside")

        diff = int((t["n_bytes"] != t["n_raw_bytes"]).sum())
        scored = int((t["n_tokens"] - 1).sum())
        print(f"  [INFO] scored tokens (n_tokens - 1): {scored:,}")
        print(f"  [INFO] n_raw_bytes (original, used for bits per byte): {int(t['n_raw_bytes'].sum()):,}")
        print(f"  [INFO] n_bytes (normalized): {int(t['n_bytes'].sum()):,}; docs where the two differ: {diff} of {len(t)}")

        if tok is not None:
            check("tokenizer sha256 matches manifest", tok_sha == j["tokenizer_sha256"], tok_sha[:12] + "...")
            same = 0
            for i in range(len(t)):
                ids = toks[idx[i]:idx[i + 1] - 1].tolist()  # this doc's tokens, without its EOS
                text = tok.decode(ids, skip_special_tokens=False)
                same += len(text.encode("utf-8")) == int(t["n_bytes"].iloc[i])
            check("decoded tokens give n_bytes for every doc", same == len(t), f"{same} of {len(t)} docs")

    print(f"\n{'ALL CHECKS PASSED' if fails == 0 else f'{fails} CHECK(S) FAILED'}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
