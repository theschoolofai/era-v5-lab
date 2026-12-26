#!/usr/bin/env python3
"""Step 0: the trial's ids are the shards' ids. Re-encodes the documents of real p1536 shards from the shard stage's
input (input_part, input_row in <shard>.docs.parquet) and compares them, id for id, with the shard's payload.

    python3 verify_ids.py --tokenizer TOKENIZER_JSON --shards D3/shards --input-root D3/final [--limit N]

Prints, per shard and in total, documents compared, equal and different. Exit 0 only when every document is equal.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tokshingle_common as tc  # noqa: E402

HEADER_BYTES = 1024


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--shards", required=True, help="folder of <id>.json, .bin, .idx.npy, .docs.parquet")
    ap.add_argument("--input-root", required=True, help="the shard stage's input root (input_part is relative to it)")
    ap.add_argument("--limit", type=int, default=0, help="at most this many shards (0: all)")
    a = ap.parse_args()
    import pyarrow.parquet as pq
    tok = tc.load_tokenizer(a.tokenizer)
    manifests = sorted(p for p in Path(a.shards).glob("*.json") if not p.name.endswith(".docs.json"))
    if a.limit:
        manifests = manifests[:a.limit]
    total = {"shards": 0, "docs": 0, "equal": 0, "different": 0}
    for mpath in manifests:
        m = json.loads(mpath.read_text())
        if "doc_count" not in m:
            continue
        stem = mpath.with_suffix("")
        docs = pq.read_table(f"{stem}.docs.parquet", columns=["doc_id", "input_part", "input_row"]).to_pydict()
        tokens = np.fromfile(f"{stem}.bin", dtype="<u4", offset=HEADER_BYTES)
        idx = np.load(f"{stem}.idx.npy")
        if len(idx) != len(docs["doc_id"]) + 1 or idx[-1] != len(tokens):
            sys.exit(f"{stem}: index and payload do not agree")
        by_part = {}
        for i, (part, row) in enumerate(zip(docs["input_part"], docs["input_row"])):
            by_part.setdefault(part, []).append((row, i))
        eq = diff = 0
        for part, items in by_part.items():
            path = Path(a.input_root) / part
            if not path.exists():
                cand = list(Path(a.input_root).rglob(Path(part).name))
                cand = [c for c in cand if c.parent.name == Path(part).parent.name] or cand
                if len(cand) != 1:
                    sys.exit(f"{part}: not found under {a.input_root}")
                path = cand[0]
            rows = [r for r, _ in items]
            order, cols = tc.read_rows(path, rows)
            pos = {r: j for j, r in enumerate(order)}
            ids = tc.encode(tok, [cols["text"][pos[r]] for r, _ in items])
            for (r, i), got in zip(items, ids):
                if cols["doc_id"][pos[r]] != docs["doc_id"][i]:
                    sys.exit(f"{stem}: row {r} of {part} is {cols['doc_id'][pos[r]]}, the shard says {docs['doc_id'][i]}")
                want = tokens[idx[i]:idx[i + 1] - 1]          # without the EOS shard_writer appends
                if len(got) == len(want) and np.array_equal(got, want):
                    eq += 1
                else:
                    diff += 1
        total["shards"] += 1
        total["docs"] += eq + diff
        total["equal"] += eq
        total["different"] += diff
        print(f"{stem.name}: {eq + diff} docs, {eq} equal, {diff} different")
    print(json.dumps(total))
    return 0 if total["different"] == 0 and total["docs"] > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
