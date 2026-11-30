#!/usr/bin/env python3
"""The A2 speed prompt: the first 6 C4 documents of heldout_v1.jsonl joined by a blank line (bench.cpp uses its first
512 tokens). The file holds held-out text: keep it outside the repository.
    python make_a2_prompt.py --out <a2_prompt.txt>        # sha256 7586c92badaa624a96a8d7e05044a3288e53165e1552d6af550b20657806fa19"""
import argparse, hashlib, json
from pathlib import Path
D = Path(__file__).resolve().parents[3] / "heldout_v1" / "data"   # teams/05-architecture/heldout_v1/data
ap = argparse.ArgumentParser(); ap.add_argument("--heldout", default=str(D / "heldout_v1.jsonl")); ap.add_argument("--out", required=True)
a = ap.parse_args()
docs = [json.loads(l) for l in open(a.heldout, encoding="utf8")]
text = "\n\n".join(d["text"] for d in [d for d in docs if d["id"].startswith("c4-val")][:6])
open(a.out, "w", encoding="utf8").write(text)
print(hashlib.sha256(text.encode()).hexdigest())
