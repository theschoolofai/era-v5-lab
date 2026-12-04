#!/usr/bin/env python3
"""long_docs_v1.py - documents of 8,192 to 32,768 tokens (and over 32,768) per language in the token shards.

Purpose: the long-context row of Team 10's data request (#882): how many long Indic documents exist, native text apart
from the translated sangraha-s packs, and apart from packs that are not staged for corpus v1.
Input: a folder of shard-v1 files (<shard_id>.json and .idx.npy); only the train split is counted. Tokens per document
are the differences of the int64 offsets in .idx.npy (p1536 tokens, EOS included). No text is read.
Output: one line per (language, kind) and the totals; kind = native, translated (pack id ends in -sangraha-s) or
not-staged (packs not in --staged).

  ARROW_DEFAULT_MEMORY_POOL=system python3 -I long_docs_v1.py --shards-dir <shards> \
      --staged ../mix/staged_corpus_v1_indic.txt
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

LO, HI = 8192, 32768


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--shards-dir", required=True)
    ap.add_argument("--staged", required=True, help="one staged pack id per line; # starts a comment")
    a = ap.parse_args()
    staged = {ln.strip() for ln in Path(a.staged).read_text(encoding="utf-8").splitlines()
              if ln.strip() and not ln.startswith("#")}
    rows = defaultdict(lambda: [0, 0, 0])            # (lang, kind) -> docs in band, tokens in band, docs over HI
    for man in sorted(Path(a.shards_dir).rglob("*.json")):
        m = json.loads(man.read_text(encoding="utf-8"))
        if m.get("schema_version") != "shard-v1" or m["split"] != "train" or not m["pack_id"].startswith("ind-"):
            continue
        n = np.diff(np.load(man.with_name(Path(m["index_uri"]).name)))
        kind = ("not-staged" if m["pack_id"] not in staged
                else "translated" if m["pack_id"].endswith("-sangraha-s") else "native")
        band = (n >= LO) & (n <= HI)
        r = rows[(m["language"], kind)]
        r[0] += int(band.sum())
        r[1] += int(n[band].sum())
        r[2] += int((n > HI).sum())
    total = defaultdict(lambda: [0, 0, 0])
    for (lang, kind), r in sorted(rows.items()):
        print(f"{lang} {kind}: {r[0]} docs {LO:,}-{HI:,}, {r[1]:,} tokens, {r[2]} over {HI:,}")
        for i in range(3):
            total[kind][i] += r[i]
    for kind, r in sorted(total.items()):
        print(f"total {kind}: {r[0]} docs, {r[1]:,} tokens, {r[2]} over {HI:,}")


if __name__ == "__main__":
    main()
