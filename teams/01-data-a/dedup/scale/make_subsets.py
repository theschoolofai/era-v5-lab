"""Nested subsets of the cleaned sample: the first ceil(rows * f) rows of every part, for each fraction f.

  python3 -I make_subsets.py <cleaned sample folder> <out root> 0.125 0.5

Writes <out root>/f<f>/{train,heldout}/<same relative path>.parquet. A smaller fraction's rows are a prefix of a larger
one's, so the subsets are nested. Prints the documents per fraction.
"""
import math
import sys
from pathlib import Path

import pyarrow.parquet as pq

src, root, fracs = Path(sys.argv[1]), Path(sys.argv[2]), [float(x) for x in sys.argv[3:]]
parts = [p for split in ("train", "heldout") for p in sorted((src / split).rglob("*.parquet"))]
totals = {f: 0 for f in fracs}
for p in parts:
    t = pq.read_table(p)
    rel = p.relative_to(src)
    for f in fracs:
        n = math.ceil(t.num_rows * f)
        dst = root / f"f{f:g}" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(t.slice(0, n), dst, compression="zstd")
        totals[f] += n
print({f"f{f:g}": n for f, n in totals.items()}, "parts", len(parts))
