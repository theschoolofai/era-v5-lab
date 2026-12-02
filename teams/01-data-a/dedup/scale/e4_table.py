"""E4: what each column of minhash_overlap.py's document table costs per document, from a finished run's work/ folder.

  python3 -I e4_table.py <tree> <config json, relative to tree> <out json>

Builds the table as main() does (the same .docs.npz loads and concatenations) and measures each column's memory:
numpy nbytes, plus the Python objects an object column points to (sys.getsizeof per element, shared objects once).
Also the two Python containers main builds from the table: ids (f"{pack}-{doc_id}") and code_pos (dict).
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

tree, cfg_rel, out = Path(sys.argv[1]).resolve(), sys.argv[2], Path(sys.argv[3])
sys.path.insert(0, str(tree / "teams/01-data-a/dedup"))
import minhash_overlap as mo  # main's module, unchanged; main() is not run

cfg = mo.load_config(str(tree / cfg_rel))
inputs, work = tree / cfg["inputs"], tree / cfg["work"]
parts = mo.find_parts(inputs, cfg["splits"])
stems = [mo.part_stem(work, sp, pt) for sp, pt, _ in parts]
cols, code_global, offset = defaultdict(list), [], 0
for (split, part, _), stem in zip(parts, stems):
    z = np.load(stem.with_suffix(".docs.npz"), allow_pickle=True)
    n = len(z["row"])
    for name in ("row", "doc_id", "pack", "words", "shingles", "sha"):
        cols[name].append(z[name])
    cols["split"].append(np.full(n, split, dtype=object)); cols["part"].append(np.full(n, part, dtype=object))
    code_global.append(z["code_row"] + offset)
    offset += n
D = {k: np.concatenate(v) for k, v in cols.items()}
N = offset


def deep(arr):
    if arr.dtype != object:
        return int(arr.nbytes)
    seen, total = set(), int(arr.nbytes)
    for x in arr.tolist():
        if id(x) not in seen:
            seen.add(id(x))
            total += sys.getsizeof(x)
    return total


res = {"documents": N, "bytes_per_document": {}}
for k, v in D.items():
    res["bytes_per_document"][f"D[{k}] ({v.dtype})"] = round(deep(v) / N, 1)
ids = [f"{p}-{d}" for p, d in zip(D["pack"].tolist(), D["doc_id"].tolist())]
res["bytes_per_document"]["ids list"] = round((sys.getsizeof(ids) + sum(sys.getsizeof(s) for s in ids)) / N, 1)
cg = np.concatenate(code_global)
code_pos = {int(r): i for i, r in enumerate(cg.tolist())}
res["bytes_per_document"]["code_pos dict (per document of all)"] = round(
    (sys.getsizeof(code_pos) + sum(sys.getsizeof(k) + sys.getsizeof(v) for k, v in code_pos.items())) / N, 1)
res["total_bytes_per_document"] = round(sum(res["bytes_per_document"].values()), 1)
res["sha_example_type"] = type(D["sha"][0]).__name__
out.write_text(json.dumps(res, indent=1) + "\n")
print(json.dumps(res, indent=1))
