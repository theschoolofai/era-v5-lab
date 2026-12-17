"""Run DA-C7-005 and DA-C7-004 of two cleaner files (main's pin and this PR's) on every document of the given parts, and count,
per pack, the documents whose result differs. Prints counts and timings only, never text.

  python pack_check.py MAIN_CLEAN PR_CLEAN PART.parquet [PART.parquet ...]

A part's pack is read from its pack_id column. Every document goes to both rules, whatever its pack: each rule checks the pack
itself (SCOPE), so a pack outside SCOPE must give the same result from both files."""
import importlib.util
import json
import sys
import time

import pyarrow.parquet as pq


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


old, new = load(sys.argv[1], "clean_main"), load(sys.argv[2], "clean_pr")
RULES = ("DA-C7-005", "DA-C7-004")
assert all(old.SCOPE[r] == new.SCOPE[r] for r in RULES), "SCOPE differs"
fns = {r: (old._RULE[r](), new._RULE[r]()) for r in RULES}
packs = {}
start = time.perf_counter()
for part in sys.argv[3:]:
    pf = pq.ParquetFile(part)
    for batch in pf.iter_batches(batch_size=2048, columns=["doc_id", "text", "pack_id", "lang_label"]):
        for doc in batch.to_pylist():
            p = packs.setdefault(doc["pack_id"], {"docs": 0, **{r: 0 for r in RULES}})
            p["docs"] += 1
            for r, (f_old, f_new) in fns.items():
                p[r] += f_old(dict(doc)) != f_new(dict(doc))
out = {"scope": {r: sorted(old.SCOPE[r]) for r in RULES}, "seconds": round(time.perf_counter() - start, 1), "packs": dict(sorted(packs.items()))}
print(json.dumps(out, indent=1))
changed = sorted(k for k, v in packs.items() if any(v[r] for r in RULES))
print("packs with a differing result:", ", ".join(changed) or "none")
print("documents read:", sum(v["docs"] for v in packs.values()), "in", len(packs), "packs")
