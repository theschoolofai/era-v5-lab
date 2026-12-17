"""Run DA-D3-003 and DB-A6-019 of two cleaner files (the pin before the fast paths and the one after) on every document of the
given parts, and count the documents whose result differs. Prints counts and timings only, never text.

  python rule_equivalence.py OLD_CLEAN NEW_CLEAN PART.parquet [PART.parquet ...]

A part's pack is read from its pack_id column; DA-D3-003 runs on its English packs, DB-A6-019 on its Hindi packs, others are skipped."""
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


old, new = load(sys.argv[1], "clean_old"), load(sys.argv[2], "clean_new")
RULES = {"DA-D3-003": "_english_d3_003", "DB-A6-019": "_indic_db_a6_019"}
total = {}
for part in sys.argv[3:]:
    pf = pq.ParquetFile(part)
    for batch in pf.iter_batches(batch_size=2048, columns=["doc_id", "text", "pack_id", "lang_label"]):
        for doc in batch.to_pylist():
            for rid, factory in RULES.items():
                if doc["pack_id"] not in old.SCOPE[rid]:
                    continue
                t = total.setdefault(rid, {"docs": 0, "differ": 0, "changed_by_rule": 0, "old_s": 0.0, "new_s": 0.0})
                a = time.perf_counter(); r_old = getattr(old, factory)()(doc)
                b = time.perf_counter(); r_new = getattr(new, factory)()(doc)
                c = time.perf_counter()
                t["docs"] += 1
                t["differ"] += r_old != r_new
                t["changed_by_rule"] += r_old[0] != "keep"
                t["old_s"] += b - a
                t["new_s"] += c - b
for t in total.values():
    t["old_s"], t["new_s"] = round(t["old_s"], 2), round(t["new_s"], 2)
    t["speedup"] = round(t["old_s"] / t["new_s"], 1) if t["new_s"] else None
print(json.dumps(total, indent=1))
sys.exit(1 if any(t["differ"] for t in total.values()) else 0)
