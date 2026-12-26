"""Read-only scan: every sci-finepdfs document that DA-C7-005 (cleaner v1.5 on main) drops, with the text the rule saw.

usage: python3 -I scan_c7e.py CLEAN_PY OUT_CSV PARQUET [PARQUET ...]
Runs the sci pipeline of clean.py in order, as _run does, and stops at the first drop. Writes one row per DA-C7-005 drop,
plus a count of drops per rule and the number of documents read per file. Changes no file but OUT_CSV.
"""
import collections
import csv
import importlib.util
import sys
import time

import pyarrow.parquet as pq

clean_py, out_csv, paths = sys.argv[1], sys.argv[2], sys.argv[3:]
spec = importlib.util.spec_from_file_location("clean15", clean_py)
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)

PACK = "sci-finepdfs"
pipeline = [m for m in (*c._PIPELINES["sci"], c._shared_f1_rule, *c._SHARED)
            if c._ID[m] not in c.DISABLED_RULES and PACK in c.SCOPE[c._ID[m]]]
rules = [(c._ID[m], m()) for m in pipeline]

drops_by_rule = collections.Counter()
rows, read = [], {}
t0 = time.perf_counter()
for path in paths:
    table = pq.read_table(path)
    cols = table.column_names
    tcol = "text" if "text" in cols else cols[0]
    icol = "doc_id" if "doc_id" in cols else ("id" if "id" in cols else None)
    texts = table.column(tcol).to_pylist()
    ids = table.column(icol).to_pylist() if icol else [f"row{i}" for i in range(len(texts))]
    read[path] = len(texts)
    for doc_id, raw in zip(ids, texts):
        d = {"doc_id": doc_id, "pack_id": PACK, "lang_label": "en", "text": raw}
        for rid, med in rules:
            action, text = med(d)
            if action == "drop":
                drops_by_rule[rid] += 1
                if rid == "DA-C7-005":
                    seen = d["text"]
                    rows.append({"source": path.rsplit("/", 3)[-3] + "/" + path.rsplit("/", 1)[-1] if "Cap1-packs" in path else "diagnosis-500",
                                 "doc_id": doc_id, "raw_chars": len(raw), "seen_chars": len(seen.strip()),
                                 "lines": sum(1 for ln in seen.strip().splitlines() if ln.strip()),
                                 "longest_line_words": max((len(ln.split()) for ln in seen.splitlines()), default=0),
                                 "seen_text": seen.strip().replace("\n", "⏎"), "reader_label": "", "note": ""})
                break
            d["text"] = text

with open(out_csv, "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["source", "doc_id"])
    w.writeheader()
    w.writerows(sorted(rows, key=lambda r: (r["source"], r["seen_chars"])))
print("documents read:", read)
print("drops per rule:", dict(drops_by_rule))
print("DA-C7-005 drops written:", len(rows), "->", out_csv)
print(f"seconds: {time.perf_counter() - t0:.1f}")
