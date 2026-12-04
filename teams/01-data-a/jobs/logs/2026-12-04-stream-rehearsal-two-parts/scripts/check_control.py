"""The known-duplicate control's expected result, checked. Validation, not pipeline code.

    python3 -I check_control.py <global dedup out> <store>

The control store holds train/code-go/part-00000, train/en-fineweb-edu/part-00000 and train/code-go/part-00001, a byte
copy of code-go's part-00000 under another name. So every kept document of the two code-go parts has an exact copy in the
other, and nothing else does. Expected, and checked here:
  - global_dedup: complete; documents in = the sum of the three parts' rows; dropped = the rows of one code-go part;
  - the drop list: every row in one of the two code-go parts, each naming as kept copy the same row_in_part and doc_id in
    the other code-go part, one reason and one priority rule for all; no en-fineweb-edu row;
  - the reconcile (--stamp): ok; the part manifests name the drop list, with that many rows dropped in the one code-go part
    and 0 in the other two.
Prints each check and exits 1 if one fails.
"""
import csv
import json
import sys
from pathlib import Path

out, store = Path(sys.argv[1]), Path(sys.argv[2])
fails = []


def check(name, ok, got):
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {got}")
    if not ok:
        fails.append(name)


summary = json.loads((out / "global_dedup_summary.json").read_text(encoding="utf-8"))
with (out / "drop_list.csv").open(newline="", encoding="utf-8") as f:
    drops = list(csv.DictReader(f))
manifests = {}
for p in sorted(store.glob("out/*/parts/*/*/*.parquet.json")):
    m = json.loads(p.read_text(encoding="utf-8"))
    manifests[f"{m['part']['split']}/{m['part']['part']}"] = m
rows = {k: m["final"]["rows"] for k, m in manifests.items()}
code = sorted(k for k in rows if "/code-go/" in f"/{k}")
check("three part manifests: two code-go, one en-fineweb-edu", len(rows) == 3 and len(code) == 2, sorted(rows))
check("the two code-go parts have the same rows", len({rows[k] for k in code}) == 1, {k: rows[k] for k in code})
n = rows[code[0]] if code else -1
check("global_dedup complete", summary.get("status") == "complete", summary.get("status"))
check("documents in = the parts' rows", summary["documents_in"] == sum(rows.values()), (summary["documents_in"], sum(rows.values())))
check("dropped = one code-go part's rows", summary["documents_dropped"] == n == len(drops), (summary["documents_dropped"], n, len(drops)))
check("every invariant true", all(summary["invariants"].values()), summary["invariants"])
dropped_parts = {f"{d['split']}/{d['part']}" for d in drops}
check("every drop in one code-go part", len(dropped_parts) == 1 and dropped_parts <= set(code), sorted(dropped_parts))
check("no en-fineweb-edu row dropped", not any(d["pack_id"] != "code-go" for d in drops), sorted({d["pack_id"] for d in drops}))
other = (set(code) - dropped_parts).pop() if len(dropped_parts) == 1 and dropped_parts <= set(code) else None
same = all(f"{d['kept_split']}/{d['kept_part']}" == other and d["kept_row_in_part"] == d["row_in_part"]
           and d["kept_doc_id"] == d["doc_id"] and d["kept_pack_id"] == "code-go" for d in drops)
check("each kept copy: the same row and doc_id in the other code-go part", same and other is not None, other)
check("one reason and one priority rule for every drop", len({(d["reason"], d["priority_rule"]) for d in drops}) == 1,
      sorted({(d["reason"], d["priority_rule"], d["stage"]) for d in drops}))
for name in ("reconcile_check.json", "reconcile.json"):
    r = json.loads((out / name).read_text(encoding="utf-8")) if (out / name).is_file() else {}
    check(f"{name}: ok", r.get("ok") is True, r.get("problems") or r.get("ok"))
stamped = {k: (m.get("drop_list") or {}) for k, m in manifests.items()}
check("every part manifest names the drop list, applied", all(s.get("status") == "applied" for s in stamped.values()),
      {k: s.get("status") for k, s in stamped.items()})
want = {k: (n if k in dropped_parts else 0) for k in manifests}
got = {k: s.get("rows_dropped_in_part") for k, s in stamped.items()}
check("rows dropped per part, as stamped", got == want, got)
print("check_control:", "all as expected" if not fails else f"{len(fails)} check(s) failed: {fails}")
sys.exit(1 if fails else 0)
