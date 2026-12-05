"""The known-duplicate control's expected result, checked. Validation, not pipeline code.

    python3 -I check_control.py <global dedup out> <store>

The control store holds three parts: two of one pack that are byte copies of each other under two part names (the control
copies train/en-fineweb-edu/part-00000 as part-00001), and one part of another pack. So every kept document of the two
copies has an exact copy in the other, and nothing else does. Expected, and checked here:
  - global_dedup: complete; documents in = the sum of the three parts' rows; dropped = the rows of one copy;
  - the drop list: every row in one of the two copies, each naming as kept copy the same row_in_part and doc_id in the
    other copy, one reason and one priority rule for all; no row of the other pack;
  - the reconcile (--stamp): ok; the part manifests name the drop list, with that many rows dropped in the one copy and 0
    in the other two.
Prints each check and exits 1 if one fails.
"""
import csv
import json
import sys
from collections import defaultdict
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
manifests, by_pack = {}, defaultdict(list)
for p in sorted(store.glob("out/*/parts/*/*/*.parquet.json")):
    m = json.loads(p.read_text(encoding="utf-8"))
    key = f"{m['part']['split']}/{m['part']['part']}"
    manifests[key] = m
    by_pack[m["part"]["pack_id"]].append(key)
rows = {k: m["final"]["rows"] for k, m in manifests.items()}
dup = [pk for pk, ks in by_pack.items() if len(ks) == 2]
pack = dup[0] if len(dup) == 1 else None
copies = sorted(by_pack[pack]) if pack else []
check("three part manifests: two parts of one pack, one of another", len(rows) == 3 and pack is not None and len(by_pack) == 2,
      {pk: sorted(ks) for pk, ks in by_pack.items()})
check("the two copies have the same raw sha256 and rows",
      len({manifests[k]["raw_input"]["sha256"] for k in copies}) == 1 and len({rows[k] for k in copies}) == 1,
      {k: (manifests[k]["raw_input"]["sha256"][:12], rows[k]) for k in copies})
n = rows[copies[0]] if copies else -1
check("global_dedup complete", summary.get("status") == "complete", summary.get("status"))
check("documents in = the parts' rows", summary["documents_in"] == sum(rows.values()), (summary["documents_in"], sum(rows.values())))
check("dropped = one copy's rows", summary["documents_dropped"] == n == len(drops), (summary["documents_dropped"], n, len(drops)))
check("every invariant true", all(summary["invariants"].values()), summary["invariants"])
dropped_parts = {f"{d['split']}/{d['part']}" for d in drops}
check("every drop in one of the two copies", len(dropped_parts) == 1 and dropped_parts <= set(copies), sorted(dropped_parts))
check("no row of the other pack dropped", all(d["pack_id"] == pack for d in drops), sorted({d["pack_id"] for d in drops}))
other = (set(copies) - dropped_parts).pop() if len(dropped_parts) == 1 and dropped_parts <= set(copies) else None
same = all(f"{d['kept_split']}/{d['kept_part']}" == other and d["kept_row_in_part"] == d["row_in_part"]
           and d["kept_doc_id"] == d["doc_id"] and d["kept_pack_id"] == pack for d in drops)
check("each kept copy: the same row and doc_id in the other copy", same and other is not None, other)
check("one reason and one priority rule for every drop", len({(d["reason"], d["priority_rule"]) for d in drops}) == 1,
      sorted({(d["reason"], d["priority_rule"], d["stage"]) for d in drops}))
check("the summary says H3 is not applied", "H3" in (summary.get("not_applied") or {}), (summary.get("not_applied") or {}).get("H3", "")[:80])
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
