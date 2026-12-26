"""How the rows of two check_shard.py --json reports differ: per check name, how many shards changed status, expected
or observed, with one example. Rows only in one report are listed by name. IDs, counts and hashes only.

    python3 -I diff_rows.py <main.json> <changed.json>
"""
import json
import sys
from collections import Counter

a, b = (json.loads(open(p, encoding="utf-8").read()) for p in sys.argv[1:3])
changes, examples = Counter(), {}
for sid in sorted(set(a["shards"]) | set(b["shards"])):
    ra = {r["check"]: r for r in a["shards"].get(sid, {}).get("checks", [])}
    rb = {r["check"]: r for r in b["shards"].get(sid, {}).get("checks", [])}
    for check in sorted(set(ra) | set(rb)):
        x, y = ra.get(check), rb.get(check)
        if x == y:
            continue
        if x is None or y is None:
            key = (check, f"only in {'changed' if x is None else 'main'}: {(y or x)['status']}")
        else:
            key = (check, " ".join(f"{k} {x[k]!s:.24} -> {y[k]!s:.24}" if k != "expected" else "expected text"
                                   for k in ("status", "expected", "observed") if x[k] != y[k]))
        changes[key] += 1
        examples.setdefault(key, sid)
print(f"shards: {len(a['shards'])} in main's report, {len(b['shards'])} in the changed one; counts "
      f"{a.get('counts')} -> {b.get('counts')}")
for (check, what), n in sorted(changes.items()):
    print(f"  {n} shard(s), {check!r}: {what} (e.g. {examples[(check, what)]})")
if not changes:
    print("  no row differs")
