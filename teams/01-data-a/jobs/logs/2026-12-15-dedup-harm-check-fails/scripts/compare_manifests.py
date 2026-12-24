"""main's and this branch's pipeline_manifest.json of the same run, up to dedup: every stage's digest, file count and
counts, and every check, side by side. Prints what differs."""
import json, sys
a, b = (json.load(open(p, encoding="utf-8")) for p in sys.argv[1:3])
for sa, sb in zip(a["stages"], b["stages"]):
    assert sa["stage"] == sb["stage"]
    for k in ("digest", "files"):
        print(f"{sa['stage']:8} {k:7} {'same' if sa[k] == sb[k] else 'DIFFERS'}  {str(sa[k])[:16]}")
    ca, cb = sa["counts"], sb["counts"]
    same = {k for k in ca if k in cb and ca[k] == cb[k]}
    print(f"{sa['stage']:8} counts  same: {sorted(k for k in same if k != 'by_part')}"
          + (f" (by_part: {len(ca['by_part'])} parts)" if "by_part" in same else ""))
    for k in sorted(set(ca) ^ set(cb) | {k for k in set(ca) & set(cb) if ca[k] != cb[k]}):
        print(f"{'':8} counts  {k}: main {json.dumps(ca.get(k, '(none)'))}, branch {json.dumps(cb.get(k, '(none)'))}")
ka = [(c["check"], c["ok"]) for c in a["checks"]]
kb = [(c["check"], c["ok"]) for c in b["checks"]]
print(f"checks: main {len(ka)} ({sum(ok for _, ok in ka)} ok), branch {len(kb)} ({sum(ok for _, ok in kb)} ok)")
print("checks only on the branch:", [f"{c['check']}: {c['detail']}" for c in b["checks"] if (c["check"], c["ok"]) not in ka])
print("checks only on main:", [c for c in ka if c not in kb])
print("totals:", "same" if a["totals"] == b["totals"] else "DIFFER", a["totals"], b["totals"])
