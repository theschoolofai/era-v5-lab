"""totals.shards_written by main's rule and by this branch's rule, from the run manifests recorded on main.

  python3 -I recompute_totals.py <commit> <file> ...   (files relative to the repository root, read with git show)
Main's rule is the shard stage's counts.written (parts written); this branch's is its counts.shards (shard files). Nothing
is run: both are read from the counts each manifest recorded. A file without a shard stage record is listed and skipped."""
import json, subprocess, sys

commit, paths = sys.argv[1], sys.argv[2:]
print(f"{'run manifest (under jobs/logs/)':90} {'recorded':>8} {'main rule':>9} {'branch rule':>11}")
for p in paths:
    m = json.loads(subprocess.run(["git", "show", f"{commit}:{p}"], capture_output=True, check=True).stdout)
    name = p.split("jobs/logs/")[1]
    c = next((s["counts"] for s in m.get("stages", []) if s.get("stage") == "shards"), None)
    if c is None:
        print(f"{name:90} (no shard stage record: not a run manifest)")
        continue
    print(f"{name:90} {m['totals'].get('shards_written')!s:>8} {c['written']:>9} {c.get('shards')!s:>11}")
