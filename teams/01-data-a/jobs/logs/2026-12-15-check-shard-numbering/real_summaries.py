"""The map check's numbering and block rows on every real shards_summary.json committed on main, with main's
check_shard.py and with the fix. Reads the summaries only (subset mode: the shard files are mostly not committed)."""
import importlib.util, json, sys
from pathlib import Path

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

root_main, root_fix = Path(sys.argv[1]), Path(sys.argv[2])
before = load(root_main / "teams/01-data-a/audit/check_shard.py", "cs_main")
after = load(root_fix / "teams/01-data-a/audit/check_shard.py", "cs_fix")
tot = {"main": 0, "fix": 0}
for f in sorted(p for p in (root_main / "teams").rglob("shards_summary.json") if "/tests/" not in str(p)):
    s = json.loads(f.read_text(encoding="utf-8"))
    out = []
    for tag, cs in (("main", before), ("fix", after)):
        rows = [r for r in cs.run_map_checks(f.parent, s, subset=True) if "numbered from" in r["check"] or "its block" in r["check"]]
        bad = [r["check"] for r in rows if r["status"] == cs.FAIL]
        tot[tag] += len(bad)
        out.append(f"{tag}: {len(rows) - len(bad)} PASS, {len(bad)} FAIL" + (f" ({bad[0]}{' ...' if len(bad) > 1 else ''})" if bad else ""))
    print(f"{f.relative_to(root_main)}\n    " + "\n    ".join(out))
print(f"numbering/block FAIL rows in all: main {tot['main']}, fix {tot['fix']}")
