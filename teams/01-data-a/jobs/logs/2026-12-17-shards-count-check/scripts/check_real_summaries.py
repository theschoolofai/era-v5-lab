"""The new shard-stage check on real shard summaries: for every shards_summary.json under <root>, counts.shards against the
shards its written parts list (run_pipeline.listed_shards, this branch's), and the shards_written the manifest would
record. No shard is written: the summaries are read as they are.

  python3 -I check_real_summaries.py <branch tree> <root>"""
import json, sys
from pathlib import Path

tree, root = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(tree / "teams/01-data-a/pipeline"))
import run_pipeline as rp

files = sorted(root.rglob("shards_summary.json"))
bad = 0
for f in files:
    s = json.loads(f.read_text(encoding="utf-8"))
    n, listed = (s.get("counts") or {}).get("shards"), rp.listed_shards(s)
    ok = type(n) is int and n == listed
    bad += not ok
    print(f"{'ok  ' if ok else 'FAIL'} <root>/{f.relative_to(root).as_posix()}: counts.shards {json.dumps(n)}, "
          f"listed {listed}, parts {len(s.get('parts') or {})}, written {(s.get('counts') or {}).get('written')}")
print(f"{len(files)} summaries, {len(files) - bad} pass, {bad} fail")
