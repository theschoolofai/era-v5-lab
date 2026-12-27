"""The new resume check on real recorded runs: for every pipeline_manifest.json under <root> that records a shard stage,
what a resume past that stage now does. It checks the shard folder against the recorded digest (as the resume does first),
then Run.check_resumed_shard_count (this branch's): the recorded counts.shards against the shards the folder's
shards_summary.json lists. Nothing is written: the folders are read as they are.

  python3 -I check_real_resumes.py <branch tree> <root>"""
import json, sys, time
from pathlib import Path

tree, root = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(tree / "teams/01-data-a/pipeline"))
import run_pipeline as rp

found, passed = 0, 0
t0 = time.time()
for f in sorted(root.rglob("pipeline_manifest.json")):
    m = json.loads(f.read_text(encoding="utf-8"))
    rec = next((s for s in m.get("stages", []) if s.get("stage") == "shards"), None)
    if rec is None:
        continue
    found += 1
    out = f.parent / (rec.get("output") or "shards")
    name = f"<root>/{out.relative_to(root).as_posix()}"
    if not out.is_dir():
        print(f"gone {name}: the shard folder is not on disk (a resume stops at the digest check)")
        continue
    if rp.digest(out)[0] != rec.get("digest"):
        print(f"diff {name}: the folder is not the recorded one (a resume stops at the digest check)")
        continue
    try:
        rp.Run.check_resumed_shard_count(out, rec)
        passed += 1
        print(f"ok   {name}: recorded counts.shards {rec['counts']['shards']}, the summary lists the same")
    except rp.Stop as e:
        print(f"STOP {name}: {e}")
print(f"{found} recorded shard stages, {passed} resume past the count check; {time.time() - t0:.1f} s")
