"""One side of a comparison of the mixture loader on two checkouts, on the same synthetic shards (test_mixture_loader.Corpus).

  python compare_checkouts.py <checkout of main> <work folder> old
  python compare_checkouts.py <checkout of #2280> <work folder> new
  python compare_checkouts.py <checkout of main> <work folder> old        # again: now it also resumes the state `new` saved
  python compare_checkouts.py - <work folder> report

Each side writes out-<side>.json: config, shard list and catalog hashes and the sha256 of 40 batches without a cache, on an
empty and on a full cache, with verify_threads: auto (new side), for two ranks, and after resuming the other side's saved state.
"""
import hashlib
import json
import sys
from pathlib import Path

if sys.argv[3] == "report":
    o, n = (json.load(open(Path(sys.argv[2]) / f"out-{m}.json")) for m in ("old", "new"))
    assert not o["new"] and n["new"], "old must be main and new the branch"
    same = {k: o[k] == n[k] for k in ("plain", "cache", "again", "2 ranks", "after17")}
    same |= {k: n[k] == o["plain"] for k in ("auto", "auto+cache")}
    same |= {"new resumes old's state": n["resumed the other's state"] == o["after17"], "old resumes new's state": o["resumed the other's state"] == n["after17"]}
    print("\n".join(f"{k}: {'same' if v else 'DIFFERENT'}" for k, v in same.items()), f"\ndistinct batches: {len(set(o['plain'][3]))} of 40")
    sys.exit(0 if all(same.values()) else 1)
src, work, mode = sys.argv[1:4]
sys.path[:0] = [src + "/teams/06-performance", src + "/teams/06-performance/correctness"]
from dataio.mixture import loader as ml, shards as sh
import test_mixture_loader as t
assert Path(ml.__file__).is_relative_to(Path(src)), ml.__file__
root = Path(work) / "shards"
if not root.exists(): t.Corpus(root)
c = object.__new__(t.Corpus); c.root, c.csv, c.byte_table = root, root / "indic_share.csv", root / "bytes.npz"
def cfg(**rt):
    x = c.config(rows=8, seq_len=64); x["shards"]["verify"] = "full"; x["runtime"].update(rt); return x
new = hasattr(sh, "lock_shard"); out = {"new": new}
def run(l, n): return [hashlib.sha256(l.next().numpy().tobytes()).hexdigest()[:16] for _ in range(n)]
cache = str(Path(work) / f"cache-{mode}")
for name, rt in {"plain": {}, "cache": {"index_cache_dir": cache}, "again": {"index_cache_dir": cache}, **({"auto": {"verify_threads": "auto"}, "auto+cache": {"verify_threads": "auto", "index_cache_dir": cache + "2"}} if new else {})}.items():
    l = ml.MixtureLoader(cfg(**rt)); out[name] = [l.config_sha256[:16], l.manifest[:16], l.catalog[:16], run(l, 40)]
two = [ml.MixtureLoader(cfg(), r, 2) for r in (0, 1)]; out["2 ranks"] = [run(l, 10) for l in two]
l = ml.MixtureLoader(cfg()); run(l, 17); st = json.dumps(l.state_dict()); Path(work, f"state-{mode}.json").write_text(st); out["after17"] = run(l, 10)
other = Path(work, f"state-{'old' if mode == 'new' else 'new'}.json")
if other.exists():
    l = ml.MixtureLoader(cfg(**({"verify_threads": 3} if new else {}))); l.load_state_dict(json.loads(other.read_text())); out["resumed the other's state"] = run(l, 10)
Path(work, f"out-{mode}.json").write_text(json.dumps(out))
