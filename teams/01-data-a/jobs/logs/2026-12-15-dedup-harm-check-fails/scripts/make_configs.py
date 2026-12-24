"""The four run configs: main's and this branch's runner, each up to dedup ("to": "dedup"), adopting the 1% sample run's
clean and overlap folders and either its own dedup folder (as run) or the planted gold case's (fail).

  python3 -I make_configs.py <1% sample run folder> <fail dedup folder> <out folder for the runs> <config folder>"""
import json, sys
from pathlib import Path

run, fail, out, cfgs = (Path(a) for a in sys.argv[1:5])
cfgs.mkdir(parents=True, exist_ok=True)
for case, dedup in (("asrun", run / "dedup"), ("fail", fail)):
    for code in ("main", "branch"):
        cfg = {"run_id": f"gap7-1pct-{case}", "out": str(out / code), "to": "dedup",
               "stages": {"clean": {"mode": "adopt", "output": str(run / "clean")},
                          "overlap": {"mode": "adopt", "output": str(run / "overlap")},
                          "dedup": {"mode": "adopt", "output": str(dedup)}}}
        (cfgs / f"{code}_{case}.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
print(sorted(p.name for p in cfgs.glob("*.json")))
