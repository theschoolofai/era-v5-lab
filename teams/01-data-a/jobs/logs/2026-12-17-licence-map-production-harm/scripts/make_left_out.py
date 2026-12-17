"""The left-out case: the dedup config the 1% sample run's dedup.py ran with (its dedup_summary.json "config"), with one
pack taken out of licence_usable, reading the run's overlap and cleaned folders through out/followup-src (a link to the
run folder: dedup.py takes paths relative to the repository root), written to <scratch>/left_out_dedup.json.

  python3 -I make_left_out.py <1% sample run folder> <pack> <scratch folder>"""
import json, sys
from pathlib import Path

run, pack, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
cfg = json.loads((run / "dedup" / "dedup_summary.json").read_text(encoding="utf-8"))["config"]
assert cfg["licence_usable"].pop(pack) is True, f"{pack} is not a usable pack of the map"
cfg.update(results="out/followup-src/overlap", inputs="out/followup-src/clean", out="out/followup-left-out-dedup")
(out / "left_out_dedup.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
print(f"left out of licence_usable: {pack}; {len(cfg['licence_usable'])} packs left in the map; "
      f"default_licence_usable {json.dumps(cfg['default_licence_usable'])}; gold_dirs {cfg['gold_dirs']}")
