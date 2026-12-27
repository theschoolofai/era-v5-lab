"""The gold "fail" case on real data, for dedup.py as it is on main.

From the 1% sample run's own dedup config (cfg/dedup.json), write a config where sci-finepdfs is not licence-usable and
a gold folder whose sci-finepdfs_gold.csv lists the first doc_id of its train part. dedup.py's rule 1 then removes the
pack's train documents, the planted gold one among them, and its harm check says "fail".

  python3 -I plant_gold_case.py <1% sample run folder> <repository root>
writes <root>/out/gap7gold/sci-finepdfs_gold.csv and <root>/out/gap7-fail-dedup.json; the run folder must be linked as
<root>/out/src (dedup.py takes paths relative to the repository root)."""
import json, sys
from pathlib import Path
import pyarrow.parquet as pq

run, root = Path(sys.argv[1]), Path(sys.argv[2])
ids = pq.read_table(run / "clean/train/sci-finepdfs/part-00000.parquet", columns=["doc_id"]).column("doc_id").to_pylist()
(root / "out/gap7gold").mkdir(parents=True, exist_ok=True)
(root / "out/gap7gold/sci-finepdfs_gold.csv").write_text(f"doc_id\n{ids[0]}\n", encoding="utf-8")
cfg = json.loads((run / "cfg/dedup.json").read_text(encoding="utf-8"))
cfg.update(results="out/src/overlap", inputs="out/src/clean", out="out/gap7-fail/dedup", gold_dirs=["out/gap7gold"])
cfg["licence_usable"]["sci-finepdfs"] = False
cfg["_comment"] = "gap 7 real-data case: the 1% sample's dedup config, with sci-finepdfs unusable and one planted gold row"
(root / "out/gap7-fail-dedup.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
print(f"planted gold {ids[0]} (1 of {len(ids)} sci-finepdfs train documents)")
