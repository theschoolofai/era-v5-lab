"""Real licences of every subset of the three Nemotron Specialized sources (Hugging Face dataset viewer: the subsets of each source,
then the first rows of each) through shard_writer.source_lineage and the release check's lineage step (verify_shards.lineage_problems,
required), as general_to_part_v1 would write their meta. Prints, per subset, the rows read, the distinct licences and what the
check reports, so a licence value that the non-empty rule would refuse shows up here.

    python3 -I -B teams/01-data-a/jobs/logs/2026-12-20-licence-values/real_licences_all_subsets.py

Run from the repository root; it reads the code of the checkout it runs in.
"""
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "teams/01-data-a/shards"))
import pyarrow as pa  # noqa: E402
import shard_writer as sw  # noqa: E402
import verify_shards as vs  # noqa: E402

API = "https://datasets-server.huggingface.co"
SOURCES = ["nvidia/Nemotron-Pretraining-Specialized-v1", "nvidia/Nemotron-Pretraining-Specialized-v1.1",
           "nvidia/Nemotron-Pretraining-Specialized-v1.2"]


def get(path, **q):
    return json.load(urllib.request.urlopen(f"{API}/{path}?{urllib.parse.urlencode(q)}", timeout=120))


total = refused = 0
for ds in SOURCES:
    for sp in get("splits", dataset=ds)["splits"]:
        if sp["split"] != "train":
            continue
        rows = [r["row"] for r in get("first-rows", dataset=ds, config=sp["config"], split="train")["rows"]]
        lin = []
        for i, row in enumerate(rows):
            meta = {k: v for k, v in row.items() if k != "text"}          # general_to_part_v1: the row's other top-level columns
            meta.update({"_id": row.get("uuid"), "_row": i, "_part": f"{sp['config']}/part_000000.parquet"})
            lin.append(sw.source_lineage(json.dumps(meta), f"{ds} | {sp['config']}/part_000000.parquet", "p.parquet", i))
        problems = vs.lineage_problems(pa.table({c: [x[c] for x in lin] for c in vs.LINEAGE_COLUMNS}), required=True)
        licences = sorted({str(r.get("license")) for r in rows})
        total += len(rows)
        refused += bool(problems)
        print(f"{ds} / {sp['config']}: {len(rows)} rows; licences {licences}; check: {problems[0][:100] if problems else 'no problem'}")
print(f"{total} real rows in all; subsets with a problem: {refused}")
