"""Time of verify_shards.lineage_problems (required, the release profile) on a 100,000-row sidecar of a Nemotron Specialized source
whose every row has its licence: the check passes, so every row is read. Best of 3.

    python3 -I -B teams/01-data-a/jobs/logs/2026-12-20-licence-values/timing_lineage_problems.py

Run from the repository root; it reads the code of the checkout it runs in."""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "teams/01-data-a/shards"))
import pyarrow as pa  # noqa: E402
import verify_shards as vs  # noqa: E402

N = 100_000
cols = {"lineage_version": [vs.LINEAGE_VERSION] * N, "source_file": ["Nemotron-Pretraining-Wiki-Rewrite/part_000000.parquet"] * N,
        "source_row": list(range(N)), "source_element": [None] * N, "source_id": [f"u{i}" for i in range(N)],
        "source_family": ["nvidia/Nemotron-Pretraining-Specialized-v1"] * N, "source_attrs": [json.dumps({"license": "cc-by-4.0"})] * N}
meta = pa.table({c: cols[c] for c in vs.LINEAGE_COLUMNS})
best = []
for _ in range(3):
    t0 = time.perf_counter()
    problems = vs.lineage_problems(meta, required=True)
    best.append(time.perf_counter() - t0)
print(f"{N:,} rows, lineage_problems(required=True): best of 3 {min(best):.3f} s; problems: {problems or 'none'}")
