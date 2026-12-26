"""Time run_pipeline.Run.droppable_parts, the reading this change touches, on a synthetic reconciliation: --docs kept documents
(default 5,000,000) in 200 train parts (in_shard, one left_out:empty per part) and 50 held-out parts written with a validation
slice (half in_shard, half left_out:not_in_slice), all reported written. Best of 3. Prints which parts would go.

    python3 -I -B teams/01-data-a/jobs/logs/2026-12-16-drop-sliced-heldout/timing_droppable_parts.py [--docs 5000000]

Run from the repository root; it reads the run_pipeline.py of the checkout it runs in, so the same command shows main's
behaviour and this branch's. Everything is written to a temporary folder that is removed at the end.
"""
import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path.cwd() / "teams/01-data-a/pipeline"))
import run_pipeline as rp  # noqa: E402


class Folders:
    """The two outputs droppable_parts reads: <run>/shards and <run>/reconcile."""
    def __init__(self, root):
        self.root = root

    def output(self, stage):
        return self.root / stage


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--docs", type=int, default=5_000_000)
    n = ap.parse_args().docs
    train = [f"train/pk-{i % 8}/part-{i:05d}.parquet" for i in range(200)]
    held = [f"heldout/pk-{i % 8}/part-{i:05d}.parquet" for i in range(50)]
    per = n // (len(train) + len(held))
    parts, status = [], []
    for p in train:
        parts += [p] * per
        status += ["in_shard"] * (per - 1) + ["left_out:empty"]
    for p in held:
        parts += [p] * per
        status += ["in_shard", "left_out:not_in_slice"] * (per // 2) + ["in_shard"] * (per % 2)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "shards").mkdir()
        (root / "reconcile").mkdir()
        (root / "shards" / "shards_summary.json").write_text(json.dumps(
            {"parts": {p: {"status": "written"} for p in train + held}}), encoding="utf-8")
        pq.write_table(pa.table({"input_part": parts, "shard_status": status}), root / "reconcile" / "reconcile_docs.parquet",
                       row_group_size=1 << 20)
        best = None
        for _ in range(3):
            t0 = time.perf_counter()
            drop, left = rp.Run.droppable_parts(Folders(root))
            s = time.perf_counter() - t0
            best = s if best is None else min(best, s)
        print(f"{len(parts):,} kept documents in {len(train)} train and {len(held)} held-out parts: best of 3 {best:.2f} s; "
              f"parts to drop {len(drop)} (train {sum(p.startswith('train/') for p in drop)}, held-out "
              f"{sum(p.startswith('heldout/') for p in drop)}), left {left}")


if __name__ == "__main__":
    main()
