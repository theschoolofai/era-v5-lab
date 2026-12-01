"""Generate fake attribution inputs at production per-pack/split counts; no corpus data.

Run with Python/PyArrow: synthetic_scale.py --out out/attribution-scale-<new-name>
Then run the printed builder command in a separate process for a clean peak RSS.
The reconciliation fixture is synthetic, not evidence of ledger reconciliation.
"""
import argparse
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO / "teams/01-data-a/pipeline"))
import attribution_v1 as av  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402


def write_json(path, value):
    path.write_text(json.dumps(value, indent=1) + "\n", encoding="utf-8")


def generate(out):
    out.mkdir(parents=True, exist_ok=False)
    shards, raw = out / "shards", out / "raw"
    shards.mkdir()
    raw.mkdir()
    actual = json.loads((REPO / "teams/01-data-a/jobs/results/2026-11-19-first-training/reconcile_summary.json").read_text())
    parts, entries, by_pack = {}, [], {}
    for pack, splits in sorted(actual["by_pack"].items()):
        by_pack[pack] = {}
        for split, counts in sorted(splits.items()):
            n = counts.get("in_shard", 0)
            if not n:
                continue
            by_pack[pack][split] = {"in_shard": n}
            # One raw file per split/pack, with multiple Arrow batches/row groups.
            rel = f"{split}/{pack}/part-00000.parquet"
            path = raw / rel
            path.parent.mkdir(parents=True)
            raw_schema = pa.schema([(c, pa.string()) for c in ("pack_id", "doc_id", "url", "source")])
            with pq.ParquetWriter(path, raw_schema, compression="zstd") as writer:
                for i in range(0, n + 1, 65536):
                    count = min(65536, n + 1 - i)  # one unwritten raw row per pack/split
                    writer.write_table(pa.table({"pack_id": [pack] * count,
                        "doc_id": [f"{split}-{j:09}" for j in range(i, i + count)],
                        "url": [None if "sangraha" in pack or pack.startswith("cadj-") else "synthetic/path"] * count,
                        "source": ["synthetic-source"] * count}, schema=raw_schema))
            entries.append({"path": rel, "pack_id": pack, "rows": n + 1, "sha256": av.sha256(path)})
            split_out = "validation" if split == "heldout" else "train"
            ids = []
            for number, start in enumerate(range(0, n, 65536)):
                sid = f"{pack}-{split_out}-{number:06}"
                dmap = shards / f"{sid}.docs.parquet"
                size = min(65536, n - start)
                pq.write_table(pa.table({"doc_id": [f"{split}-{j:09}" for j in range(start, start + size)]}), dmap)
                write_json(shards / f"{sid}.json", {"schema_version": "shard-v1", "shard_id": sid,
                    "pack_id": pack, "split": split_out, "doc_count": size, "sample_metadata_sha256": av.sha256(dmap)})
                ids.append({"shard_id": sid})
            parts[rel] = {"status": "written", "pack_id": pack, "shards": ids}
    write_json(shards / "shards_summary.json", {"run_id": "synthetic-attribution-scale", "parts": parts,
                "settings": {"synthetic": True}, "cleaning_pipeline_sha256": None})
    write_json(out / "raw_inventory.json", {"shards": entries})
    write_json(out / "reconcile_summary.json", {"ok": True, "run_id": "synthetic-attribution-scale",
        "in_shards": actual["in_shards"], "by_pack": by_pack,
        "inputs": {"shard_files": {p.name: av.sha256(p) for p in sorted(shards.iterdir())}},
        "totals": {}, "ledger_rows": None, "kept": None})
    print(f"{sys.executable} -I teams/01-data-a/pipeline/attribution_v1.py --shards {shards} --raw {raw} "
          f"--expected-run-id synthetic-attribution-scale "
          f"--raw-inventory {out / 'raw_inventory.json'} --reconcile {out / 'reconcile_summary.json'} "
          f"--out {out / 'result'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    generate(parser.parse_args().out)
