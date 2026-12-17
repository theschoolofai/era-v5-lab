"""Time audit/check_shard.py's run_checks on one large shard: --docs documents (default 100,000, about what a 2^26-token shard of
670-token documents holds), 8 tokens each, with a full lineage sidecar of OpenCoder-LLM/opc-annealing-corpus (REQUIRED_ATTRS: lang).
Best of 3, without and (where the auditor has it) with require_lineage. Prints the lineage rows it gives.

    python3 -I -B teams/01-data-a/jobs/logs/2026-12-17-check-shard-lineage/timing_lineage.py [--docs 100000]

Run from the repository root; it uses the check_shard.py of the checkout it runs in, so the same command times main and this branch.
The shard is written to a temporary folder that is removed at the end.
"""
import argparse
import importlib.util
import inspect
import json
import sys
import tempfile
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

TESTS = Path.cwd() / "teams/01-data-a/tests/audit"
sys.path.insert(0, str(TESTS))
import test_check_shard as tcs  # noqa: E402  (write_shard: a shard with its manifest, as the auditor's tests write it)

cs = tcs.cs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--docs", type=int, default=100_000)
    n = ap.parse_args().docs
    docs = [[11, 12, 13, 14, 15, 16, 17, cs.EOS_ID]] * n
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        tcs.write_shard(d, docs=docs)
        side = d / f"{tcs.SID}.docs.parquet"
        t = pq.read_table(side)
        for name, values in (("source_file", pa.array([f"data/f.parquet#rg{i // 1000:04d}-{i // 1000:04d}" for i in range(n)])),
                             ("source_row", pa.array(range(n), pa.int64())), ("source_element", pa.array([None] * n, pa.int64())),
                             ("source_id", pa.array([f"x{i}" for i in range(n)], pa.string())),
                             ("source_attrs", pa.array([json.dumps({"lang": "go", "license": "mit", "path": f"src/f{i}.go"}) for i in range(n)])),
                             ("source_family", pa.array(["OpenCoder-LLM/opc-annealing-corpus"] * n)), ("lineage_version", pa.array([1] * n, pa.int32()))):
            t = t.append_column(name, values)
        pq.write_table(t, side)
        man = json.loads((d / f"{tcs.SID}.json").read_text())
        man["sample_metadata_sha256"] = tcs._sha(side)
        (d / f"{tcs.SID}.json").write_text(json.dumps(man))
        modes = [{}] + ([{"require_lineage": True}] if "require_lineage" in inspect.signature(cs.run_checks).parameters else [])
        for kw in modes:
            best, rows = None, None
            for _ in range(3):
                t0 = time.perf_counter()
                rows = cs.run_checks(d, tcs.SID, **kw)
                s = time.perf_counter() - t0
                best = s if best is None else min(best, s)
            lineage = [f"{r['status']}: {r['check']} ({r['observed']})" for r in rows if "lineage" in r["check"]]
            print(f"{n:,} documents, run_checks({', '.join(f'{k}={v}' for k, v in kw.items())}): best of 3 {best:.2f} s; "
                  f"{len(rows)} rows; lineage rows: {lineage or 'none'}")


if __name__ == "__main__":
    main()
