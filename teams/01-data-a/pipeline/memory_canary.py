#!/usr/bin/env python3
"""V7-PA-001: a real-PyArrow memory canary for the decoded-input paths. Small fixtures that make a Parquet reader's memory jump (a size jump inside one row
group, repeated dictionary text, nested fan-out, one oversized record) are written, then read through the shared read policy (arrowtools.iter_sized) in a
CHILD process; the whole process tree's peak RSS, the elapsed time and the kept rows are measured and compared with a limit declared BEFORE the run.

    python3 memory_canary.py --limit-mb 1500 [--out RESULT.json] [--scale 1.0]

Exit 1 when a fixture goes over the limit or loses rows. The limit is a per-worker figure from the selected host and its concurrency (host memory divided
by workers, less the OS); do not multiply workers until this fits. The numbers are measured, not claimed: run it on the deployed CPU image.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

READER = r'''
import sys, json
sys.path.insert(0, sys.argv[1])
import pyarrow.parquet as pq
import arrowtools as at
pf = pq.ParquetFile(sys.argv[2])
rows = peak_batch = 0
for batch in at.iter_sized(pf, at.READ_TARGET_BYTES, 8192):
    rows += batch.num_rows
    peak_batch = max(peak_batch, batch.nbytes)
print(json.dumps({"rows": rows, "peak_batch_mb": round(peak_batch / 1048576, 1)}))
'''


def _tree_rss_bytes(root_pid):
    """Resident bytes of a process and all its descendants, read from /proc (Linux). 0 where /proc is missing."""
    try:
        names = [d for d in os.listdir("/proc") if d.isdigit()]
    except OSError:
        return 0
    parent, rss = {}, {}
    for d in names:
        try:
            st = open(f"/proc/{d}/stat").read()
            parent[int(d)] = int(st[st.rindex(")") + 2:].split()[1])
            for line in open(f"/proc/{d}/status"):
                if line.startswith("VmRSS:"):
                    rss[int(d)] = int(line.split()[1]) * 1024
        except (OSError, ValueError, IndexError):
            pass
    tree, grow = {root_pid}, True
    while grow:
        grow = False
        for pid, ppid in parent.items():
            if ppid in tree and pid not in tree:
                tree.add(pid)
                grow = True
    return sum(rss.get(p, 0) for p in tree)


def run_measured(cmd):
    """Run cmd; return (returncode, stdout, stderr, peak tree RSS in MiB, seconds). The peak is SAMPLED every 10 ms (VmRSS of the process and its
    descendants), not taken from ru_maxrss, which a fork inherits from the parent's size."""
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    peak = 0
    import threading
    out = {}
    t = threading.Thread(target=lambda: out.update(zip(("o", "e"), proc.communicate())))
    t.start()
    while t.is_alive():
        peak = max(peak, _tree_rss_bytes(proc.pid))
        time.sleep(0.01)
    t.join()
    return proc.returncode, out.get("o", ""), out.get("e", ""), round(peak / 1048576, 1), time.perf_counter() - t0


def make_fixtures(root: Path, scale: float):
    import pyarrow as pa
    import pyarrow.parquet as pq
    mb = lambda n: max(1, int(n * scale))
    out = {}
    # a size jump inside ONE row group: many short texts, then a few huge ones
    texts = ["short"] * 4000 + ["x" * (mb(8) << 20) for _ in range(8)]
    pq.write_table(pa.table({"text": texts}), root / "size_jump.parquet", row_group_size=len(texts))
    out["size_jump"] = len(texts)
    # repeated dictionary text: one 200 KB string repeated, stored as a dictionary (small on disk, large decoded)
    big = "d" * (200 << 10)
    n = mb(600)
    pq.write_table(pa.table({"text": pa.array([big] * n).dictionary_encode()}), root / "dictionary.parquet", row_group_size=n, use_dictionary=True)
    out["dictionary"] = n
    # nested fan-out: a list column whose lists repeat a value
    fan = mb(2000)
    pq.write_table(pa.table({"text": ["t"] * fan, "parts": [["p" * 20000] * 50 for _ in range(fan)]}), root / "nested.parquet", row_group_size=fan)
    out["nested"] = fan
    # one oversized record
    pq.write_table(pa.table({"text": ["ok", "y" * (mb(256) << 20), "ok"]}), root / "oversized.parquet", row_group_size=3)
    out["oversized"] = 3
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit-mb", type=float, required=True, help="the per-worker peak RSS limit, declared before the run")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    results, bad = [], []
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        expected = make_fixtures(root, a.scale)
        for name, rows in expected.items():
            path = root / f"{name}.parquet"
            rc, so, se, peak_mb, seconds = run_measured([sys.executable, "-I", "-c", READER, str(HERE), str(path)])
            row = {"fixture": name, "expected_rows": rows, "peak_tree_rss_mb": peak_mb, "seconds": round(seconds, 2), "file_mb": round(path.stat().st_size / 1048576, 1)}
            if rc == 0:
                row.update(json.loads(so.strip().splitlines()[-1]))
            else:
                row["error"] = se[-300:]
            results.append(row)
            if rc != 0 or row.get("rows") != rows or peak_mb > a.limit_mb:
                bad.append(name)
    doc = {"limit_mb": a.limit_mb, "scale": a.scale, "python": sys.version.split()[0], "fixtures": results, "over_limit_or_lost_rows": bad}
    if a.out:
        a.out.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    print(json.dumps(doc, indent=1))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
