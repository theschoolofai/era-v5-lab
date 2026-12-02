r"""Timing step for the shard stage: tokens per second for each number of writers, on the machine the job will run on.

  python -I teams/01-data-a/shards/time_writers.py --input <run>/final --manifest <run>/pipeline_manifest.json \
      --tokenizer <p1536>/tokenizer.json --dataset-version corpus-v1 --pack-table <pack table> \
      --work-dir out/time_writers --workers 1 8 16 32 [--pack code-go --pack en-dclm ...] [--keep]

Why. stages.shards.workers (run_shards.py --workers N) writes N packs at once. A recommendation such as "workers": 32 comes
from one 12-core Mac (jobs/logs/2026-11-29-b5-shard-writer-twice-mac) and is to be measured on the job machine first: the
best number depends on the vCPUs the job really has, on its memory (a writer peaks at 1 to 4 GB on the sample) and on the
largest pack, which sets the shortest possible run. This script is that measurement. Run it on a few packs (--pack, one big
and a few small ones is enough) before the job request names "workers".

What it does. For each N in --workers it runs run_shards.py (in this process, --no-verify, so only the writing is timed) into
<work-dir>/w<N>, which must not exist yet, and prints one line per N: wall seconds, tokens, tokens per second, tokens per
second per writer (the figure #1010 gives), the highest peak memory of one writer and N times it (an upper bound for the
run's writers). The same shards must come out for every N: the script compares the files of each run (all but
shards_summary.json, which holds the timings) and says "identical" or "DIFFERENT" (exit 1). Every argument it does not know
(--split, --tokens, --validation-fraction, --any-tokenizer, ...) goes to run_shards.py unchanged. The shards of a run are
deleted once they are compared, unless --keep. A table is also written to <work-dir>/timing.json.

Threads. run_shards.py gives each writer CPUs / N tokenizer threads unless RAYON_NUM_THREADS is set, and it counts CPUs with
sched_getaffinity, which in a container can say the host's. The script prints both CPU counts and the variable; set
RAYON_NUM_THREADS=1 in the environment to time one thread per writer.

Nothing here changes a shard: it only calls run_shards.py.
"""
import sys
sys.dont_write_bytecode = True

import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # python -I does not put the script's folder on sys.path
import run_shards  # noqa: E402

SUMMARY = run_shards.SUMMARY
THREADS = "RAYON_NUM_THREADS"


def cpus():
    """(CPUs this process may use, CPUs the machine has): they differ in a container."""
    usable = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    return usable, os.cpu_count()


def files_digest(folder):
    """One sha256 over the name and sha256 of every file under `folder` except the summary (it holds the timings)."""
    h = hashlib.sha256()
    for path in sorted(p for p in Path(folder).rglob("*") if p.is_file() and p.name != SUMMARY):
        h.update(path.relative_to(folder).as_posix().encode() + b"\0")
        h.update(hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()


def time_one(n, args, passthrough, work_dir, keep):
    """Run run_shards.py with n writers into <work_dir>/w<n>; the figures of that run."""
    out = work_dir / f"w{n}"
    if out.exists():
        raise SystemExit(f"time_writers: {out} exists already; use a new --work-dir")
    saved = os.environ.get(THREADS)  # the caller's value stands unless --threads replaces it; unset: run_shards.py uses CPUs / n
    if args.threads is not None:
        os.environ[THREADS] = str(args.threads)
    try:
        argv = ["--input", str(args.input), "--manifest", str(args.manifest), "--tokenizer", str(args.tokenizer),
                "--out", str(out), "--workers", str(n), "--no-verify", *passthrough]
        started = time.monotonic()
        code = run_shards.main(argv)
        wall = time.monotonic() - started
    finally:  # run_shards.py sets the variable itself for more than one writer: put the caller's value back after every count
        os.environ.pop(THREADS, None)
        if saved is not None:
            os.environ[THREADS] = saved
    summary = json.loads((out / SUMMARY).read_text(encoding="utf-8"))
    written = [e for e in summary["parts"].values() if e["status"] == "written"]
    tokens = sum(e["tokens"] for e in written)
    peaks = [e["peak_rss_mb"] for e in written if e.get("peak_rss_mb") is not None]
    wall = round(wall, 1)  # the rates are of the wall time the table shows
    row = {"workers": n, "exit_code": code, "parts_written": len(written), "tokens": tokens, "wall_seconds": wall,
           "tokens_per_second": round(tokens / wall) if wall > 0 else None,
           "tokens_per_second_per_writer": round(tokens / wall / n) if wall > 0 else None,
           "writer_seconds_sum": round(sum(e.get("seconds") or 0 for e in written), 1),
           "peak_writer_mib": max(peaks) if peaks else None, "peak_bound_mib": round(n * max(peaks)) if peaks else None,
           "files_sha256": files_digest(out)}
    if not keep:
        shutil.rmtree(out)
    return row


def render(rows):
    lines = [f"{'workers':>7} {'wall s':>9} {'tokens':>14} {'tokens/s':>12} {'per writer':>11} {'writer peak MiB':>16} {'N x peak MiB':>13}"]
    for r in rows:
        lines.append(f"{r['workers']:>7} {r['wall_seconds']:>9} {r['tokens']:>14} {r['tokens_per_second'] or '-':>12} "
                     f"{r['tokens_per_second_per_writer'] or '-':>11} {r['peak_writer_mib'] or '-':>16} {r['peak_bound_mib'] or '-':>13}")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog="Other arguments are passed to run_shards.py.")
    ap.add_argument("--input", type=Path, required=True, help="the run's final folder, as for run_shards.py")
    ap.add_argument("--manifest", type=Path, required=True, help="the run's pipeline_manifest.json")
    ap.add_argument("--tokenizer", type=Path, required=True, help="G3's frozen p1536 tokenizer.json")
    ap.add_argument("--work-dir", type=Path, required=True, help="a new folder: one subfolder w<N> per writer count")
    ap.add_argument("--workers", type=int, nargs="+", required=True, metavar="N", help="the writer counts to time, e.g. 1 8 16 32")
    ap.add_argument("--threads", type=int, help=f"{THREADS} for every count (default: not set, so run_shards.py uses CPUs / N)")
    ap.add_argument("--keep", action="store_true", help="keep the shards of every count (default: delete them once compared)")
    args, passthrough = ap.parse_known_args(argv)
    if any(n < 1 for n in args.workers) or len(set(args.workers)) != len(args.workers):
        sys.exit("time_writers: --workers takes different whole numbers >= 1")
    if args.threads is not None and args.threads < 1:
        sys.exit("time_writers: --threads must be a whole number >= 1")
    for flag in ("--out", "--no-verify", "--in-process"):
        if flag in passthrough:
            sys.exit(f"time_writers: {flag} is set by this script")
    usable, total = cpus()
    print(f"CPUs this process may use: {'n/a' if usable is None else usable}; the machine's: {total}; {THREADS}: "
          f"{args.threads if args.threads is not None else os.environ.get(THREADS, 'not set (run_shards.py uses CPUs / workers)')}")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for n in args.workers:
        row = time_one(n, args, passthrough, args.work_dir, args.keep)
        print(f"workers {n}: {row['wall_seconds']} s, {row['tokens']} tokens, exit {row['exit_code']}", flush=True)
        rows.append(row)
    same = len({r["files_sha256"] for r in rows}) == 1 and len({r["tokens"] for r in rows}) == 1
    failed = [r["workers"] for r in rows if r["exit_code"] != 0 or r["tokens"] == 0]
    print(render(rows))
    if all(r["exit_code"] != 0 or r["tokens"] == 0 for r in rows):
        print("shards for every count: no shards to compare (no count wrote tokens)")
    else:
        print("shards for every count: " + ("identical" if same else "DIFFERENT"))
    print("This is a measurement on this machine and these packs; a 'workers' value in a job request is to be taken from it.")
    if failed:
        print(f"time_writers: run_shards.py failed or wrote no tokens with workers {failed}", file=sys.stderr)
    (args.work_dir / "timing.json").write_text(json.dumps({"cpus_usable": usable, "cpus_total": total, "identical_shards": same,
                                                           "rows": rows}, indent=2) + "\n", encoding="utf-8")
    return 0 if same and not failed else 1


if __name__ == "__main__":
    sys.exit(main())
