"""Can the mixture loader check its shards faster? Times Team 6's real read_shards (verify: full, no index cache) as it is
today, one shard after another, against the same read_shard calls side by side on several threads (or processes).

  python -I hash_threads.py --smoke                 # a few seconds: does it work on this machine?
  python -I hash_threads.py --out out/hash          # the measurement, about 5 minutes
  python -I hash_threads.py --no-disk --work /dev/shm --shards 200 --threads 8 16 32 64 --processes 32 64 --out out/hash-64
                                                    # a 64-vCPU machine: only from memory, the shards are never on the disk

Needs loader_startup.py in the same folder (it writes the synthetic shards), and torch, numpy and pyyaml.
Run from the repository root (Linux), or give --repo. No network, no GPU. The repository is not changed.

Measured: from memory (the CPU's limit; the median of --repeat runs) and from this machine's disk (one run each).
Checked: every side-by-side run returns the same shard list as today's code, and a damaged shard is still refused.
"""
import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import loader_startup as ls  # noqa: E402

GB = 1e9


def disk_read():
    for line in Path("/proc/self/io").read_text().splitlines():
        if line.startswith("read_bytes:"):
            return int(line.split()[1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true", help="tiny shards: only to see that it works")
    ap.add_argument("--repo", type=Path, default=Path.cwd())
    ap.add_argument("--out", type=Path, default=Path("out/hash"), help="results folder (must not hold results yet)")
    ap.add_argument("--work", type=Path, default=Path.home() / "v5bench", help="where the shards are written, then deleted")
    ap.add_argument("--shards", type=int, default=16, help="full shards of 0.27 GB; keep the total under half the RAM")
    ap.add_argument("--threads", type=int, nargs="+", default=[2, 4, 8])
    ap.add_argument("--processes", type=int, nargs="*", default=[], help="also with this many processes instead of threads")
    ap.add_argument("--no-disk", action="store_true", help="leave out the runs from the disk")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--target-tb", type=float, default=29.1, help="for the projection")
    a = ap.parse_args()
    a.repo, a.out, a.work = a.repo.resolve(), a.out.resolve(), a.work.resolve()
    sys.path.insert(0, str(a.repo / "teams" / "06-performance"))
    from dataio.mixture import shards as sh

    if (a.out / "results.json").exists():
        ap.error(f"{a.out}/results.json exists: give another --out")
    n, docs = (4, 2000) if a.smoke else (a.shards, ls.FULL_SHARD_TOKENS // 1000)
    size = n * (ls.HEADER_BYTES + 4 * docs * 1000)
    a.work.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(a.work).free < size + 2 * GB:
        ap.error(f"needs {(size + 2 * GB) / GB:.0f} GB free under {a.work}")
    if size > 0.5 * ls.mem_available():
        ap.error(f"{size / GB:.1f} GB of shards do not stay in this machine's memory: give fewer --shards")
    a.out.mkdir(parents=True, exist_ok=True)
    pins = dict(tokenizer_sha256=ls.TOKENIZER_SHA, eos_id=ls.EOS, verify="full", dictionary_sha256=ls.DICTIONARY_SHA)

    def today(folder):
        return sh.read_shards([folder], **pins)

    def side_by_side(pool_type, k):
        def run(folder):
            with pool_type(k) as pool:
                found = list(pool.map(partial(sh.read_shard, **pins), sh.find_manifests([folder])))
            return sorted(found, key=lambda s: s.shard_id)
        return run

    work, rows = Path(tempfile.mkdtemp(prefix="hash-threads-", dir=a.work)), []
    try:
        folder = work / "shards"
        print(f"writing {n} shards, {size / GB:.2f} GB ...", flush=True)
        ls.write_set(folder, n, docs, 1000)
        want = today(folder)                                        # also puts the files in memory
        modes = [("today", 1, today)] + [(f"{k} threads", k, side_by_side(ThreadPoolExecutor, k)) for k in a.threads]
        modes += [(f"{k} processes", k, side_by_side(ProcessPoolExecutor, k)) for k in a.processes]
        for source in ("memory",) if a.no_disk else ("memory", "disk"):
            for name, k, fn in modes:
                times, reads = [], []
                for _ in range(a.repeat if source == "memory" else 1):
                    if source == "disk":
                        ls.drop_from_memory(folder)
                    io, t = disk_read(), time.perf_counter()
                    got = fn(folder)
                    times.append(time.perf_counter() - t)
                    reads.append(disk_read() - io)
                    if got != want:
                        raise SystemExit(f"{name}: not the same shard list as today's code")
                s = statistics.median(times)
                rows.append({"source": source, "mode": name, "threads": k, "seconds": s, "all_seconds": times,
                             "bytes": size, "gb_per_s": size / s / GB, "disk_read_bytes": max(reads)})
                print(f"  from {source:<7}{name:<14}{s:8.2f} s {size / s / GB:6.2f} GB/s   (read from disk: "
                      f"{max(reads) / GB:.2f} GB)", flush=True)
        bad = sorted(folder.glob("*.bin"))[n // 2]
        with open(bad, "r+b") as f:
            f.seek(ls.HEADER_BYTES + 4000)                          # one id of the second document
            byte = f.read(1)
            f.seek(-1, 1)
            f.write(bytes([byte[0] ^ 1]))
        refused = []
        for name, _, fn in modes:
            try:
                fn(folder)
            except ValueError as e:
                refused.append("sha256 differs from payload_sha256" in str(e))
            else:
                refused.append(False)
    finally:
        shutil.rmtree(work, ignore_errors=True)

    commit = subprocess.run(["git", "-C", str(a.repo), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    text = ["# Checking the loader's shards on several threads", "",
            f"Commit `{commit}`, {os.cpu_count()} vCPU, {n} synthetic shards, {size / GB:.2f} GB, `verify: full`, no index cache."
            + (" SMOKE RUN: too small for conclusions." if a.smoke else ""), "",
            f"| Shards read from | How | Time | Rate | Against today | {a.target_tb:g} TB at this rate (a projection) |", "|---|---|---|---|---|---|"]
    for r in rows:
        base = next(x for x in rows if x["source"] == r["source"] and x["mode"] == "today")
        text.append(f"| {r['source']} | {r['mode']} | {r['seconds']:.2f} s | {r['gb_per_s']:.2f} GB/s | {base['seconds'] / r['seconds']:.1f}x "
                    f"| {ls.hours(a.target_tb * 1e12 / (r['gb_per_s'] * GB))} |")
    ok = all(refused)
    cold = [r["disk_read_bytes"] for r in rows if r["source"] == "disk"]
    text += ["", f"From memory: the median of {a.repeat} runs." + (f" From disk: one run, {min(cold) / GB:.2f} GB or more of the "
             f"{size / GB:.2f} GB came from the disk." if cold else " Not measured from disk."),
             "Every side-by-side run returned the same shard list as today's code.",
             f"A shard with one changed byte is refused in every mode: {'yes' if ok else 'NO'}.", ""]
    (a.out / "summary.md").write_text("\n".join(text), encoding="utf-8")
    (a.out / "results.json").write_text(json.dumps({"commit": commit, "cpus": os.cpu_count(), "damaged_refused": ok, "rows": rows}, indent=1))
    print("\n" + "\n".join(text) + f"\nresults in {a.out}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
