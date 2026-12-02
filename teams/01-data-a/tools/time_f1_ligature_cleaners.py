"""Time the full clean() of two or three cleaners on the same documents, one process, alternating order (TSAI's speed rule).

For #1049 (TSAI re-check, 2 Dec 2026, point 4). Reads every document of the 500-document pack files once (reading is not
timed), then for each round runs each cleaner over all documents, starting with a different one each round. Reports the
best and the median seconds per cleaner and documents per second per core (one process is one core), the ratio to the
baseline, and how many documents each cleaner returns differently from the baseline. Also times the shared F1 alone
(`f1()`) on the packs that run it. Writes seconds and counts only, never text.

  python -I time_f1_ligature_cleaners.py --cleaner baseline=B.py --cleaner candidate=C.py [--cleaner previous=P.py] \
      --packs DIR --rounds 7 --out timing.json

Run on a quiet machine: another job changes the seconds.
"""
import argparse
import hashlib
import importlib.util
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq

F1_PACKS = ("math-", "sci-", "code-", "ind-", "cadj-commits")


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def seconds(fn, docs):
    errors, started = 0, time.perf_counter()
    for doc in docs:
        try:
            fn(doc)
        except Exception:
            errors += 1
    return time.perf_counter() - started, errors


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cleaner", action="append", required=True, metavar="NAME=PATH",
                    help="the first one is the baseline")
    ap.add_argument("--packs", type=Path, required=True, help="folder of <pack>.parquet files (500 documents each)")
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    paths = dict(item.split("=", 1) for item in args.cleaner)
    names = list(paths)
    cleaners = {name: load(path, "timed_" + name) for name, path in paths.items()}
    docs = []
    for path in sorted(args.packs.glob("*.parquet")):
        docs += [dict(d, pack_id=path.stem) for d in pq.read_table(path, columns=["doc_id", "text", "url", "lang_label"]).to_pylist()]
    f1_docs = [d for d in docs if d["pack_id"].startswith(F1_PACKS)]
    base = cleaners[names[0]]
    differs = {name: sum(cleaners[name].clean(d) != base.clean(d) for d in docs) for name in names[1:]}
    report = dict(python=sys.version.split()[0], machine=platform.machine(), platform=platform.platform(),
                  cleaners={n: hashlib.sha256(Path(p).read_bytes()).hexdigest() for n, p in paths.items()},
                  rounds=args.rounds, documents=len(docs), documents_that_run_the_shared_f1=len(f1_docs),
                  results_different_from_baseline=differs, timing={})
    for label, fn, subset in (("clean", "clean", docs), ("shared_f1", "f1", f1_docs)):
        times, errors = {n: [] for n in names}, {n: 0 for n in names}
        for r in range(args.rounds):
            order = names[r % len(names):] + names[:r % len(names)]
            for name in order:
                t, e = seconds(getattr(cleaners[name], fn), subset)
                times[name].append(t)
                errors[name] += e
        row = {name: dict(best_s=round(min(v), 3), median_s=round(statistics.median(v), 3),
                          docs_per_s_per_core_best=round(len(subset) / min(v)), errors=errors[name],
                          runs_s=[round(x, 3) for x in v],
                          over_baseline_best=round(min(v) / min(times[names[0]]), 3),
                          over_baseline_median=round(statistics.median(v) / statistics.median(times[names[0]]), 3))
               for name, v in times.items()}
        report["timing"][label] = dict(documents=len(subset), cleaners=row)
        print(label, {n: (row[n]["best_s"], row[n]["median_s"]) for n in names}, flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
