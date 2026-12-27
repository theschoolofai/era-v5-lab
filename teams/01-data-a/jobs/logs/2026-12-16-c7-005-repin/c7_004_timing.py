"""DA-C7-004 alone, main's cleaner against this PR's, on the same sci-finepdfs documents: 5 runs each, alternating, after a warm-up.
Prints counts and times only.

    python3 -I -B c7_004_timing.py MAIN_CLEAN_PY teams/01-data-a/spec_v1_5/clean.py "$DIAG" "$PART1" "$HELDOUT"
"""
import hashlib
import importlib.util
import statistics
import sys
import time

import pyarrow.parquet as pq


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    paths, files = {"main": sys.argv[1], "this PR": sys.argv[2]}, sys.argv[3:]
    rules = {k: load(p, "clean_" + k.replace(" ", "_"))._sci_c7_004() for k, p in paths.items()}
    for k, p in paths.items():
        print(f"{k}: clean.py SHA-256 {hashlib.sha256(open(p, 'rb').read()).hexdigest()}")
    docs = []
    for f in files:
        names = pq.read_schema(f).names
        docs += pq.read_table(f, columns=[c for c in ("doc_id", "pack_id", "lang_label", "url", "text") if c in names]).to_pylist()
    for d in docs:
        d.setdefault("pack_id", "sci-finepdfs")
        d.setdefault("lang_label", "en")
        d.setdefault("url", "")
    outs = {k: [r(d) for d in docs] for k, r in rules.items()}          # also the warm-up
    changed = sum(1 for a, b in zip(outs["main"], outs["this PR"]) if a != b)
    times = {k: [] for k in rules}
    for _ in range(5):
        for k, r in rules.items():
            t0 = time.perf_counter()
            for d in docs:
                r(d)
            times[k].append(time.perf_counter() - t0)
    print(f"DA-C7-004 alone on {len(docs)} documents; results that differ between the two: {changed}")
    for k, t in times.items():
        print(f"  {k}: median {statistics.median(t):.3f} s; runs {', '.join(f'{x:.3f}' for x in t)}")


if __name__ == "__main__":
    main()
