"""Time audit_replay.raw_parts (find and hash the raw parts of every sampled part) apart from the replay.

    python -I teams/01-data-a/jobs/logs/2026-12-16-audit-replay-raw-parts/time_raw_parts.py --job <clean job folder> \\
        --input-root <raw parts folder>      (from the repository root)

Prints the parts found, the MiB hashed and the seconds taken. Writes nothing.
"""
import argparse
import importlib.util
import time
from pathlib import Path

DATA_A = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location('audit_replay', DATA_A / 'audit' / 'audit_replay.py')
ar = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ar)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', type=Path, required=True)
    parser.add_argument('--input-root', type=Path, required=True)
    args = parser.parse_args()
    job_dir = args.job.resolve()
    found = ar.examples(job_dir, set())
    parts = [part for pack in sorted(found) for part in found[pack]]
    started = time.perf_counter()
    files = ar.raw_parts(job_dir, args.input_root.resolve(), parts)
    seconds = time.perf_counter() - started
    size = sum(f.stat().st_size for f in files.values())
    print(f'raw_parts: {len(files)} parts, {size / 2**20:.1f} MiB hashed, {seconds:.2f} s')


if __name__ == '__main__':
    main()
