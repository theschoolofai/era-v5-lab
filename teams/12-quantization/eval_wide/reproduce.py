#!/usr/bin/env python3
"""Compare a rerun's per-item files with the committed ones, format by format, and write the reproduction record.

    python reproduce.py --this <kaggle output>/eval_mini_out/runs_<formats>_full \
        --committed results/raw/<model> --formats bf16,Q8_0 --what "<one line>" --out <file>.json

(to rebuild a committed record, pass the `what` string it already has)

For each format, and each task file in either folder, it counts the rows of each file and the rows whose whole content
(task, doc_id, filter, metric) is the same on both sides, keyed by (doc_id, filter), and records the sha256 of both
files. When the two sha256 agree, the committed file is the rerun's file byte for byte, so anyone can check the
committed side against the record without the rerun's (private) Kaggle output. To rebuild a committed record byte for
byte, pass its own `what` string. Exit code 1 if any row differs, is missing on either side, or is duplicated, or if a
task file is on one side only.
"""
from __future__ import annotations

import argparse, hashlib, json, sys
from pathlib import Path

# paired.py's PRIMARY order, then any other task in name order
ORDER = ["mmlu", "arc_challenge", *(f"milu_{x}" for x in ("Kannada", "Hindi", "Telugu", "Tamil", "Bengali")),
         *(f"belebele_{x}" for x in ("kan_Knda", "hin_Deva", "tel_Telu", "tam_Taml", "ben_Beng"))]
SUFFIX = ".samples.jsonl"


def rows(path: Path) -> tuple[dict[tuple, dict], int, int]:
    """(rows keyed by (doc_id, filter), number of lines, number of duplicated keys)."""
    out, n, dup = {}, 0, 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            key = (r["doc_id"], r.get("filter"))
            n += 1
            dup += key in out
            out[key] = r
    return out, n, dup


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(this_dir: Path, committed_dir: Path, formats: list[str]) -> list[dict]:
    if not formats:
        raise SystemExit("no format given")
    out = []
    for fmt in formats:
        a, b = this_dir / fmt, committed_dir / fmt
        ta = {p.name[: -len(SUFFIX)] for p in a.glob(f"*{SUFFIX}")}
        tb = {p.name[: -len(SUFFIX)] for p in b.glob(f"*{SUFFIX}")}
        if not ta & tb:
            raise SystemExit(f"no task file in both {a} and {b}")
        for task in [t for t in ORDER if t in ta | tb] + sorted((ta | tb) - set(ORDER)):
            fa, fb = a / f"{task}{SUFFIX}", b / f"{task}{SUFFIX}"
            ra, na, da = rows(fa) if fa.exists() else ({}, 0, 0)
            rb, nb, db = rows(fb) if fb.exists() else ({}, 0, 0)
            row = {"format": fmt, "task": task, "items_this_run": na, "items_committed": nb,
                   "identical": sum(1 for k, v in ra.items() if rb.get(k) == v),
                   "sha256_this_run": sha256(fa) if fa.exists() else None,
                   "sha256_committed": sha256(fb) if fb.exists() else None}
            row["same_bytes"] = row["sha256_this_run"] is not None and row["sha256_this_run"] == row["sha256_committed"]
            if da or db:
                row["duplicated_keys"] = da + db
            out.append(row)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--this", type=Path, required=True, help="the rerun's folder, with one sub-folder per format")
    ap.add_argument("--committed", type=Path, required=True, help="results/raw/<model>")
    ap.add_argument("--formats", required=True, help="comma-separated, e.g. bf16,Q6_K")
    ap.add_argument("--what", required=True, help="one line: which run against which committed files")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    res = compare(args.this, args.committed, [f for f in args.formats.split(",") if f])
    text = json.dumps({"what": args.what, "rows": res}, indent=1)
    print(text)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    bad = [r for r in res if r.get("duplicated_keys") or not (r["items_this_run"] == r["items_committed"] == r["identical"])]
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
