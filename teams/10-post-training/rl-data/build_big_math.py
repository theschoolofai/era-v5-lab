"""Turn Big-Math-RL-Verified into math task records (JSONL), in the same shape as build_math.py.

    python build_big_math.py --parquet <data/train-00000-of-00001.parquet> --out out/big_math_tasks.jsonl [--report report.json]

Source: SynthLabsAI/Big-Math-RL-Verified (Hub licence tag apache-2.0). The set has a problem and a closed-form
answer, no worked solution, so it is a reward-checked task set and not an SFT set. The problems come from other
sets (Orca-Math, cn_k12, olympiads, MATH, aops_forum, GSM8k, HARP, Omni-MATH, amc_aime and others); the card names
Llama-3.1 solve rates and the answers were checked by the authors.

Each record: id "big-math-<row>", problem, answer, level (null), subject (the first domain label), difficulty
(the Llama-3.1 8B solve rate, 0 to 1, lower is harder), origin (the source column), source, licence, generator,
licence_table_set. Rows with an empty problem or answer are skipped, as is a repeat of an earlier problem text.
Answers that carry a doubled backslash before a letter (for example \\\\frac) are turned into one backslash.
The row number is the row in the single data file, so ids stay stable for a pinned revision.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

META = {"dataset": "SynthLabsAI/Big-Math-RL-Verified", "licence": "apache-2.0",
        "generator": "none for the answers (checked by the dataset authors); solve rates from Llama-3.1 8B",
        "licence_table_set": "rl-math-big-math-verified"}
_DOUBLE = re.compile(r"\\\\(?=[A-Za-z])")


def clean_answer(answer: str) -> tuple[str, bool]:
    fixed = _DOUBLE.sub(lambda m: "\\", answer.strip())
    return fixed, fixed != answer.strip()


def big_math_rows(rows) -> tuple[list[dict], dict]:
    """Records and a report of rows read, kept and skipped with reasons."""
    out, skipped, seen, origin, fixed_n = [], Counter(), set(), Counter(), 0
    n = 0
    for i, r in enumerate(rows):
        n += 1
        q, a = r.get("problem"), r.get("answer")
        if not isinstance(q, str) or not q.strip() or a is None or not str(a).strip():
            skipped["empty problem or answer"] += 1
            continue
        if q in seen:
            skipped["repeat of an earlier problem"] += 1
            continue
        seen.add(q)
        ans, changed = clean_answer(str(a))
        fixed_n += changed
        domain = r.get("domain") or []
        rate = r.get("llama8b_solve_rate")
        out.append({"id": f"big-math-{i}", "kind": "math", "problem": q, "answer": ans, "level": None,
                    "subject": domain[0] if domain else None,
                    "difficulty": None if rate is None else float(rate), "origin": r.get("source"),
                    "source": f"{META['dataset']} (train)", "licence": META["licence"],
                    "generator": META["generator"], "licence_table_set": META["licence_table_set"]})
        origin[r.get("source")] += 1
    return out, {"rows_read": n, "kept": len(out), "skipped": dict(skipped), "answers_with_doubled_backslash_fixed": fixed_n,
                 "kept_by_origin": dict(origin.most_common()), "no_solve_rate": sum(1 for t in out if t["difficulty"] is None)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parquet", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--report", type=Path)
    args = ap.parse_args(argv)
    import acquired; ACQUIRED = acquired.inputs([args.parquet])  # POST-011: the input must be a file of the acquisition receipt
    import pyarrow.parquet as pq  # noqa: PLC0415

    cols = ["problem", "answer", "source", "domain", "llama8b_solve_rate"]

    def rows():
        for batch in pq.ParquetFile(args.parquet).iter_batches(columns=cols):
            yield from batch.to_pylist()

    tasks, report = big_math_rows(rows())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for t in tasks:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    report["out"] = str(args.out)
    if args.report:
        args.report.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "kept_by_origin"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
