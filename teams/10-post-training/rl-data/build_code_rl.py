"""Turn two public Python code sets into RL task records (JSONL), in the style of build_hub_tasks.py.

    python build_code_rl.py --source acecode --input <parquet with id, source, question, test_cases> --out out/acecode_tasks.jsonl [--report r.json]
    python build_code_rl.py --source leetcode --input LeetCodeDataset-train.jsonl --out out/leetcode_tasks.jsonl [--report r.json]

Sources and Hub licence tags: TIGER-Lab/AceCode-87K (mit), newfacade/LeetCodeDataset (apache-2.0). Nothing here runs code.
Two new task kinds, both for Python function tasks that a verifier checks by running Python:
  pyfunc_asserts   AceCode: `statement` and `tests`, a list of `assert ...` lines (at least --min-tests, default 3; at most --max-tests, default 20).
  pyfunc_check     LeetCode: `statement`, `starter_code`, `entry_point`, `test` (a `check(candidate)` function) and `prelude` (the imports and the
                   ListNode and TreeNode helpers the dataset puts before the code); also `difficulty` and `tags`. pyfunc_check.py scores both kinds.
Train files only (the LeetCodeDataset test file is a time-split evaluation set and is never read). No overlap check is run here.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Iterable, Iterator

SOURCES = {
    "acecode": {"dataset": "TIGER-Lab/AceCode-87K", "licence": "mit", "licence_table_set": "rl-code-acecode-87k-tasks",
                "generator": "GPT-4o-mini (closed) rewrote the questions; the test cases are as released"},
    "leetcode": {"dataset": "newfacade/LeetCodeDataset", "licence": "apache-2.0", "licence_table_set": "rl-code-leetcodedataset-tasks",
                 "generator": "LeetCode problems; test inputs written by an unnamed LLM, outputs from human canonical solutions (arXiv 2504.14655)"},
}


def acecode_task(row: dict, i: int, max_tests: int, min_tests: int) -> dict:
    meta = SOURCES["acecode"]
    q, tests = row.get("question"), row.get("test_cases")
    if isinstance(tests, str):
        try:
            tests = json.loads(tests)
        except ValueError:
            raise ValueError("test_cases is not a list") from None
    if not isinstance(q, str) or not q.strip():
        raise ValueError("empty question")
    if not isinstance(tests, list) or not all(isinstance(t, str) and t.strip() for t in tests):
        raise ValueError("test_cases is not a list of strings")
    if len(tests) < min_tests:
        raise ValueError(f"fewer than {min_tests} tests")
    rid = row.get("id") or str(i)
    return {"id": f"acecode-{rid}", "kind": "pyfunc_asserts", "statement": q.strip(), "tests": tests[:max_tests], "time_limit_s": 4,
            "origin": row.get("source"), "source": f"{meta['dataset']} ({rid})", "licence": meta["licence"], "generator": meta["generator"],
            "licence_table_set": meta["licence_table_set"]}


def leetcode_task(row: dict, i: int, max_tests: int, min_tests: int) -> dict:
    meta = SOURCES["leetcode"]
    q, test, entry, starter = row.get("problem_description"), row.get("test"), row.get("entry_point"), row.get("starter_code")
    if not isinstance(q, str) or not q.strip():
        raise ValueError("empty problem_description")
    if not isinstance(test, str) or "def check" not in test:
        raise ValueError("no check function")
    if not isinstance(entry, str) or not entry.strip() or not isinstance(starter, str) or not starter.strip():
        raise ValueError("no entry point or starter code")
    tid = row.get("task_id") or str(i)
    prompt = row.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("no prelude in the prompt")
    prelude = prompt  # the dataset's `prompt` is only the imports and the ListNode and TreeNode helpers the check function relies on
    return {"id": f"leetcode-{tid}", "kind": "pyfunc_check", "statement": q.strip(), "starter_code": starter, "entry_point": entry, "test": test,
            "prelude": prelude,
            "time_limit_s": 6, "difficulty": row.get("difficulty"), "tags": row.get("tags") or [], "source": f"{meta['dataset']} ({tid})",
            "licence": meta["licence"], "generator": meta["generator"], "licence_table_set": meta["licence_table_set"]}


def build(source: str, rows: Iterable[dict], max_tests: int = 20, min_tests: int = 3) -> tuple[list[dict], dict]:
    fn = acecode_task if source == "acecode" else leetcode_task
    out, skipped, ids, n = [], Counter(), set(), 0
    for i, row in enumerate(rows):
        n += 1
        try:
            rec = fn(row, i, max_tests, min_tests)
        except ValueError as exc:
            skipped[str(exc)] += 1
            continue
        if rec["id"] in ids:
            skipped["duplicate task id"] += 1
            continue
        ids.add(rec["id"])
        out.append(rec)
    return out, {"source": SOURCES[source]["dataset"], "rows_read": n, "kept": len(out), "skipped": dict(sorted(skipped.items()))}


def read_rows(path: Path) -> Iterator[dict]:
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq  # noqa: PLC0415

        for batch in pq.ParquetFile(path).iter_batches(batch_size=20_000):
            yield from batch.to_pylist()
    else:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, choices=sorted(SOURCES))
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--report", type=Path)
    ap.add_argument("--max-tests", type=int, default=20)
    ap.add_argument("--min-tests", type=int, default=3)
    a = ap.parse_args(argv)
    import acquired; ACQUIRED = acquired.inputs([a.input])  # POST-011: the input must be a file of the acquisition receipt
    tasks, report = build(a.source, read_rows(a.input), a.max_tests, a.min_tests)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for t in tasks:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    if a.report:
        a.report.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
