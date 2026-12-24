"""Turn three public math RL sets into math task records (JSONL), in the same shape as build_math.py and build_big_math.py.

    python build_math_rl.py --source dapo --input <dapo-math-17k.parquet> --out out/dapo_tasks.jsonl [--report report.json]
    python build_math_rl.py --source deepscaler --input <deepscaler.json> --out ...
    python build_math_rl.py --source acereason --input <math.jsonl> --out ...
    python build_math_rl.py --source stackoverflow --input <train.jsonl> --out ...   (nvidia/Nemotron-RL-math-stack_overflow, cc-by-sa-4.0)
    python build_math_rl.py --source rlvr_gsm --input <train parquet> --out ...      (allenai/RLVR-GSM, mit; the test file is not read)

Sources and Hub licence tags: BytedTsinghua-SIA/DAPO-Math-17k (apache-2.0), agentica-org/DeepScaleR-Preview-Dataset (mit),
nvidia/AceReason-Math (cc-by-4.0). Each has a problem and a closed-form answer. DAPO repeats every problem many times (the
card says 100) and wraps it in an instruction; the wrapper is removed and repeats are dropped. A repeat of an earlier problem
text is skipped in all three. Records: id "<source>-<row>", problem, answer, level (null), subject (null), difficulty (null),
origin, source, licence, generator, licence_table_set. No overlap check is run here.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Iterable, Iterator

SOURCES = {
    "dapo": {"dataset": "BytedTsinghua-SIA/DAPO-Math-17k", "licence": "apache-2.0", "licence_table_set": "rl-math-dapo-17k-tasks",
             "generator": "unnamed LLM rewrote competition questions so the answer is an integer (per the card)"},
    "deepscaler": {"dataset": "agentica-org/DeepScaleR-Preview-Dataset", "licence": "mit", "licence_table_set": "rl-math-deepscaler-tasks",
                   "generator": "none for problems and answers (AIME, AMC, Omni-MATH, Still); solutions are not used"},
    "stackoverflow": {"dataset": "nvidia/Nemotron-RL-math-stack_overflow", "licence": "cc-by-sa-4.0", "licence_table_set": "rl-math-stack-overflow-tasks",
                      "generator": "not named on the card (method said to be similar to OpenMathReasoning, which uses Qwen2.5-32B-Instruct)"},
    "rlvr_gsm": {"dataset": "allenai/RLVR-GSM", "licence": "mit", "licence_table_set": "rl-math-rlvr-gsm-tasks",
                 "generator": "none (GSM8k problems and answers, reformatted)"},
    "acereason": {"dataset": "nvidia/AceReason-Math", "licence": "cc-by-4.0", "licence_table_set": "rl-math-acereason-math-tasks",
                  "generator": "none named; problems and answers from NuminaMath-1.5 and DeepScaleR-Preview"},
}
_DAPO_HEAD = ("Solve the following math problem step by step. The last line of your response should be of the form Answer: "
              "$Answer (without quotes) where $Answer is the answer to the problem.\n\n")
_DAPO_TAIL = '\n\nRemember to put your answer on its own line after "Answer:".'


def _pull(source: str, row: dict) -> tuple[str | None, str | None]:
    if source == "dapo":
        prompt = row.get("prompt")
        text = prompt[0].get("content") if isinstance(prompt, list) and prompt and isinstance(prompt[0], dict) else None
        if isinstance(text, str):
            if text.startswith(_DAPO_HEAD):
                text = text[len(_DAPO_HEAD):]
            if text.endswith(_DAPO_TAIL):
                text = text[: -len(_DAPO_TAIL)]
        gt = (row.get("reward_model") or {}).get("ground_truth")
        return text, None if gt is None else str(gt)
    if source == "stackoverflow":
        a = row.get("expected_answer")
        return row.get("question"), None if a is None else str(a)
    if source == "rlvr_gsm":
        msgs = row.get("messages")
        text = msgs[0].get("content") if isinstance(msgs, list) and msgs and isinstance(msgs[0], dict) else None
        if isinstance(text, str):
            text = text.rsplit("Question:", 1)[-1].strip() if "Question:" in text else None  # the prompt is an 8-shot block; the last Question is the task
            if text and text.endswith("Answer:"):
                text = text[: -len("Answer:")].strip()
        gt = row.get("ground_truth")
        return text, None if gt is None else str(gt)
    a = row.get("answer")
    return row.get("problem"), None if a is None else str(a)


def math_rl_rows(source: str, rows: Iterable[dict]) -> tuple[list[dict], dict]:
    meta = SOURCES[source]
    out, skipped, seen, n = [], Counter(), set(), 0
    for i, r in enumerate(rows):
        n += 1
        q, a = _pull(source, r)
        if not isinstance(q, str) or not q.strip() or a is None or not a.strip():
            skipped["empty problem or answer"] += 1
            continue
        key = q.strip()
        if key in seen:
            skipped["repeat of an earlier problem"] += 1
            continue
        seen.add(key)
        out.append({"id": f"{source}-{i}", "kind": "math", "problem": key, "answer": a.strip(), "level": None, "subject": None,
                    "difficulty": None, "origin": source, "source": f"{meta['dataset']} (train)", "licence": meta["licence"],
                    "generator": meta["generator"], "licence_table_set": meta["licence_table_set"]})
    return out, {"source": meta["dataset"], "rows_read": n, "kept": len(out), "skipped": dict(skipped)}


def read_rows(source: str, path: Path) -> Iterator[dict]:
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq  # noqa: PLC0415

        for batch in pq.ParquetFile(path).iter_batches(batch_size=50_000):
            yield from batch.to_pylist()
    elif path.suffix == ".json":
        yield from json.loads(path.read_text(encoding="utf-8"))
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
    a = ap.parse_args(argv)
    import acquired; ACQUIRED = acquired.inputs([a.input])  # POST-011: the input must be a file of the acquisition receipt
    tasks, report = math_rl_rows(a.source, read_rows(a.source, a.input))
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
