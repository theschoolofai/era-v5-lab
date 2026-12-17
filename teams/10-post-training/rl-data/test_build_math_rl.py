"""Tests for build_math_rl (made-up rows; no data is read)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_math_rl as b  # noqa: E402


def _dapo(problem: str, gt: str) -> dict:
    return {"prompt": [{"role": "user", "content": b._DAPO_HEAD + problem + b._DAPO_TAIL}], "reward_model": {"ground_truth": gt}}


def test_dapo_wrapper_is_removed_and_repeats_dropped():
    out, rep = b.math_rl_rows("dapo", [_dapo("1+1?", "2"), _dapo("1+1?", "2"), _dapo("2+2?", "4")])
    assert [t["problem"] for t in out] == ["1+1?", "2+2?"] and out[0]["answer"] == "2"
    assert rep["skipped"] == {"repeat of an earlier problem": 1} and rep["rows_read"] == 3


def test_problem_answer_sources_and_empty_rows():
    rows = [{"problem": "p", "answer": "1", "solution": "x"}, {"problem": "q", "answer": " "}, {"problem": "", "answer": "2"}]
    for src in ("deepscaler", "acereason"):
        out, rep = b.math_rl_rows(src, rows)
        assert len(out) == 1 and out[0]["id"] == f"{src}-0" and "solution" not in out[0]
        assert rep["skipped"] == {"empty problem or answer": 2}
    assert out[0]["licence_table_set"] == "rl-math-acereason-math-tasks"


def test_stackoverflow_and_rlvr_gsm_shapes():
    out, _ = b.math_rl_rows("stackoverflow", [{"question": "q?", "expected_answer": "5"}])
    assert out[0]["problem"] == "q?" and out[0]["answer"] == "5" and out[0]["licence_table_set"] == "rl-math-stack-overflow-tasks"
    shots = "Question: a?\nAnswer: so 1.\n\nQuestion: How many apples?\nAnswer:"
    out, rep = b.math_rl_rows("rlvr_gsm", [{"messages": [{"role": "user", "content": shots}], "ground_truth": "7", "dataset": "gsm8k"}, {"messages": [], "ground_truth": "1"}])
    assert out[0]["problem"] == "How many apples?" and out[0]["answer"] == "7" and rep["skipped"] == {"empty problem or answer": 1}
