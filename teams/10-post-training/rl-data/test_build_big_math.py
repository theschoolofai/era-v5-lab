"""Tests for build_big_math (made-up rows; no data is read)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_big_math  # noqa: E402


def test_records_have_the_math_shape_and_difficulty():
    rows = [{"problem": "1+1?", "answer": "2", "source": "gsm8k", "domain": ["Mathematics -> Arithmetic"], "llama8b_solve_rate": 0.5}]
    out, rep = build_big_math.big_math_rows(rows)
    t = out[0]
    assert t["id"] == "big-math-0" and t["kind"] == "math" and t["answer"] == "2"
    assert t["difficulty"] == 0.5 and t["origin"] == "gsm8k" and t["subject"] == "Mathematics -> Arithmetic"
    assert t["licence_table_set"] == "rl-math-big-math-verified" and rep["kept"] == 1


def test_skips_are_counted_with_reasons():
    rows = [{"problem": " ", "answer": "1"}, {"problem": "q", "answer": ""}, {"problem": "q", "answer": "1"},
            {"problem": "q", "answer": "2"}, {"problem": "r", "answer": "3", "llama8b_solve_rate": None}]
    out, rep = build_big_math.big_math_rows(rows)
    assert [t["id"] for t in out] == ["big-math-2", "big-math-4"]
    assert rep["skipped"] == {"empty problem or answer": 2, "repeat of an earlier problem": 1}
    assert rep["rows_read"] == 5 and rep["no_solve_rate"] == 2


def test_doubled_backslash_is_collapsed_only_before_a_letter():
    assert build_big_math.clean_answer("\\\\frac{1}{2}") == ("\\frac{1}{2}", True)
    assert build_big_math.clean_answer("\\frac{1}{2}") == ("\\frac{1}{2}", False)
    assert build_big_math.clean_answer("a \\\\ b") == ("a \\\\ b", False)
