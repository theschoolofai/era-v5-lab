"""Tests for build_code_rl (made-up rows; no data is read)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_code_rl as b  # noqa: E402


def test_acecode_tests_are_capped_and_short_lists_skipped():
    rows = [{"id": "a", "source": "oss", "question": "q", "test_cases": [f"assert f({i}) == {i}" for i in range(30)]},
            {"id": "b", "question": "q", "test_cases": ["assert f(1) == 1"]},
            {"id": "c", "question": " ", "test_cases": ["assert 1"] * 3},
            {"id": "a", "question": "q", "test_cases": ["assert 1"] * 3}]
    out, rep = b.build("acecode", rows)
    assert [t["id"] for t in out] == ["acecode-a"] and len(out[0]["tests"]) == 20 and out[0]["kind"] == "pyfunc_asserts"
    assert rep["skipped"] == {"duplicate task id": 1, "empty question": 1, "fewer than 3 tests": 1}


def test_leetcode_record_and_bad_rows():
    row = {"task_id": "two-sum", "problem_description": "p", "starter_code": "class Solution: ...", "entry_point": "Solution().twoSum",
           "test": "def check(candidate):\n    assert candidate(1) == 1", "difficulty": "Easy", "tags": ["Array"],
           "prompt": "import math\n\n"}
    out, rep = b.build("leetcode", [row, {**row, "task_id": "x", "test": "pass"}, {**row, "task_id": "y", "entry_point": ""}])
    assert out[0]["prelude"] == "import math\n\n" and out[0]["id"] == "leetcode-two-sum" and out[0]["kind"] == "pyfunc_check" and out[0]["tags"] == ["Array"]
    assert rep["skipped"] == {"no check function": 1, "no entry point or starter code": 1}
