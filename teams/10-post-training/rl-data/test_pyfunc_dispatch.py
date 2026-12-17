"""Tests for pyfunc_asserts and pyfunc_check dispatch in survey.py and score_worker.py."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import pyfunc_check  # noqa: E402
import survey  # noqa: E402

ASSERT_TASK = {
    "id": "acecode-1",
    "kind": "pyfunc_asserts",
    "statement": "Write add(a, b) returning a + b.",
    "tests": ["assert add(1, 2) == 3", "assert add(-1, 1) == 0", "assert add(0, 0) == 0"],
    "time_limit_s": 3,
}
CHECK_TASK = {
    "id": "leetcode-1",
    "kind": "pyfunc_check",
    "statement": "Implement Solution.add(a, b).",
    "starter_code": "class Solution:\n    def add(self, a: int, b: int) -> int:\n        pass\n",
    "entry_point": "Solution().add",
    "prelude": "from typing import *\n",
    "test": "def check(candidate):\n    assert candidate(1, 2) == 3\n    assert candidate(5, 5) == 10",
    "time_limit_s": 3,
}
STDIO_TASK = {
    "id": "stdio-1",
    "kind": "stdio",
    "statement": "Read two ints and print their sum.",
    "tests": [{"input": "2 3\n", "output": "5\n"}],
    "time_limit_s": 2,
}


def fence(code: str) -> str:
    return "```python\n" + code + "\n```"


def test_survey_refuses_quarantined_kinds_by_default(tmp_path, capsys):
    called = []

    def fail_gen(texts, k):
        called.append(True)
        return []

    for task in (ASSERT_TASK, CHECK_TASK):
        with pytest.raises(pyfunc_check.QuarantinedKindError):
            survey.run_survey([task], ["p1"], fail_gen, k=1, workers=1, pool="thread")
    assert not called

    f = tmp_path / "ace.jsonl"
    f.write_text(json.dumps(ASSERT_TASK) + "\n", encoding="utf-8")
    rc = survey.main(["--tasks", str(f), "--model", "unused", "--no-instruction", "--out", str(tmp_path / "o.json")])
    assert rc == 2
    assert "quarantined" in capsys.readouterr().err


def test_survey_preflight_and_score_one_propagate_dependency_error(monkeypatch, tmp_path, capsys):
    missing_task = {**CHECK_TASK, "id": "leetcode-dep", "prelude": "import sortedcontainers\n"}
    called = []

    def fail_gen(texts, k):
        called.append(True)
        return []

    with pytest.raises(pyfunc_check.DependencyError, match="sortedcontainers"):
        survey.run_survey([missing_task], ["p1"], fail_gen, k=1, workers=1, pool="thread", allow_quarantined=True)
    assert not called

    f = tmp_path / "dep.jsonl"
    f.write_text(json.dumps(missing_task) + "\n", encoding="utf-8")
    rc = survey.main([
        "--tasks", str(f), "--model", "unused", "--no-instruction", "--allow-quarantined",
        "--out", str(tmp_path / "o.json"),
    ])
    assert rc == 2
    assert "sortedcontainers" in capsys.readouterr().err

    monkeypatch.setattr(pyfunc_check, "score", lambda t, c: (_ for _ in ()).throw(pyfunc_check.DependencyError(["sortedcontainers"])))
    monkeypatch.setitem(survey.SCORERS, "pyfunc_check", pyfunc_check.score)
    with pytest.raises(pyfunc_check.DependencyError, match="sortedcontainers"):
        survey.score_one(("pyfunc_check", missing_task, fence("class Solution:\n    pass")))


def test_survey_scores_pyfunc_asserts_and_pyfunc_check(monkeypatch):
    monkeypatch.setattr(pyfunc_check, "RUNNER_KIND", "local_unisolated")
    tasks = [ASSERT_TASK, CHECK_TASK]
    good_assert = fence("def add(a, b):\n    return a + b")
    bad_assert = fence("def add(a, b):\n    return 0")
    good_check = fence("class Solution:\n    def add(self, a: int, b: int) -> int:\n        return a + b")
    bad_check = fence("class Solution:\n    def add(self, a: int, b: int) -> int:\n        return 0")

    def fake_gen(texts, k):
        assert len(texts) == 2 and k == 2
        return [
            [(good_assert, 12, False), (bad_assert, 10, False)],
            [(good_check, 16, False), (bad_check, 14, False)],
        ]

    rows, _ = survey.run_survey(tasks, ["p1", "p2"], fake_gen, k=2, workers=1, pool="thread", allow_quarantined=True)
    assert rows[0]["kind"] == "pyfunc_asserts"
    assert rows[0]["solved"] == 1 and rows[0]["decision"] == "keep"
    assert rows[0]["reasons"].get("all tests passed") == 1
    assert rows[1]["kind"] == "pyfunc_check"
    assert rows[1]["solved"] == 1 and rows[1]["decision"] == "keep"
    assert rows[1]["reasons"].get("all tests passed") == 1


def test_survey_render_and_cli_instructions_for_pyfunc_kinds(tmp_path):
    tmpl_asserts = "Solve:\n{problem}\n"
    tmpl_check = "Problem:\n{problem}\nStarter:\n{starter_code}\n"
    rendered_a = survey.render(ASSERT_TASK, {"pyfunc_asserts": tmpl_asserts})
    assert "Write add(a, b)" in rendered_a
    rendered_c = survey.render(CHECK_TASK, {"pyfunc_check": tmpl_check})
    assert "Implement Solution.add" in rendered_c and "class Solution:" in rendered_c

    f = tmp_path / "ace.jsonl"
    f.write_text(json.dumps(ASSERT_TASK) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        survey.main(["--tasks", str(f), "--model", "unused", "--allow-quarantined", "--out", str(tmp_path / "o.json")])


def test_survey_refuses_unknown_task_kind(tmp_path):
    bad = {"id": "u1", "kind": "unknown_kind", "statement": "x"}
    with pytest.raises(ValueError, match="unknown task kind"):
        survey.score_one(("unknown_kind", bad, "x"))
    f = tmp_path / "bad.jsonl"
    f.write_text(json.dumps(bad) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        survey.main(["--tasks", str(f), "--model", "unused", "--no-instruction", "--out", str(tmp_path / "o.json")])


def test_score_worker_refuses_quarantined_by_default_and_scores_with_opt_in():
    env = {**os.environ, "G10_STDIO_RUNNER": "local_unisolated", "G10_PYFUNC_RUNNER": "local_unisolated"}
    requests = [
        {"task": STDIO_TASK, "text": fence("a, b = map(int, input().split())\nprint(a + b)")},
        {"task": ASSERT_TASK, "text": fence("def add(a, b):\n    return a + b")},
        {"task": ASSERT_TASK, "text": fence("def add(a, b):\n    return 999")},
        {"task": CHECK_TASK, "text": fence("class Solution:\n    def add(self, a: int, b: int) -> int:\n        return a + b")},
        {"task": CHECK_TASK, "text": fence("class Solution:\n    def add(self, a: int, b: int) -> int:\n        return -1")},
    ]
    payload = "".join(json.dumps(r) + "\n" for r in requests)

    # Default (without --allow-quarantined): stdio succeeds; pyfunc kinds fail closed with QuarantinedKindError.
    proc_default = subprocess.run(
        [sys.executable, str(HERE / "score_worker.py"), "61000", "100"],
        input=payload,
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
        check=True,
    )
    replies_default = [json.loads(line) for line in proc_default.stdout.splitlines() if line.strip()]
    assert len(replies_default) == 5
    assert replies_default[0]["reward"] == 1
    assert all("QuarantinedKindError" in r.get("worker_error", "") for r in replies_default[1:])

    # Explicit opt-in (--allow-quarantined): dispatches stdio, pyfunc_asserts, and pyfunc_check end-to-end.
    proc = subprocess.run(
        [sys.executable, str(HERE / "score_worker.py"), "61000", "100", "--allow-quarantined"],
        input=payload,
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
        check=True,
    )
    replies = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    assert len(replies) == 5
    assert all("worker_error" not in r for r in replies), f"unexpected worker_error: {replies}"
    assert [r["reward"] for r in replies] == [1, 1, 0, 1, 0]
    assert replies[1]["passed"] == 3 and replies[1]["total"] == 3
    assert replies[3]["passed"] == 1 and replies[3]["total"] == 1
