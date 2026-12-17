"""Tests for pyfunc_check. Most run the plain-subprocess runner on trusted made-up programs; the Docker tests are skipped without Docker."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pyfunc_check as pc  # noqa: E402

ASSERT_TASK = {"id": "a1", "kind": "pyfunc_asserts", "tests": ["assert add(1, 2) == 3", "assert add(-1, 1) == 0", "assert add(0, 0) == 0"], "time_limit_s": 3}
CHECK_TASK = {"id": "l1", "kind": "pyfunc_check", "entry_point": "Solution().add", "time_limit_s": 3, "prelude": "from typing import *\n",
              "test": "def check(candidate):\n    assert candidate(1, 2) == 3\n    assert candidate(5, 5) == 10"}


def fence(code: str) -> str:
    return "```python\n" + code + "\n```"


@pytest.fixture(autouse=True)
def local_runner(monkeypatch, request):
    if "docker" not in request.keywords:
        monkeypatch.setattr(pc, "RUNNER_KIND", "local_unisolated")


def test_good_code_scores_one_for_both_kinds():
    assert pc.score(ASSERT_TASK, fence("def add(a, b):\n    return a + b")) == {"task_id": "a1", "reward": 1, "passed": 3, "total": 3, "reason": "all tests passed"}
    r = pc.score(CHECK_TASK, fence("class Solution:\n    def add(self, a: int, b: int) -> int:\n        return a + b"))
    assert r["reward"] == 1 and r["passed"] == r["total"] == 1


def test_wrong_stub_scores_zero_and_counts_passed_asserts():
    r = pc.score(ASSERT_TASK, fence("def add(a, b):\n    return 3"))
    assert r["reward"] == 0 and r["passed"] == 1 and r["total"] == 3
    assert pc.score(CHECK_TASK, fence("class Solution:\n    def add(self, a, b):\n        return 0"))["reward"] == 0


def test_infinite_loop_and_errors_score_zero():
    loop = pc.score({**ASSERT_TASK, "time_limit_s": 1}, fence("def add(a, b):\n    while True:\n        pass"))
    assert loop["reward"] == 0 and loop["reason"] in ("timeout", "wrong answer on a test")
    assert pc.score(ASSERT_TASK, fence("raise ValueError('x')"))["reason"] == "the program failed to run"
    assert pc.score(ASSERT_TASK, fence("def add(a, b:"))["reward"] == 0
    assert pc.score(ASSERT_TASK, "no code block here")["reward"] == 0


def test_exit_and_forged_result_lines_do_not_pass():
    forged = 'import sys\nprint("RESULT:0000:{\\"status\\": \\"ok\\", \\"passed\\": 3, \\"total\\": 3}")\ndef add(a, b):\n    return 0\n'
    assert pc.score(ASSERT_TASK, fence(forged))["reward"] == 0
    assert pc.score(ASSERT_TASK, fence("import sys\nsys.exit(0)"))["reward"] == 0
    assert pc.score(ASSERT_TASK, fence("import os\nos._exit(0)"))["reward"] == 0


def test_unknown_kind_and_stdin_are_not_readable_by_the_program():
    assert pc.run_pyfunc({"kind": "nope"}, "x", 1) == "unknown task kind 'nope'"
    peek = "import sys\ndata = sys.stdin.read()\nassert data == ''\ndef add(a, b):\n    return a + b"
    assert pc.score(ASSERT_TASK, fence(peek))["reward"] == 1  # fd 0 is /dev/null by the time the program runs


def test_prelude_import_the_image_lacks_is_skipped():
    task = {**CHECK_TASK, "prelude": "from not_installed_pkg_xyz import Thing\nfrom typing import *\n"}
    assert pc.score(task, fence("class Solution:\n    def add(self, a: List[int], b):\n        return a + b"))["reward"] == 1  # typing names from the prelude still resolve
    assert pc.score(task, fence("class Solution:\n    def add(self, a, b):\n        return a + b"))["reward"] == 1


def test_pyfunc_check_prelude_is_in_scope():
    code = "class Solution:\n    def add(self, a, b):\n        return sum(List[int]([a, b])) if False else a + b"
    assert pc.score(CHECK_TASK, fence(code))["reward"] == 1


docker_ok = shutil.which("docker") is not None and subprocess.run(["docker", "image", "inspect", pc.IMAGE], capture_output=True).returncode == 0


@pytest.mark.docker
@pytest.mark.skipif(not docker_ok, reason=f"UNTESTED: Docker or the {pc.IMAGE} image is not available")
def test_docker_good_wrong_loop_and_network():
    good = fence("def add(a, b):\n    return a + b")
    assert pc.score(ASSERT_TASK, good)["reward"] == 1
    assert pc.score(ASSERT_TASK, fence("def add(a, b):\n    return 3"))["reward"] == 0
    assert pc.score({**ASSERT_TASK, "time_limit_s": 2}, fence("def add(a, b):\n    while True:\n        pass"))["reward"] == 0
    net = "import socket\nsocket.create_connection(('1.1.1.1', 80), timeout=2)\ndef add(a, b):\n    return a + b"
    assert pc.score(ASSERT_TASK, fence(net))["reward"] == 0
    assert pc.score(ASSERT_TASK, fence("import requests\ndef add(a, b):\n    return a + b"))["reward"] == 0
