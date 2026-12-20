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


MISSING_PRELUDE_TASK = {**CHECK_TASK, "prelude": "from not_installed_pkg_xyz import Thing\nfrom typing import *\n"}
GOOD_ADD = "class Solution:\n    def add(self, a, b):\n        return a + b"


def test_required_modules_lists_third_party_only_from_task_text():
    assert pc.required_modules(MISSING_PRELUDE_TASK) == ["not_installed_pkg_xyz"]
    assert pc.required_modules(CHECK_TASK) == []
    assert pc.required_modules({"tests": ["import numpy as np", "assert f() == 1"]}) == ["numpy"]
    assert pc.required_modules({"prelude": "def broken(:"}) == []  # a syntax error is not a module need


def test_capability_check_runs_before_sampling_and_is_an_environment_error():
    with pytest.raises(pc.DependencyError) as e:
        pc.check_dependencies(MISSING_PRELUDE_TASK)
    assert e.value.modules == ["not_installed_pkg_xyz"]
    pc.check_dependencies(CHECK_TASK)
    pc.check_dependencies(MISSING_PRELUDE_TASK, available=frozenset({"not_installed_pkg_xyz"}))


def test_missing_prelude_module_is_never_a_wrong_answer():
    with pytest.raises(pc.DependencyError):
        pc.score(MISSING_PRELUDE_TASK, fence(GOOD_ADD))
    with pytest.raises(pc.DependencyError):
        pc.score(MISSING_PRELUDE_TASK, fence("class Solution:\n    def add(self, a, b):\n        return 0"))


def test_candidate_importing_a_missing_module_is_a_scored_failure_not_an_environment_error():
    r = pc.score(ASSERT_TASK, fence("import not_installed_pkg_xyz\ndef add(a, b):\n    return a + b"))
    assert r["reward"] == 0
    r = pc.score(CHECK_TASK, fence("class Solution:\n    def add(self, a, b):\n        import not_installed_pkg_xyz\n        return a + b"))
    assert r["reward"] == 0


def test_output_over_the_cap_kills_the_group_and_is_a_scored_failure(monkeypatch):
    monkeypatch.setattr(pc, "OUTPUT_CAP_BYTES", 100_000)
    spam = "import sys\nwhile True:\n    sys.stdout.write('x' * 65536)\n    sys.stderr.write('y' * 65536)\n"
    r = pc.score({**ASSERT_TASK, "time_limit_s": 20}, fence(spam))
    assert r["reward"] == 0 and r["reason"] == pc.OUTPUT_LIMIT


def test_output_streaming_memory_stays_bounded():
    import tracemalloc
    tracemalloc.start()
    status, data, _ = pc.run_capped([sys.executable, "-c", "import sys\nwhile True: sys.stdout.write('z'*65536)"], "", 20, 1 << 20)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert status == "output_limit" and len(data) <= 1 << 20
    assert peak < 8 << 20


def test_timeout_kills_the_whole_process_group(tmp_path):
    marker = tmp_path / "grandchild.pid"
    prog = ("import subprocess, sys, time\n"
            f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\nopen({str(marker)!r}, 'w').write(str(p.pid))\ntime.sleep(60)\n")
    status, _, _ = pc.run_capped([sys.executable, "-c", prog], "", 2, 1 << 20)
    assert status == "timeout"
    import os, time
    pid = int(marker.read_text())
    for _ in range(50):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    else:
        raise AssertionError("grandchild is still alive")


def test_cancel_kills_the_process_group(tmp_path):
    import os, time, threading
    marker = tmp_path / "pid"
    prog = f"import os, time\nopen({str(marker)!r}, 'w').write(str(os.getpid()))\ntime.sleep(60)\n"

    def interrupt():
        for _ in range(100):
            if marker.exists() and marker.read_text():
                break
            time.sleep(0.05)
        import _thread
        _thread.interrupt_main()

    threading.Thread(target=interrupt, daemon=True).start()
    with pytest.raises(KeyboardInterrupt):
        pc.run_capped([sys.executable, "-c", prog], "", 30, 1 << 20)
    pid = int(marker.read_text())
    for _ in range(50):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.1)
    raise AssertionError("child is still alive after cancel")


def test_quarantined_kinds_are_refused():
    assert pc.QUARANTINED == {"pyfunc_asserts", "pyfunc_check"}
    for kind in pc.QUARANTINED:
        with pytest.raises(pc.QuarantinedKindError):
            pc.refuse_if_quarantined(kind)
    pc.refuse_if_quarantined("math")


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


def test_data_10_review_a_missing_module_sent_as_one_string_is_a_dependency_error_not_a_wrong_answer(monkeypatch):
    task = {"id": "t", "prelude": "import numpy", "tests": ["assert f() == 1"], "kind": "pyfunc_asserts", "entry_point": "f"}
    for sent in ("numpy", ["numpy"]):
        monkeypatch.setattr(pc, "run_pyfunc", lambda t, code, limit, _s=sent: {"status": "wrong", "missing": _s, "passed": 0, "total": 1})
        monkeypatch.setattr(pc, "required_modules", lambda t: ["numpy"])
        with pytest.raises(pc.DependencyError):
            pc.score(task, fence(GOOD_ADD))
