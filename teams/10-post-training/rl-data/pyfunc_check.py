"""Reward for Python function tasks: kind `pyfunc_asserts` (AceCode) and `pyfunc_check` (LeetCode). Same sandbox as stdio_check.py.

A task is a dict from build_code_rl.py:
  pyfunc_asserts  {"id", "statement", "tests": ["assert f(1) == 2", ...], "time_limit_s", ...}
  pyfunc_check    {"id", "statement", "starter_code", "entry_point", "test", "prelude", "time_limit_s", ...}

    score(task, completion) -> {"reward": 0|1, "passed": n, "total": m, "reason": str}

Reward is 1 or 0, as in stdio_check.py: 1 only when every assert passes (pyfunc_asserts) or check(candidate) returns without an error
(pyfunc_check, total 1). `passed` and `total` are reported; for pyfunc_asserts every assert is run so `passed` counts them all.
The code is taken from the completion with rl/verifier.py's extract_code (last python block).

Where this differs from stdio_check.py, and why: an assert line or a check function CONTAINS the expected value, so it cannot be kept out of
the sandbox. What is done instead:
  * The container is the stdio one: no network, read-only root, all capabilities dropped, 32 processes, 512 MB, one CPU, no mounts, no files.
    The only thing in it is this one task's own tests, so a program cannot reach any other task, the dataset or a result file.
  * The tests, the task's nonce and the program travel on stdin as one JSON document. The runner reads stdin first and then points fd 0 at
    /dev/null; the program runs after that. The result is one line `RESULT:<nonce>:<json>` that the runner prints after the program has run; the
    nonce is made by this process for each call and is not in argv, the environment or a file. This process accepts only the last such line.
  * SystemExit, KeyboardInterrupt and any other exception from the program count as a failed run. Time: the runner sets an alarm, and this
    process also kills the container at limit + 15 s ("timeout", reward 0).
Not covered: a program written to attack this runner (walk the runner's stack frames to find the tests or the nonce). That needs the reward model
to be an adversary of the harness; the stdio runner's stronger design is not possible for assert-style tests. The sandbox still holds only this
task's tests, so the worst case is the answer to one task.

The prelude is run one statement at a time and an import the image lacks (one of the four LeetCodeDataset preludes imports sortedcontainers) is skipped; a
solution that needs that package then fails with a NameError and scores 0, so the image must carry the package if those tasks are to be solvable.

Runners (G10_PYFUNC_RUNNER): docker (default, python:3.12-slim) or local_unisolated (a plain subprocess; for tests on trusted programs only).
"""
from __future__ import annotations

import importlib.util
import json
import os
import secrets
import subprocess
import sys
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNNER_KIND = os.environ.get("G10_PYFUNC_RUNNER", "docker")


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_stdio = _load("g10_stdio_check_for_pyfunc", HERE / "stdio_check.py")
extract_code = _stdio.extract_code
IMAGE = _stdio.IMAGE
MAX_TESTS = 20
EXTRA_KILL_S = 15.0
RESULT_MAX_CHARS = 4096

# Runs inside the container as `python -B -s -c RUNNER <limit>`.
RUNNER = r'''
import json, os, signal, sys
limit = float(sys.argv[1])
spec = json.loads(sys.stdin.read())
_null = os.open(os.devnull, os.O_RDONLY); os.dup2(_null, 0)
nonce, kind = spec["nonce"], spec["kind"]

def finish(result):
    sys.stdout.flush()
    os.write(1, ("\nRESULT:" + nonce + ":" + json.dumps(result) + "\n").encode())
    os._exit(0)

def on_alarm(signum, frame):
    finish({"status": "timeout", "passed": 0, "total": spec["total"]})

signal.signal(signal.SIGALRM, on_alarm)
signal.setitimer(signal.ITIMER_REAL, limit)
ns = {"__name__": "__solution__"}
try:
    if spec.get("prelude"):
        import ast
        for node in ast.parse(spec["prelude"]).body:  # one statement at a time: an import the image does not have (sortedcontainers) is skipped
            try:
                exec(compile(ast.Module([node], []), "<prelude>", "exec"), ns)
            except ModuleNotFoundError:
                pass
    exec(compile(spec["code"], "<solution>", "exec"), ns)
except BaseException as e:
    finish({"status": "error", "where": "solution", "error": type(e).__name__, "passed": 0, "total": spec["total"]})
passed = 0
try:
    if kind == "pyfunc_asserts":
        for line in spec["tests"]:
            try:
                exec(compile(line, "<assert>", "exec"), ns)
                passed += 1
            except Exception:
                pass
    else:
        exec(compile(spec["test"], "<check>", "exec"), ns)
        candidate = eval(spec["entry_point"], ns)
        ns["check"](candidate)
        passed = 1
except BaseException as e:
    if kind != "pyfunc_asserts":
        finish({"status": "wrong", "error": type(e).__name__, "passed": 0, "total": spec["total"]})
finish({"status": "ok", "passed": passed, "total": spec["total"]})
'''


def run_pyfunc(task: dict, code: str, time_limit_s: float) -> dict | str:
    """Run `code` against one task's tests. Returns the runner's result dict, or a string saying why there is none."""
    kind = task.get("kind")
    nonce = secrets.token_hex(16)
    if kind == "pyfunc_asserts":
        tests = list(task["tests"])[:MAX_TESTS]
        spec = {"kind": kind, "tests": tests, "total": len(tests)}
    elif kind == "pyfunc_check":
        spec = {"kind": kind, "test": task["test"], "entry_point": task["entry_point"], "prelude": task.get("prelude", ""), "total": 1}
    else:
        return f"unknown task kind {kind!r}"
    spec.update(code=code, nonce=nonce)
    payload = json.dumps(spec)
    if RUNNER_KIND == "docker":
        name = f"g10pyfunc-{uuid.uuid4().hex[:12]}"
        cmd = ["docker", "run", "-i", "--rm", "--name", name, *_stdio._verifier.without_swap_if_refused(_stdio.DOCKER_FLAGS, IMAGE), IMAGE,
               "python", "-B", "-s", "-c", RUNNER, str(time_limit_s)]
    elif RUNNER_KIND == "local_unisolated":
        name = None
        cmd = [sys.executable, "-B", "-s", "-c", RUNNER, str(time_limit_s)]
    else:
        raise RuntimeError(f"unknown G10_PYFUNC_RUNNER {RUNNER_KIND!r}")
    try:
        proc = subprocess.run(cmd, input=payload, capture_output=True, text=True, timeout=time_limit_s + EXTRA_KILL_S)
    except subprocess.TimeoutExpired:
        if name:
            subprocess.run(["docker", "kill", name], capture_output=True)
        return "timeout"
    prefix = f"RESULT:{nonce}:"
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith(prefix)]
    if not lines:
        return f"no result line (exit {proc.returncode})"
    try:
        res = json.loads(lines[-1][len(prefix):][:RESULT_MAX_CHARS])
    except ValueError:
        return "result line is not JSON"
    return res if isinstance(res, dict) else "result line has the wrong shape"


def score(task: dict, completion: str) -> dict:
    out = {"task_id": task["id"], "reward": 0}
    code, why = extract_code(completion)
    if code is None:
        return {**out, "reason": why}
    res = run_pyfunc(task, code, float(task.get("time_limit_s", 4)))
    if isinstance(res, str):
        return {**out, "reason": res}
    passed, total = int(res.get("passed", 0)), int(res.get("total", 0))
    status = res.get("status")
    if status == "ok" and total and passed == total:
        return {**out, "reward": 1, "passed": passed, "total": total, "reason": "all tests passed"}
    reason = {"timeout": "timeout", "error": "the program failed to run", "wrong": "check function failed"}.get(status, "wrong answer on a test")
    return {**out, "passed": passed, "total": total, "reason": reason}
