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
Trust boundary (stated plainly): the candidate program and the tests run in ONE Python interpreter, inside one container. The sandbox stops the
program from reaching the network, the host files and other tasks; it does not stop it from reading its own task's tests or from altering the
checking code that shares its interpreter. The architecture target is a separate verifier authority (a second process or container that holds the
tests and the expected values, and sees only the candidate's outputs). Until it exists, the kinds in QUARANTINED below are not used for pass-rate
publication: filter.py refuses them. The scorer can still be called directly (the tests and the proof runs do that).
Not covered: a program written to attack this runner (walk the runner's stack frames to find the tests or the nonce). That needs the reward model
to be an adversary of the harness; the stdio runner's stronger design is not possible for assert-style tests. The sandbox still holds only this
task's tests, so the worst case is the answer to one task.

Missing packages: `required_modules(task)` lists the third-party modules a task's prelude and tests import, and `check_dependencies(task)` compares
them with the pinned scorer image (IMAGE_THIRD_PARTY, only the standard library today). Run it BEFORE sampling. A task that needs a module the image
lacks (one of the four LeetCodeDataset preludes imports sortedcontainers) raises DependencyError: that is an environment error, never a wrong
answer. The runner no longer skips a failed prelude import; if one still fails it reports the module and score() raises DependencyError.
Output: the child's stdout and stderr are read in chunks and counted. Past OUTPUT_CAP_BYTES the whole process group is killed and the sample is a
scored failure with reason OUTPUT_LIMIT. On timeout and on cancel (any exception, Ctrl-C) the process group is killed too, and the container is
killed by name when Docker runs it.

Runners (G10_PYFUNC_RUNNER): docker (default, python:3.12-slim) or local_unisolated (a plain subprocess; for tests on trusted programs only).
"""
from __future__ import annotations

import importlib.util
import json
import os
import ast
import secrets
import signal
import subprocess
import sys
import threading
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
OUTPUT_CAP_BYTES = 1 << 20  # stdout and stderr together; past this the process group is killed
OUTPUT_LIMIT = "OUTPUT_LIMIT"
PYFUNC_KINDS = frozenset({"pyfunc_asserts", "pyfunc_check"})
# Kinds not used for pass-rate publication until a separate verifier authority holds the tests (see the trust boundary above).
QUARANTINED = frozenset(PYFUNC_KINDS)
# Third-party modules present in the pinned scorer image (python:3.12-slim has only the standard library for our purposes).
IMAGE_THIRD_PARTY: frozenset[str] = frozenset()


class DependencyError(RuntimeError):
    """The scorer environment lacks a module the task needs. Not a wrong answer."""

    def __init__(self, modules):
        self.modules = sorted(modules)
        super().__init__("scorer image lacks module(s): " + ", ".join(self.modules))


class QuarantinedKindError(RuntimeError):
    """The task kind is quarantined: its checking shares an interpreter with the candidate."""


def refuse_if_quarantined(kind: str) -> None:
    if kind in QUARANTINED:
        raise QuarantinedKindError(f"task kind {kind!r} is quarantined until a separate verifier authority exists")


def _imports(src) -> set[str]:
    out: set[str] = set()
    if not isinstance(src, str):
        return out
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return out
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            out.add(node.module.split(".")[0])
    return out


def required_modules(task: dict) -> list[str]:
    """Third-party top-level modules named by the task's prelude and tests (not by the candidate)."""
    found: set[str] = set()
    for key in ("prelude", "test"):
        found |= _imports(task.get(key))
    for line in task.get("tests") or []:
        found |= _imports(line)
    return sorted(m for m in found if m not in sys.stdlib_module_names)


def check_dependencies(task: dict, available: frozenset[str] | None = None) -> None:
    """Raise DependencyError if the task needs a module the scorer image lacks. Call before sampling."""
    have = IMAGE_THIRD_PARTY if available is None else available
    missing = [m for m in required_modules(task) if m not in have]
    if missing:
        raise DependencyError(missing)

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
        try:
            exec(compile(spec["prelude"], "<prelude>", "exec"), ns)
        except ModuleNotFoundError as e:
            finish({"status": "missing_module", "module": str(e.name), "passed": 0, "total": spec["total"]})
    exec(compile(spec["code"], "<solution>", "exec"), ns)
except BaseException as e:
    finish({"status": "error", "where": "solution", "error": type(e).__name__, "passed": 0, "total": spec["total"]})
passed = 0
missing = []
try:
    if kind == "pyfunc_asserts":
        for line in spec["tests"]:
            try:
                exec(compile(line, "<assert>", "exec"), ns)
                passed += 1
            except Exception as e:
                if isinstance(e, ModuleNotFoundError):
                    missing.append(str(e.name))
    else:
        try:
            exec(compile(spec["test"], "<check>", "exec"), ns)
        except ModuleNotFoundError as e:
            finish({"status": "missing_module", "module": str(e.name), "passed": 0, "total": spec["total"]})
        candidate = eval(spec["entry_point"], ns)
        ns["check"](candidate)
        passed = 1
except BaseException as e:
    if kind != "pyfunc_asserts":
        finish({"status": "wrong", "error": type(e).__name__, "missing": str(getattr(e, "name", "") or "") if isinstance(e, ModuleNotFoundError) else "",
                "passed": 0, "total": spec["total"]})
finish({"status": "ok", "passed": passed, "total": spec["total"], "missing": missing})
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
    kill = (lambda: subprocess.run(["docker", "kill", name], capture_output=True)) if name else None
    status, data, code_ = run_capped(cmd, payload, time_limit_s + EXTRA_KILL_S, OUTPUT_CAP_BYTES, kill)
    if status == "timeout":
        return "timeout"
    if status == "output_limit":
        return OUTPUT_LIMIT
    prefix = f"RESULT:{nonce}:"
    lines = [ln for ln in data.decode("utf-8", "replace").splitlines() if ln.startswith(prefix)]
    if not lines:
        return f"no result line (exit {code_})"
    try:
        res = json.loads(lines[-1][len(prefix):][:RESULT_MAX_CHARS])
    except ValueError:
        return "result line is not JSON"
    return res if isinstance(res, dict) else "result line has the wrong shape"


def _kill_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def run_capped(cmd: list[str], payload: str, timeout_s: float, cap_bytes: int, kill=None) -> tuple[str, bytes, int | None]:
    """Run cmd in its own process group, stream its stdout+stderr with a hard byte cap.

    Returns (status, data, returncode); status is "ok", "timeout" or "output_limit". The group is killed in every case (also when this call is
    interrupted), and `kill` (for Docker: kill the container by name) is called on timeout, output limit and cancel."""
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
    chunks: list[bytes] = []
    state = {"total": 0, "over": False}

    def stop():
        _kill_group(proc)
        if kill:
            try:
                kill()
            except Exception:  # noqa: BLE001
                pass

    def reader():
        fd = proc.stdout.fileno()
        while True:
            try:
                b = os.read(fd, 65536)
            except OSError:
                return
            if not b:
                return
            state["total"] += len(b)
            if state["total"] > cap_bytes:
                state["over"] = True
                stop()
                return
            chunks.append(b)

    def writer():
        try:
            proc.stdin.write(payload.encode())
            proc.stdin.close()
        except OSError:
            pass

    threads = [threading.Thread(target=reader, daemon=True), threading.Thread(target=writer, daemon=True)]
    status = "ok"
    try:
        for t in threads:
            t.start()
        try:
            proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            status = "timeout"
            stop()
            proc.wait()
        threads[0].join(timeout=5)
        if state["over"]:
            status = "output_limit"
    except BaseException:
        stop()
        raise
    finally:
        _kill_group(proc)
        try:
            proc.wait(timeout=5)
        except Exception:  # noqa: BLE001
            pass
        for t in threads:
            t.join(timeout=2)
        for f in (proc.stdout, proc.stdin):
            try:
                f.close()
            except Exception:  # noqa: BLE001
                pass
    return status, b"".join(chunks), proc.returncode


def score(task: dict, completion: str) -> dict:
    out = {"task_id": task["id"], "reward": 0}
    code, why = extract_code(completion)
    if code is None:
        return {**out, "reason": why}
    res = run_pyfunc(task, code, float(task.get("time_limit_s", 4)))
    if isinstance(res, str):
        return {**out, "reason": res}  # includes "timeout" and OUTPUT_LIMIT: scored failures of the candidate
    passed, total = int(res.get("passed", 0)), int(res.get("total", 0))
    status = res.get("status")
    needed = set(required_modules(task))
    miss = res.get("missing")
    miss = [miss] if isinstance(miss, str) and miss else (list(miss) if isinstance(miss, (list, tuple)) else [])     # the worker sends one module name as a string: never split it into letters
    named = [res.get("module")] if status == "missing_module" else miss if status in ("ok", "wrong") else []
    gone = sorted({str(m).split(".")[0] for m in named if m} & needed)
    if gone:
        raise DependencyError(gone)
    if status == "ok" and total and passed == total:
        return {**out, "reward": 1, "passed": passed, "total": total, "reason": "all tests passed"}
    reason = {"timeout": "timeout", "error": "the program failed to run", "wrong": "check function failed"}.get(status, "wrong answer on a test")
    return {**out, "passed": passed, "total": total, "reason": reason}
