"""Runs inside the sandbox. Imports the candidate's solution.py and calls the entry point on the given inputs.

It gets inputs only. It never sees an expected value, so nothing it writes can be "made to match": the verifier
(the parent process) compares the outputs with the expected values, which are never in this process or this folder.

Security shape (issue 2155): candidate code never runs in the process that writes results.json. This module forks
once before anything candidate-controlled is imported. The child (executor) runs the candidate and sends one
nonce-framed payload back over a pipe, then calls os._exit, so candidate atexit handlers never run anywhere that
matters. The parent (writer) generates the nonce after the fork to frame the pipe protocol, checks it, reaps the
executor, deletes any file the candidate left at the results path, writes a fresh results.json itself with
O_EXCL|O_NOFOLLOW, and calls os._exit. A forged results.json written during execution or from atexit is therefore
never the file the verifier reads. (Because candidate code still runs inside the executor's address space, the
nonce is a pipe-framing check rather than a secret against in-executor stack inspection; the defense against
forged outputs remains that expected values never enter the sandbox.)
If os.fork is unavailable the executor runs in-process instead, still ending in os._exit straight after the write.

Usage (by verifier.py):  python _sandbox_child.py <workdir> <entry_point> <case_timeout_s>
Reads  <workdir>/solution.py and <workdir>/cases.json  (a list of {"args": [...], "kwargs": {...}}).
Writes <workdir>/results.json  (a list of {"ok": true, "value": ...} or {"ok": false, "error": "<type name>", "mro": [class names]}).
"""
import importlib.util
import json
import os
import select
import shutil
import signal
import struct
import sys
import time

try:
    import resource
except ImportError:  # non-Unix: no fork below either, and no limits to lower
    resource = None

MAX_RESULT_BYTES = 4_000_000
_NONCE_BYTES = 16
_LEN = struct.Struct(">Q")
_HEADER_BYTES = _NONCE_BYTES + _LEN.size

# Pristine references captured before any candidate code runs. Patching the json, signal or importlib module
# attributes afterwards (from candidate code in the executor) does not change these objects.
_encode = json.JSONEncoder(ensure_ascii=False).encode
_encode_strict = json.JSONEncoder(ensure_ascii=False, allow_nan=False).encode
_loads = json.loads
_spec_from_file_location = importlib.util.spec_from_file_location
_module_from_spec = importlib.util.module_from_spec
_signal = signal.signal
_setitimer = signal.setitimer
_os_exit = os._exit
_os_read = os.read
_os_write = os.write
_os_open = os.open
_os_close = os.close
_os_unlink = os.unlink
_os_fork = getattr(os, "fork", None)


class _CaseTimeout(BaseException):
    pass


def _on_alarm(signum, frame):
    raise _CaseTimeout()


def _write_all(fd, data):
    while data:
        n = _os_write(fd, data)
        if n <= 0:
            raise OSError("short write on pipe/file")
        data = data[n:]


def _read_exactly(fd, n, deadline=None):
    buf = b""
    while len(buf) < n:
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("executor deadline exceeded")
            ready, _, _ = select.select([fd], [], [], remaining)
            if not ready:
                raise TimeoutError("executor deadline exceeded")
        chunk = _os_read(fd, n - len(buf))
        if not chunk:
            raise EOFError("executor closed the pipe early")
        buf += chunk
    return buf


def _run_cases(cases, workdir, entry_point, case_timeout_s):
    """Executor body: import the candidate and call it per case. Runs only in the forked child (or, when fork is
    unavailable, in this process). Returns the results list; never writes results.json."""
    results = []
    try:
        spec = _spec_from_file_location("solution", os.path.join(workdir, "solution.py"))
        module = _module_from_spec(spec)
        _signal(signal.SIGALRM, _on_alarm)
        _setitimer(signal.ITIMER_REAL, max(case_timeout_s, 0.5))  # importing also has a budget
        spec.loader.exec_module(module)
        _setitimer(signal.ITIMER_REAL, 0)
        fn = getattr(module, entry_point)
        load_error = None
    except BaseException as exc:  # SystemExit, syntax errors, timeouts: all end the run with no results
        load_error = type(exc).__name__
        fn = None
    for case in cases:
        if fn is None:
            results.append({"ok": False, "error": "LoadError:" + str(load_error)})
            continue
        try:
            _setitimer(signal.ITIMER_REAL, case_timeout_s)
            value = fn(*case.get("args", []), **case.get("kwargs", {}))
            _setitimer(signal.ITIMER_REAL, 0)
            # Serialise now: it must be plain JSON data (tuples become lists), and a later call cannot change it.
            value = _loads(_encode_strict(value))
            results.append({"ok": True, "value": value})
        except _CaseTimeout:
            results.append({"ok": False, "error": "Timeout"})
        except BaseException as exc:  # includes SystemExit raised inside the function
            _setitimer(signal.ITIMER_REAL, 0)
            results.append({"ok": False, "error": type(exc).__name__, "mro": [c.__name__ for c in type(exc).__mro__]})
    return results


def _payload(results):
    payload = _encode(results)
    if len(payload.encode("utf-8")) > MAX_RESULT_BYTES:
        payload = _encode([{"ok": False, "error": "ResultTooLarge"}] * len(results))
    return payload.encode("utf-8")


def _remove_results_file(workdir):
    path = os.path.join(workdir, "results.json")
    try:
        _os_unlink(path)  # removes a regular file, symlink or fifo the candidate left, without following it
    except FileNotFoundError:
        pass
    except OSError:
        # A directory: unlink raises IsADirectoryError on Linux and PermissionError on macOS.
        if os.path.isdir(path) and not os.path.islink(path):
            shutil.rmtree(path, ignore_errors=True)


def _write_results_file(workdir, payload):
    """Write a fresh results.json. Any candidate file at this path is removed first, and O_EXCL means the
    write can never follow a symlink or append to a planted file."""
    _remove_results_file(workdir)
    path = os.path.join(workdir, "results.json")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    fd = _os_open(path, flags, 0o644)
    try:
        _write_all(fd, payload)
    finally:
        _os_close(fd)


def _limit_nproc_before_candidate():
    # Process sandbox only (verifier sets the env flag): the trusted writer must stay forkable for the one
    # executor fork, so the limit moves to the executor and is lowered here, before any candidate code runs.
    if resource is not None and os.environ.get("G10_CHILD_NPROC_LIMIT") == "1":
        try:
            resource.setrlimit(resource.RLIMIT_NPROC, (1, 1))  # no fork, no threads (not enforced for root)
        except (OSError, ValueError):
            pass


def _reap(pid, grace_s=0.0):
    """Reap the executor, giving it grace_s to exit on its own, then kill and reap it."""
    deadline = time.monotonic() + grace_s
    while True:
        try:
            done, _ = os.waitpid(pid, os.WNOHANG)
        except ChildProcessError:
            return
        if done:
            return
        if time.monotonic() >= deadline:
            break
        time.sleep(0.005)
    try:
        os.kill(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    try:
        os.waitpid(pid, 0)
    except ChildProcessError:
        pass


def _executor(nonce_r, result_w, cases, workdir, entry_point, case_timeout_s):
    """Forked child. Never returns: every path ends in os._exit, so no atexit handler runs here."""
    try:
        nonce = _read_exactly(nonce_r, _NONCE_BYTES)
        _os_close(nonce_r)
        _limit_nproc_before_candidate()
        payload = _payload(_run_cases(cases, workdir, entry_point, case_timeout_s))
        _write_all(result_w, nonce + _LEN.pack(len(payload)) + payload)
        _os_close(result_w)
    except BaseException:
        try:
            _os_close(result_w)
        except OSError:
            pass
        _os_exit(3)
    _os_exit(0)


def _fail(workdir, pid):
    _remove_results_file(workdir)
    _reap(pid)
    _os_exit(3)


def main(workdir: str, entry_point: str, case_timeout_s: float) -> int:
    with open(os.path.join(workdir, "cases.json"), encoding="utf-8") as f:
        cases = json.load(f)
    pid = None
    if _os_fork is not None:
        try:
            result_r, result_w = os.pipe()
            nonce_r, nonce_w = os.pipe()
            pid = _os_fork()
        except OSError:
            pid = None
    if pid is None:  # no fork available: in-process executor, still os._exit right after the write
        _limit_nproc_before_candidate()
        _write_results_file(workdir, _payload(_run_cases(cases, workdir, entry_point, case_timeout_s)))
        _os_exit(0)
    if pid == 0:
        _os_close(result_r)
        _os_close(nonce_w)
        _executor(nonce_r, result_w, cases, workdir, entry_point, case_timeout_s)
        _os_exit(3)  # unreachable; _executor never returns
    # Writer parent. The nonce is generated only now, after the fork, so the executor process did not inherit it.
    _os_close(result_w)
    _os_close(nonce_r)
    nonce = os.urandom(_NONCE_BYTES)
    try:
        _write_all(nonce_w, nonce)
    except OSError:
        _os_close(nonce_w)
        _fail(workdir, pid)
    _os_close(nonce_w)
    deadline = time.monotonic() + max(case_timeout_s, 0.5) + len(cases) * case_timeout_s + 5.0
    try:
        header = _read_exactly(result_r, _HEADER_BYTES, deadline)
        if header[:_NONCE_BYTES] != nonce:
            _fail(workdir, pid)
        (length,) = _LEN.unpack(header[_NONCE_BYTES:])
        if length > MAX_RESULT_BYTES:
            _fail(workdir, pid)
        payload = _read_exactly(result_r, length, deadline)
    except (EOFError, TimeoutError, OSError):
        _os_close(result_r)
        _fail(workdir, pid)
    _os_close(result_r)
    _reap(pid, grace_s=2.0)  # the executor os._exits right after sending; kill it if it somehow lingers
    try:
        _write_results_file(workdir, payload)
    except OSError:
        _fail(workdir, pid)
    _os_exit(0)
    return 0  # unreachable, kept for type checkers


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], float(sys.argv[3]))
