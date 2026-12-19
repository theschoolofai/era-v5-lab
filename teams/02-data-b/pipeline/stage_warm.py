"""stage_warm.py - a warm stage server (review 92ed8006 4.4): the libraries a stage needs are imported ONCE; each stage then runs in a fresh forked child.

A part's stages used to start `python script.py` from scratch: for a pack of 59,126 files of about 1 MB the interpreter, numpy, pyarrow and tokenizers start up 4 times per file. The server process
(single-threaded, started before the worker has any thread) preloads those libraries and forks one child per request. The child is a NEW process in its OWN session and process group
(setsid), with its own stdout/stderr (the stage log), its own environment, working directory and argv, and it ends with os._exit: nothing of one request reaches the next (no counters, RNG, tokenizer
state or error context is shared; the preloaded modules are only imported, and the stage script runs with `__name__ == "__main__"` under runpy).
The worker keeps everything it had around a stage: the process group is the child's pid, so the guardian, the deadline and the stall watchdog work unchanged. A request the server cannot serve
(a command that is not `python [-I|-u] script.py args`) is refused and the worker uses its normal subprocess path. The server is an OPTIMISATION behind STAGE_WARM=1; it is restarted when it dies.

Protocol (unix socket, one JSON line request, one JSON line reply): {"op":"spawn","argv":[...],"log":path,"env":{...},"cwd":path} -> {"pid":N} | {"error":...};
{"op":"status","pid":N} -> {"done":bool,"rc":int|null}; {"op":"ping"} -> {"ok":true}; {"op":"stop"}.
"""
import contextlib
import json
import os
import runpy
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

PRELOAD = ("numpy", "pyarrow", "pyarrow.parquet", "tokenizers")


def _serve(sock_path, preload, extra_path=(), parent=None):
    sys.path[:0] = [p for p in extra_path if p]
    for m in preload:
        with contextlib.suppress(Exception):
            __import__(m)
    with contextlib.suppress(FileNotFoundError):
        os.unlink(sock_path)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(sock_path)
    srv.listen(64)
    srv.settimeout(5.0)
    signal.signal(signal.SIGCHLD, signal.SIG_DFL)
    done = {}
    while True:
        try:
            conn, _ = srv.accept()
        except socket.timeout:
            if parent and os.getppid() != parent:       # the worker that started this server is gone: so is the server (it never outlives it)
                return
            continue
        conn.settimeout(30)
        with conn, conn.makefile("rwb") as f:
            line = f.readline()
            if not line:
                continue
            req = json.loads(line)
            op = req["op"]
            for pid in list(done):                                          # reap what has ended, remember the exit code
                pass
            for pid in [p for p in list(_children) if p not in done]:
                try:
                    got, status = os.waitpid(pid, os.WNOHANG)
                except ChildProcessError:
                    got, status = pid, 255 << 8
                if got:
                    done[pid] = os.waitstatus_to_exitcode(status)
            if op == "ping":
                reply = {"ok": True}
            elif op == "stop":
                f.write(b'{"ok":true}\n')
                f.flush()
                return
            elif op == "status":
                pid = req["pid"]
                reply = {"done": pid in done, "rc": done.get(pid)}
            elif op == "spawn":
                reply = _spawn(req)
                if "pid" in reply:
                    done.pop(reply["pid"], None)      # a pid that comes back (pid_max is small on some hosts) must not answer with the earlier child's exit code
            else:
                reply = {"error": f"unknown op {op!r}"}
            f.write((json.dumps(reply) + "\n").encode())
            f.flush()


_children = set()


def _spawn(req):
    argv = req["argv"]
    i = 1
    while i < len(argv) and argv[i] in ("-I", "-u", "-B", "-s", "-S"):
        i += 1
    if i >= len(argv) or not argv[i].endswith(".py") or argv[i].startswith("-"):
        return {"error": "not a plain python script command"}
    script, args = argv[i], argv[i + 1:]
    rfd, wfd = os.pipe()
    pid = os.fork()
    if pid:
        os.close(wfd)
        _children.add(pid)
        os.read(rfd, 1)           # the child says "I am in my own session" before the pid is returned: its group id is its pid from the first moment
        os.close(rfd)
        return {"pid": pid}
    os.close(rfd)
    # ---- the child: a new session and group, its own log and environment, then the script as __main__ ----
    code = 1
    try:
        os.setsid()
        os.write(wfd, b"1")
        os.close(wfd)
        fd = os.open(req["log"], os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        os.dup2(fd, 1)
        os.dup2(fd, 2)
        null = os.open(os.devnull, os.O_RDONLY)
        os.dup2(null, 0)
        os.environ.clear()
        os.environ.update(req["env"])
        os.chdir(req["cwd"])
        sys.argv = [script] + args
        sys.path[:0] = [str(Path(script).resolve().parent)]
        sys.stdout = os.fdopen(1, "w", buffering=1, closefd=False)
        sys.stderr = os.fdopen(2, "w", buffering=1, closefd=False)
        try:
            ns = runpy.run_path(script, run_name="__main__")
            code = 0
        except SystemExit as e:
            code = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
            if isinstance(e.code, str):
                print(e.code, file=sys.stderr)
        except BaseException:           # noqa: BLE001
            import traceback
            traceback.print_exc()
            code = 1
    finally:
        # what a plain `python script.py` does at exit, before os._exit: wait for its threads, run its atexit handlers, let the script's own objects (an unclosed file) flush
        with contextlib.suppress(Exception):
            import atexit
            import gc
            import threading
            threading._shutdown()
            atexit._run_exitfuncs()
            ns_ = locals().get("ns")
            if isinstance(ns_, dict):
                ns_.clear()
            gc.collect()
        with contextlib.suppress(Exception):
            sys.stdout.flush()
            sys.stderr.flush()
        os._exit(code)


class RemoteProc:
    """What run_stage_process needs from a process: pid, wait(timeout) raising subprocess.TimeoutExpired, returncode."""

    def __init__(self, warm, pid):
        self.warm, self.pid, self.returncode = warm, pid, None

    def wait(self, timeout=None):
        end = None if timeout is None else time.monotonic() + timeout
        while True:
            r = self.warm.request({"op": "status", "pid": self.pid})
            if r["done"]:
                self.returncode = r["rc"]
                return self.returncode
            if end is not None and time.monotonic() >= end:
                raise subprocess.TimeoutExpired(f"warm stage {self.pid}", timeout)
            time.sleep(0.05)

    def poll(self):
        r = self.warm.request({"op": "status", "pid": self.pid})
        if r["done"]:
            self.returncode = r["rc"]
        return self.returncode


class Warm:
    """The worker's client of the warm server. Start it BEFORE the worker starts threads."""

    def __init__(self, sock_dir, python=sys.executable, preload=PRELOAD, extra_path=()):
        import tempfile
        base = str(Path(sock_dir) / f"sw.{os.getpid()}.sock")
        # a unix socket path must be short (104 bytes on macOS, 108 on Linux): a long work folder gets a short private folder under /tmp
        self.sock = base if len(base) < 90 else str(Path(tempfile.mkdtemp(prefix="sw", dir="/tmp")) / "s.sock")
        self.python, self.preload, self.extra_path, self.proc = python, preload, tuple(extra_path), None

    def start(self, timeout=30.0):
        self.proc = subprocess.Popen([self.python, "-I", str(Path(__file__).resolve()), "serve", self.sock, ",".join(self.preload), os.pathsep.join(self.extra_path), str(os.getpid())], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            with contextlib.suppress(OSError, ValueError):
                if self.request({"op": "ping"}).get("ok"):
                    return self
            if self.proc.poll() is not None:
                break
            time.sleep(0.05)
        raise OSError("the warm stage server did not start")

    def request(self, req):
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(30)
        try:
            s.connect(self.sock)
            s.sendall((json.dumps(req) + "\n").encode())
            return json.loads(s.makefile("rb").readline())
        finally:
            s.close()

    def spawn(self, cmd, log_path, env, cwd):
        """A RemoteProc, or None when this command is not one the server runs (the caller then uses its normal path)."""
        r = self.request({"op": "spawn", "argv": list(cmd), "log": str(log_path), "env": dict(env), "cwd": str(cwd)})
        if "pid" not in r:
            return None
        return RemoteProc(self, r["pid"])

    def stop(self):
        with contextlib.suppress(Exception):
            self.request({"op": "stop"})
        if self.proc is not None:
            with contextlib.suppress(Exception):
                self.proc.wait(timeout=5)
        with contextlib.suppress(FileNotFoundError):
            os.unlink(self.sock)


if __name__ == "__main__" and len(sys.argv) >= 3 and sys.argv[1] == "serve":
    _serve(sys.argv[2], [m for m in (sys.argv[3].split(",") if len(sys.argv) > 3 else []) if m], sys.argv[4].split(os.pathsep) if len(sys.argv) > 4 else (), int(sys.argv[5]) if len(sys.argv) > 5 else None)
