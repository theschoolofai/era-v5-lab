"""Tests for ckpt/supervisor.py. No torch, no GPU: the "trainer" is a tiny Python child whose exit codes come
from a script file, one line per attempt.

    python -m pytest teams/07-infrastructure/ckpt/test_supervisor.py -q
"""
import json
import os
import signal
import sys
import threading
import time

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ckpt.store import open_store  # noqa: E402
from ckpt.supervisor import EXIT_FATAL, Supervisor, last_complete, main, meaning  # noqa: E402

# The child reads its attempt number and exits with line <attempt> of the plan file.
# "kill" = wait to be killed (the test sends SIGKILL), "sleep" = sleep until a signal arrives,
# "hang" = write the step watchdog's exit note (cause hang_watchdog, as common/reasons.py names it) and exit 75.
# Heartbeat (V5_HEARTBEAT_FILE): "stop" = 3 beats, then SIGSTOP itself (no thread in it can run, so only the
# supervisor's outside check can end it); "beat" = beats every 0.1 s for 1.5 s, exit 0; "slowstart" = no beat for
# 1.5 s (a slow restore), then beats and exits 0.
CHILD = r"""
import json, os, signal, sys, time
plan = open(sys.argv[1]).read().split()
step = plan[int(os.environ["V5_RESTART_COUNT"])]
open(sys.argv[2], "a").write(os.environ["V5_RESTART_COUNT"] + "\n")
def beat(rank=0, final=False):
    p = os.environ["V5_HEARTBEAT_FILE"] + f".rank{rank}"
    open(p, "w" if final else "a").write("final" if final else ""); os.utime(p)
if step == "rank1stops":
    beat(1)
    for _ in range(40):
        beat(0); time.sleep(0.1)
    sys.exit(0)
if step == "final":
    beat(); beat(final=True)
    time.sleep(1.5)
    sys.exit(0)
if step == "stopterm":
    signal.signal(signal.SIGTERM, lambda *_: os.kill(os.getpid(), signal.SIGSTOP))
    beat()
    time.sleep(60)
    sys.exit(1)
if step == "stop":
    for _ in range(3):
        beat(); time.sleep(0.05)
    os.kill(os.getpid(), signal.SIGSTOP)
    sys.exit(1)
if step == "beat":
    for _ in range(15):
        beat(); time.sleep(0.1)
    sys.exit(0)
if step == "slowstart":
    time.sleep(1.5)
    beat()
    sys.exit(0)
if step == "hang":
    d = os.path.join(os.environ["V5_RUNS_DIR"], os.environ["RUN_ID"])
    os.makedirs(d, exist_ok=True)
    json.dump({"time": time.time(), "code": 75, "cause": "hang_watchdog", "step": 60, "detail": "test"},
              open(os.path.join(d, "exit-local-0-r0.json"), "w"))
    sys.exit(75)
if step in ("kill", "sleep"):
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(75))
    time.sleep(60)
    sys.exit(1)
sys.exit(int(step))
"""


posix_only = pytest.mark.skipif(os.name != "posix", reason="POSIX signals")


@pytest.fixture
def child(tmp_path):
    script = tmp_path / "child.py"
    script.write_text(CHILD)

    def make(*plan):
        (tmp_path / "plan").write_text(" ".join(str(p) for p in plan))
        return [sys.executable, str(script), str(tmp_path / "plan"), str(tmp_path / "attempts")]
    return make


def attempts(tmp_path) -> list:
    p = tmp_path / "attempts"
    return [int(x) for x in p.read_text().split()] if p.exists() else []


def sup(cmd, tmp_path, **kw):
    kw.setdefault("backoff_s", 0)
    kw.setdefault("log_path", str(tmp_path / "supervisor.jsonl"))
    return Supervisor(cmd, **kw)


def log_rows(tmp_path) -> list:
    return [json.loads(line) for line in (tmp_path / "supervisor.jsonl").read_text().splitlines()]


def commit(root, run_id, step, manifest=True):
    """A committed checkpoint as ckpt.py leaves it: step folder, MANIFEST.json, then latest.json."""
    st = open_store(os.path.join(str(root), run_id))
    path = f"main/step_{step}-e1"
    if manifest:
        st.put_json(f"{path}/{'MANIFEST.json'}", {"step": step, "files": {}})
    st.put_json("latest.json", {"step": step, "branch": "main", "path": path, "epoch": 1})
    return os.path.join(str(root), run_id)


def test_done_first_time(child, tmp_path):
    assert sup(child(0), tmp_path).run() == 0
    assert attempts(tmp_path) == [0]
    rows = log_rows(tmp_path)
    assert [r["action"] for r in rows] == ["stop"] and rows[0]["exit"] == 0


def test_saved_and_stopped_restarts_until_done(child, tmp_path):
    assert sup(child(75, 75, 0), tmp_path).run() == 0
    assert attempts(tmp_path) == [0, 1, 2]
    assert [r["meaning"] for r in log_rows(tmp_path)] == ["saved_and_stopped", "saved_and_stopped", "done"]


def test_fatal_is_never_restarted(child, tmp_path):
    assert sup(child(78, 0), tmp_path).run() == EXIT_FATAL
    assert attempts(tmp_path) == [0]


def test_one_crash_is_retried(child, tmp_path):
    assert sup(child(1, 0), tmp_path).run() == 0
    rows = log_rows(tmp_path)
    assert rows[0]["meaning"] == "crash: exit 1" and rows[0]["action"] == "restart"


def test_crash_loop_holds(child, tmp_path):
    # 3 crashes inside the window: the third is not retried
    assert sup(child(1, 1, 1, 0), tmp_path, crash_n=3, crash_window_s=60).run() == EXIT_FATAL
    assert attempts(tmp_path) == [0, 1, 2]
    assert "crash loop" in log_rows(tmp_path)[-1]["reason"]


def test_crashes_outside_the_window_do_not_count(child, tmp_path):
    # window 0 s: no two crashes share a window, so the crash loop never triggers and the run finishes
    assert sup(child(1, 1, 1, 0), tmp_path, crash_n=2, crash_window_s=0).run() == 0


def test_crash_restart_limit(child, tmp_path):
    assert sup(child(1, 1, 1, 0), tmp_path, max_restarts=2, crash_n=99).run() == EXIT_FATAL
    assert attempts(tmp_path) == [0, 1, 2]
    assert log_rows(tmp_path)[-1]["reason"] == "limit on restarts after a crash reached (2)"


def test_saved_stops_do_not_count_as_crashes(child, tmp_path):
    # a healthy long run: many 75s (time limit, preemption) must not be held by --max-restarts
    assert sup(child(75, 75, 75, 75, 0), tmp_path, max_restarts=1).run() == 0
    assert attempts(tmp_path) == [0, 1, 2, 3, 4]


def test_stop_limit(child, tmp_path):
    assert sup(child(75, 75, 75, 0), tmp_path, max_stops=2).run() == EXIT_FATAL
    assert attempts(tmp_path) == [0, 1, 2]
    assert log_rows(tmp_path)[-1]["reason"] == "limit on restarts after 75 reached (2)"


@posix_only
def test_sigkill_is_a_crash_and_restarts(child, tmp_path):
    def kill_first(proc, attempt):
        if attempt == 0:
            time.sleep(0.3)
            proc.kill()
    assert sup(child("kill", 0), tmp_path, on_start=kill_first).run() == 0
    rows = log_rows(tmp_path)
    assert rows[0]["rc"] == -signal.SIGKILL and rows[0]["meaning"] == "crash: killed by SIGKILL"
    assert rows[0]["action"] == "restart" and attempts(tmp_path) == [0, 1]


def test_restart_reports_last_complete_checkpoint(child, tmp_path):
    run_url = commit(tmp_path / "store", "r1", 125)
    assert sup(child(75, 0), tmp_path, run_url=run_url).run() == 0
    row = log_rows(tmp_path)[0]
    assert row["pointer_step"] == 125 and row["pointer"]["path"] == "main/step_125-e1"


@pytest.fixture
def notes(tmp_path, monkeypatch):
    """Exit notes go to tmp_path/runs/<RUN_ID>/, as under a job (common/reasons.py)."""
    monkeypatch.setenv("V5_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("RUN_ID", "r1")
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.delenv("SLURM_RESTART_COUNT", raising=False)


def test_hang_loop_holds(child, tmp_path, notes):
    # three hangs in a row and latest.json never moves: the third is not retried
    run_url = commit(tmp_path / "store", "r1", 50)
    assert sup(child("hang", "hang", "hang", 0), tmp_path, run_url=run_url, hang_n=3).run() == EXIT_FATAL
    assert attempts(tmp_path) == [0, 1, 2]
    rows = log_rows(tmp_path)
    assert [r.get("cause") for r in rows] == ["hang_watchdog"] * 3
    assert [r["action"] for r in rows] == ["restart", "restart", "stop"]
    assert rows[-1]["reason"].startswith("hang loop: 3 hang exits in a row with no new commit, last hang_watchdog")
    assert "step 50" in rows[-1]["reason"]


def test_hangs_with_progress_do_not_hold(child, tmp_path, notes):
    # a new commit between hangs: the trainer gets somewhere, so the count starts again
    root = tmp_path / "store"
    run_url = commit(root, "r1", 50)

    def advance(proc, attempt):
        commit(root, "r1", 100 * (attempt + 1))
    assert sup(child("hang", "hang", "hang", "hang", 0), tmp_path, run_url=run_url, hang_n=3,
               on_start=advance).run() == 0
    assert attempts(tmp_path) == [0, 1, 2, 3, 4]


def test_other_exits_reset_the_hang_count(child, tmp_path, notes):
    # a crash or a plain 75 between hangs breaks the row; the stale hang note of an earlier attempt is not
    # read again for the plain 75 (same file name across attempts, older than that attempt)
    assert sup(child("hang", "hang", 1, "hang", 75, 75, "hang", 0), tmp_path, hang_n=3).run() == 0
    rows = log_rows(tmp_path)
    assert [r.get("cause") for r in rows] == ["hang_watchdog", "hang_watchdog", None, "hang_watchdog", None, None,
                                              "hang_watchdog", None]


def test_hang_loop_without_run_url(child, tmp_path, notes):
    # no checkpoint folder: progress cannot be seen, so any hang_n hangs in a row hold the run
    assert sup(child("hang", "hang", 0), tmp_path, hang_n=2).run() == EXIT_FATAL
    assert "step None" in log_rows(tmp_path)[-1]["reason"]


def test_last_complete_needs_the_manifest(tmp_path):
    assert last_complete(str(tmp_path / "none")) is None                  # nothing saved: fresh start
    run_url = commit(tmp_path / "store", "r2", 50, manifest=False)
    assert last_complete(run_url) is None                                  # pointer without MANIFEST
    run_url = commit(tmp_path / "store", "r3", 50)
    assert last_complete(run_url)["step"] == 50


@posix_only
@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGINT])
def test_stop_signal_is_delivered_forwarded_and_stops_restarts(child, tmp_path, signum):
    # a real signal to this process, so the installed handler runs; SIGINT reaches the child as SIGTERM
    # (the child only saves on SIGTERM: with SIGINT it would die with KeyboardInterrupt, exit 1)
    def signal_supervisor(proc, attempt):
        time.sleep(0.3)
        os.kill(os.getpid(), signum)
    assert sup(child("sleep", 0), tmp_path, on_start=signal_supervisor).run() == 75
    assert attempts(tmp_path) == [0]
    assert log_rows(tmp_path)[0]["reason"] == "told to stop; child exit 75, saved"
    assert signal.getsignal(signum) is not None      # handlers are put back after run()


@posix_only
def test_stop_signal_during_backoff_starts_no_new_trainer(child, tmp_path):
    def kill_then_term(proc, attempt):
        proc.kill()                                   # a crash, so a restart is planned after the backoff
        proc.wait()
        threading.Timer(0.3, os.kill, (os.getpid(), signal.SIGTERM)).start()
    t0 = time.time()
    assert sup(child("kill", 0), tmp_path, backoff_s=30, on_start=kill_then_term).run() == 75
    assert time.time() - t0 < 10                      # the backoff ended early
    assert 1 not in attempts(tmp_path)                # no second trainer (the first may die before writing)
    rows = log_rows(tmp_path)
    assert [r["action"] for r in rows] == ["restart", "stop"]
    assert rows[1]["meaning"] == "not started" and rows[1]["exit"] == 75


@posix_only
def test_stop_signal_when_child_crashes_says_not_saved(child, tmp_path):
    def term_then_crash(proc, attempt):
        time.sleep(0.3)
        os.kill(os.getpid(), signal.SIGTERM)
        proc.kill()                                   # the child dies without saving
    assert sup(child("sleep", 0), tmp_path, on_start=term_then_crash).run() == 75
    assert log_rows(tmp_path)[0]["reason"] == "told to stop; child exit -9, not saved, work since the last commit is lost"


@posix_only
def test_child_runs_in_its_own_session(child, tmp_path):
    seen = {}

    def record(proc, attempt):
        seen["child"], seen["me"] = os.getsid(proc.pid), os.getsid(0)
    assert sup(child(0), tmp_path, on_start=record).run() == 0
    assert seen["child"] != seen["me"]


def test_meaning():
    assert meaning(0) == "done" and meaning(75) == "saved_and_stopped" and meaning(78) == "fatal"
    assert meaning(-9) == "crash: killed by SIGKILL" and meaning(137) == "crash: exit 137"


def test_cli(child, tmp_path, monkeypatch):
    monkeypatch.delenv("V5_REMOTE_ROOT", raising=False)
    log = str(tmp_path / "supervisor.jsonl")
    assert main(["--backoff", "0", "--log", log, "--", *child(75, 0)]) == 0
    assert len(log_rows(tmp_path)) == 2
    assert main(["--max-restarts", "1"]) == 2                              # no "--"


# ----------------------------------------------------------------------------- outside heartbeat (TSAI, review of #1080)

@posix_only
def test_heartbeat_kills_a_stopped_trainer_and_restarts(child, tmp_path, notes):
    # SIGSTOP: the trainer's own watchdog thread is stopped too; only the outside heartbeat can end it
    hb = str(tmp_path / "hb")
    run_url = commit(tmp_path / "store", "r1", 50)
    t = time.time()
    assert sup(child("stop", 0), tmp_path, run_url=run_url, heartbeat_s=0.5, heartbeat_file=hb).run() == 0
    assert time.time() - t < 10
    rows = log_rows(tmp_path)
    assert rows[0]["rc"] == -signal.SIGKILL and rows[0]["cause"] == "heartbeat_stale"
    assert rows[0]["action"] == "restart" and rows[0]["reason"].startswith("heartbeat_stale, not saved (1 in a row")
    assert rows[0]["pointer_step"] == 50 and rows[1]["action"] == "stop"


@posix_only
def test_heartbeat_kills_count_towards_the_hang_loop(child, tmp_path, notes):
    # stale heartbeats and watchdog hangs are one row of hangs: 3 with no new commit hold the run
    run_url = commit(tmp_path / "store", "r1", 50)
    assert sup(child("stop", "hang", "stop", 0), tmp_path, run_url=run_url, hang_n=3, heartbeat_s=0.5,
               heartbeat_file=str(tmp_path / "hb")).run() == EXIT_FATAL
    rows = log_rows(tmp_path)
    assert [r.get("cause") for r in rows] == ["heartbeat_stale", "hang_watchdog", "heartbeat_stale"]
    assert rows[-1]["reason"].startswith("hang loop: 3 hang exits in a row with no new commit, last heartbeat_stale")


def test_heartbeat_regular_beats_and_slow_start_are_not_killed(child, tmp_path):
    # beats more often than the limit: never killed. No beat yet (a slow startup restore): not armed. A beat left
    # by the last attempt is removed before the next one starts, so it cannot kill the next attempt at once.
    hb = tmp_path / "hb"
    (tmp_path / "hb.rank0").write_text("")
    os.utime(tmp_path / "hb.rank0", (0, 0))                      # an old file from an earlier attempt
    assert sup(child("slowstart", ), tmp_path, heartbeat_s=0.5, heartbeat_file=str(hb)).run() == 0
    assert sup(child("beat"), tmp_path, heartbeat_s=0.5, heartbeat_file=str(hb)).run() == 0
    assert all(r.get("cause") is None for r in log_rows(tmp_path))


def test_heartbeat_off_by_default_sets_no_file(child, tmp_path, monkeypatch):
    monkeypatch.delenv("V5_HEARTBEAT_FILE", raising=False)
    s = sup(child(0), tmp_path)
    assert s.heartbeat_s == 0 and s.run() == 0


def test_heartbeat_helper(tmp_path, monkeypatch):
    from common.heartbeat import beat
    monkeypatch.delenv("V5_HEARTBEAT_FILE", raising=False)
    beat()                                                       # no-op without the supervisor
    monkeypatch.setenv("V5_HEARTBEAT_FILE", str(tmp_path / "hb"))
    monkeypatch.setenv("RANK", "3")
    beat()
    p = tmp_path / "hb.rank3"                                    # one file per rank
    assert p.exists() and time.time() - p.stat().st_mtime < 5 and p.read_text() == ""
    beat(final=True)
    assert p.read_text() == "final"


# ----------------------------------------------------------------------------- Suresh's review of #1161

@posix_only
def test_heartbeat_one_file_per_rank(child, tmp_path, notes):
    # rank 0 keeps beating, rank 1 stopped: with one shared file rank 0 would hide it; per rank it is caught
    assert sup(child("rank1stops", 0), tmp_path, heartbeat_s=0.5, heartbeat_file=str(tmp_path / "hb")).run() == 0
    assert log_rows(tmp_path)[0]["cause"] == "heartbeat_stale"


def test_heartbeat_final_marker_is_not_killed(child, tmp_path):
    # after beat(final=True) the final save and wait() may take longer than the limit
    assert sup(child("final"), tmp_path, heartbeat_s=0.5, heartbeat_file=str(tmp_path / "hb")).run() == 0
    assert log_rows(tmp_path)[0].get("cause") is None


@posix_only
def test_stop_deadline_kills_a_stopped_trainer_after_sigterm(child, tmp_path):
    # Suresh's repro: the trainer is stopped (SIGSTOP) while handling our SIGTERM, so it never exits. The heartbeat
    # is not checked while stopping; the stop deadline ends it, as a stop that did not save (75)
    def term(proc, attempt):
        time.sleep(0.5)
        os.kill(os.getpid(), signal.SIGTERM)
    t = time.time()
    assert sup(child("stopterm", 0), tmp_path, on_start=term, heartbeat_s=100, stop_deadline_s=1,
               heartbeat_file=str(tmp_path / "hb")).run() == 75
    assert time.time() - t < 15
    row = log_rows(tmp_path)[0]
    assert row["cause"] == "stop_deadline" and row["rc"] == -signal.SIGKILL
    assert row["reason"] == "told to stop; child exit -9, not saved, work since the last commit is lost"


@posix_only
def test_a_survivor_of_sigkill_holds(child, tmp_path, monkeypatch, notes):
    # a process we could not kill may hold GPUs or train next to a new attempt: exit 78, no restart
    real = Supervisor._kill_tree
    monkeypatch.setattr(Supervisor, "_kill_tree", lambda self: real(self) + [999999])
    assert sup(child("stop", 0), tmp_path, heartbeat_s=0.5, heartbeat_file=str(tmp_path / "hb")).run() == EXIT_FATAL
    assert attempts(tmp_path) == [0]
    assert "still alive after SIGKILL [999999]" in log_rows(tmp_path)[0]["reason"]


@posix_only
def test_descendants_lists_the_whole_tree(tmp_path):
    from ckpt.supervisor import alive_pid, descendants
    import subprocess
    p = subprocess.Popen(["sh", "-c", "sleep 30 & sleep 30 & wait"], start_new_session=True)
    try:
        for _ in range(50):
            kids = descendants(p.pid)
            if len(kids) >= 2:
                break
            time.sleep(0.05)
        assert len(kids) >= 2 and all(alive_pid(k) for k in kids)
    finally:
        for k in [p.pid] + descendants(p.pid):
            try:
                os.kill(k, signal.SIGKILL)
            except ProcessLookupError:
                pass
        p.wait()


WORKER = r"""
import os, signal, sys, time
attempt = int(os.environ["V5_RESTART_COUNT"])
open(sys.argv[1], "a").write(f"{attempt} {os.getpid()}\n")
if attempt == 0:
    p = os.environ["V5_HEARTBEAT_FILE"] + ".rank" + os.environ["RANK"]
    for _ in range(3):
        open(p, "a").close(); os.utime(p); time.sleep(0.05)
    os.kill(os.getpid(), signal.SIGSTOP)
sys.exit(0)
"""


@posix_only
def test_heartbeat_kills_a_stopped_torchrun_worker(tmp_path, notes):
    # torchrun starts its workers with start_new_session=True, so a process-group kill missed them (Suresh,
    # review of #1161: the old worker stayed stopped with parent 1). The whole tree must be gone before attempt 1.
    pytest.importorskip("torch.distributed.run")
    w = tmp_path / "worker.py"
    w.write_text(WORKER)
    pids = tmp_path / "pids"
    import socket
    with socket.socket() as so:                 # 127.0.0.1 + a free port: --standalone hangs on an unresolvable host name
        so.bind(("127.0.0.1", 0))
        port = so.getsockname()[1]
    cmd = [sys.executable, "-m", "torch.distributed.run", "--nnodes=1", "--nproc_per_node=1", "--master-addr",
           "127.0.0.1", f"--master-port={port}", str(w), str(pids)]
    assert sup(cmd, tmp_path, heartbeat_s=1.0, heartbeat_file=str(tmp_path / "hb")).run() == 0
    rows = log_rows(tmp_path)
    assert rows[0]["cause"] == "heartbeat_stale" and rows[0]["action"] == "restart" and rows[1]["action"] == "stop"
    from ckpt.supervisor import alive_pid
    first = [int(x.split()[1]) for x in pids.read_text().splitlines() if x.startswith("0 ")]
    assert len(first) == 1 and not alive_pid(first[0])            # the stopped worker is gone, not orphaned
