"""metrics/watch.py: a second hold or NaN trip alerts again, a restart sends no past alarm again, and the service
measures in the main run's checkpoint interval.

Before this change:
- watch.py kept the highest severity per metric and alerted only when it rose. Q-02 (holds of the main run) and
  CK-07 (NaN trips) are counts over the whole run, HIGH at 1, so a second hold or a second NaN trip sent nothing.
- That state lived only in the process. After a restart (v5-watch.service: Restart=always) it was empty, so every
  past alarm was sent again.
- v5-watch.service ran watch.py without --interval-s (default 1800); the main run saves every 600 s
  (mainrun.sbatch). CK-01 is the time at risk in units of the interval, so it paged (2.0) after 3,600 s with no
  commit instead of 1,200 s.

The watcher runs in this process: its sleep between rounds writes the next events, and its alerts are recorded
from emit(). Nothing is posted (V5_ALERT_WEBHOOK is empty).

    cd teams/07-infrastructure/support/tests && python -m pytest test_watch_realert.py -q
"""
import contextlib
import io
import json
import os
from pathlib import Path
import re
import shlex
import sys
import time
from datetime import datetime, timezone
from unittest import mock

import pytest

HERE = Path(__file__).resolve().parent
TEAM7 = HERE.parents[1]
sys.path[:0] = [str(TEAM7)]
from metrics import watch  # noqa: E402

RUN = "v5main"
T0 = time.time() - 6 * 3600
SERVICE = TEAM7 / "slurm" / "v5-watch.service"
MAINRUN = TEAM7 / "slurm" / "mainrun.sbatch"


class Stop(Exception):
    pass


def iso(t):
    return datetime.fromtimestamp(T0 + t, timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def ev(t, name, **fields):
    return {"schema": "v5-event/1", "time": iso(t), "host": "gpu-1", "run_id": RUN, "job_id": "7", "event": name,
            **fields}


def steps(t0, t1, first=0):
    return [ev(t, "train.step", step=first + k, rank=0, step_s=6.1) for k, t in enumerate(range(t0, t1 + 1, 60))]


def write(folder, events):
    with open(Path(folder) / "gpu-1-1.jsonl", "a", encoding="utf-8") as f:
        for e in events:
            f.write(json.dumps(e) + "\n")


TRAINING = [ev(0, "train.started")] + steps(60, 1200)
HOLD_1 = [ev(1300, "job.held", cause="crash_loop", restart_count=2)]
HOLD_2 = ([ev(4000, "job.started", restart_count=0), ev(4010, "train.started")] + steps(4070, 6000, first=20)
          + [ev(7200, "job.held", cause="hang_loop", restart_count=2)])
NAN_1 = [ev(8000, "train.nonfinite", step=900)]
NAN_2 = [ev(9000, "train.nonfinite", step=1500)]


def watcher(events, alerts, rounds=(), args=("--interval-s", "600"), once=False, run_id=RUN):
    """watch.main() on the folder `events`, RUN_ID `run_id`; before round k + 1 it writes the k-th list of `rounds`.
    Returns {round: [(metric id, severity), ...]} of the alerts it fired."""
    todo, n, got = list(rounds), [1], {}
    real_emit = watch.emit

    def sleep(_seconds):
        if not todo:
            raise Stop
        write(events, todo.pop(0))
        n[0] += 1

    def emit(event, **f):
        if event == "alert.fired":
            got.setdefault(n[0], []).append((f["id"], f["severity"]))
        return real_emit(event, **f)

    argv = ["watch.py", "--events", str(events), "--run", RUN, "--nodes", "2", "--every", "30", *args]
    env = {"V5_EVENTS_DIR": str(alerts), "RUN_ID": run_id, "V5_ALERT_WEBHOOK": ""}
    with mock.patch.object(watch.time, "sleep", sleep), mock.patch.object(watch, "emit", emit), \
            mock.patch.object(sys, "argv", argv + (["--once"] if once else [])), mock.patch.dict(os.environ, env), \
            contextlib.redirect_stdout(io.StringIO()):
        try:
            watch.main()
        except Stop:
            pass
    return got


def ids(got, rnd):
    return [i for i, _ in got.get(rnd, [])]


@pytest.fixture
def folders(tmp_path):
    events = tmp_path / "events"
    events.mkdir()
    write(events, TRAINING)
    return events, tmp_path / "alerts"


# ------------------------------------------------------------------ a second incident alerts again
def test_a_second_hold_of_the_main_run_alerts_again(folders):
    got = watcher(*folders, rounds=[HOLD_1, HOLD_2])
    assert ("Q-02", "high") in got.get(2, []), got
    assert ("Q-02", "high") in got.get(3, []), f"the second hold sent nothing: {got}"


def test_a_second_nan_trip_alerts_again(folders):
    got = watcher(*folders, rounds=[NAN_1, NAN_2])
    assert ("CK-07", "high") in got.get(2, []), got
    assert ("CK-07", "high") in got.get(3, []), f"the second NaN trip sent nothing: {got}"


def test_a_count_that_stays_the_same_alerts_once(folders):
    got = watcher(*folders, rounds=[HOLD_1, [], [], []])
    assert [r for r in got if "Q-02" in ids(got, r)] == [2], got


# ------------------------------------------------------------------ a restart
@pytest.mark.parametrize("same_folder", [True, False], ids=["alerts-in-events (the service)", "alerts-elsewhere"])
def test_a_restart_sends_no_past_alarm_again(folders, same_folder):
    events, alerts = folders
    alerts = events if same_folder else alerts
    write(events, HOLD_1 + NAN_1)
    first = watcher(events, alerts, once=True)
    assert {"Q-02", "CK-07"} <= set(ids(first, 1)), first
    again = watcher(events, alerts, once=True)                        # systemd restarts it; nothing new happened
    assert again == {}, f"the restart sent past alarms again: {again}"


@pytest.mark.parametrize("run_id", ["", "v5main-attempt-2"], ids=["RUN_ID empty", "RUN_ID another name"])
def test_a_restart_sends_no_past_alarm_when_RUN_ID_is_not_the_run(folders, run_id):
    """emit() takes run_id from RUN_ID; the alerts carry the --run name, which the read-back looks for."""
    events, _ = folders
    write(events, HOLD_1 + NAN_1)
    first = watcher(events, events, once=True, run_id=run_id)
    assert {"Q-02", "CK-07"} <= set(ids(first, 1)), first
    fired = {e.get("run_id") for e in watch.read_all(str(events)) if e.get("event") == "alert.fired"}
    assert fired == {RUN}, f"alert.fired run_id {fired}, --run {RUN}"
    again = watcher(events, events, once=True, run_id=run_id)
    assert again == {}, f"the restart sent past alarms again: {again}"


def test_a_restart_still_alerts_a_new_hold(folders):
    events, alerts = folders
    write(events, HOLD_1)
    watcher(events, alerts, once=True)
    write(events, HOLD_2)
    got = watcher(events, alerts, once=True)
    assert ("Q-02", "high") in got.get(1, []), got


# ------------------------------------------------------------------ the service's interval
def service_args():
    line = next(x for x in SERVICE.read_text(encoding="utf-8").splitlines() if x.startswith("ExecStart="))
    return shlex.split(line.split("=", 1)[1])


def flag(args, name):
    return args[args.index(name) + 1] if name in args else None


def test_the_service_measures_in_the_main_runs_checkpoint_interval():
    pinned = re.search(r"--checkpoint-interval-s\s+(\d+)", MAINRUN.read_text(encoding="utf-8"))
    assert pinned, "mainrun.sbatch: no --checkpoint-interval-s"
    args = service_args()
    assert flag(args, "--interval-s") == pinned.group(1), \
        f"v5-watch.service --interval-s {flag(args, '--interval-s')} (default 1800); the main run saves every {pinned.group(1)} s"


def test_the_service_counts_the_main_runs_nodes():
    """CK-02 (node-hours since the last commit) is --nodes x hours. The main run is one node: mainrun.sbatch asks for
    one (#SBATCH --nodes=1) and the Spot launcher starts one per run (TSAI, 3 Dec). A service on --nodes 2 counts
    twice the node-hours lost (#1871)."""
    pinned = re.search(r"^#SBATCH\s+--nodes=(\d+)", MAINRUN.read_text(encoding="utf-8"), re.M)
    assert pinned, "mainrun.sbatch: no #SBATCH --nodes"
    args = service_args()
    assert flag(args, "--nodes") == pinned.group(1), \
        f"v5-watch.service --nodes {flag(args, '--nodes')}; the main run asks for {pinned.group(1)} node(s)"


def test_the_service_pages_two_main_run_intervals_after_the_last_commit(folders):
    """Steps go on for 1,260 s after the last commit: 2.1 intervals of 600 s (CK-01 HIGH at 2.0)."""
    events, alerts = folders
    for f in events.iterdir():
        f.unlink()
    write(events, [ev(0, "train.started"), ev(0, "checkpoint.committed", step=0, bytes=1, stall_s=1.4,
                                              commit_latency_s=2.0)] + steps(60, 1260))
    args = service_args()
    keep = [a for a in ("--interval-s",) if a in args]
    got = watcher(events, alerts, args=[x for a in keep for x in (a, flag(args, a))], once=True)
    assert ("CK-01", "high") in got.get(1, []), f"the service's settings: no CK-01 page after 1,260 s with no commit: {got}"
