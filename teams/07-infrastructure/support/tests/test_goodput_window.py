"""Q-19 (goodput) measures from the first start to the end of the run, or to now while an attempt still runs (#1985).

The main trainer sends train.exit since #1985, so the first restart gives the run its first train.exit. compute()
measured goodput from the first start to the last train.exit, but it counted the save stalls of the newer attempt
too. One hour of a first attempt and a day of a second one gave 28 % goodput, a HIGH alert (Team 5's review on
#1985). While a newer attempt runs, the window now ends at now.

    cd teams/07-infrastructure/support/tests && python -m pytest test_goodput_window.py -q
"""
from pathlib import Path
import sys
from datetime import datetime, timezone

import yaml

HERE = Path(__file__).resolve().parent
TEAM7 = HERE.parents[1]
sys.path[:0] = [str(TEAM7), str(HERE.parent / "simulation")]
from metrics.evaluate import CATALOG, Run, compute, severity  # noqa: E402

RUN = "v5main"
T0 = 1_765_000_000.0
HOUR, DAY = 3600, 86400
Q19 = next(m for m in yaml.safe_load(open(CATALOG, encoding="utf-8"))["metrics"] if m["id"] == "Q-19")


def iso(t):
    return datetime.fromtimestamp(T0 + t, timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def ev(name, t, job, **fields):
    return {"schema": "v5-event/1", "time": iso(t), "host": "gpu-1", "run_id": RUN, "job_id": job, "event": name,
            **fields}


def attempt(job, start, length, step0):
    """One attempt of `length` seconds: a save every 30 minutes with a 10 s stall, and a step event a minute."""
    out = [ev("job.started", start, job), ev("train.started", start + 1, job, step=step0)]
    for k, t in enumerate(range(60, length, 60), start=1):
        out.append(ev("train.step", start + t, job, step=step0 + k, step_s=1.0, rank=0))
    for t in range(1800, length, 1800):
        out.append(ev("checkpoint.committed", start + t, job, step=step0 + t // 60, branch="main", reason="interval",
                      stall_s=10.0, backpressure_s=0.0, commit_latency_s=60.0, bytes=1000))
    return out


def goodput(first, second, second_ended=False):
    """Attempt 1 runs `first` seconds and exits 75; attempt 2 starts a minute later and has run `second` seconds."""
    events = attempt("1", 0, first, 0)
    events.append(ev("train.exit", first, "1", step=first // 60, code=75, cause="saved_and_stopped"))
    start2 = first + 60
    events += attempt("2", start2, second, first // 60)
    if second_ended:
        events.append(ev("train.exit", start2 + second, "2", step=(first + second) // 60, code=0))
    m, _ = compute(Run(events, RUN, 1800), 1, False, now=T0 + start2 + second)
    return m["Q-19"]


def test_a_running_second_attempt_does_not_page_for_goodput():
    for first, second in ((HOUR, DAY), (HOUR, 10 * DAY), (DAY, 10 * DAY)):
        q19 = goodput(first, second)
        assert q19 > 95, (first, second, q19)
        assert severity(Q19, q19) is None, (first, second, q19)


def test_a_finished_run_is_measured_to_its_last_exit():
    running = goodput(HOUR, DAY)
    finished = goodput(HOUR, DAY, second_ended=True)
    assert abs(finished - running) < 0.1
    assert finished > 95
