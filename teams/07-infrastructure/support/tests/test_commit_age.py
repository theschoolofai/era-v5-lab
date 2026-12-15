"""CK-01 and CK-02 (time since the last commit) give the same values as before, and stay fast on a run of months.

In simple words: watch.py computes the metrics again every 30 s from all the events. The main trainer sends one
`train.step` event a minute (#1871), about 130,000 in 90 days. The old loop looked through every event for every step,
so one check would have taken many minutes by then, and the alert would have come that much later.
"""
import os
import random
import sys
import time
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from metrics.evaluate import Run, compute  # noqa: E402

INTERVAL_S = 600


def event(t, name, run="main", **fields):
    when = datetime.fromtimestamp(1.8e9 + t, timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
    return {"time": when, "run_id": run, "job_id": "1", "event": name, **fields}


def step(t, n, **fields):
    return event(t, "train.step", step=n, loss=1.0, step_s=6.0, first_after_start=False, **fields)


def commit(t, n, run="main"):
    return event(t, "checkpoint.committed", run, step=n, stall_s=1.0, commit_latency_s=5.0, bytes=1)


def direct(run):
    """The definition, as evaluate.py computed it before: for each rank-0 step, look through all the events."""
    worst = 0.0
    for s in run.of("train.step"):
        if s.get("rank", 0) != 0:
            continue
        base = [c["t"] for c in run.of("checkpoint.committed") + run.of("restore.done") if c["t"] <= s["t"]]
        start = run.last_before(s["t"], "train.started")
        if start:
            base.append(start["t"])
        if base:
            worst = max(worst, s["t"] - max(base))
    return worst


def test_the_values_are_the_same_on_random_runs():
    seen = set()
    for seed in range(300):
        rnd = random.Random(seed)
        ev = []
        for n in range(rnd.randrange(0, 60)):
            t = rnd.randrange(0, 40) * rnd.choice((1, 60, 600))       # few different times, so many events tie
            ev.append(rnd.choice((
                step(t, n), step(t, n, rank=0), step(t, n, rank=3), commit(t, n), commit(t, n, run="other"),
                event(t, "train.started", step=n), event(t, "train.started", "other", step=n),
                event(t, "restore.done", step=n))))
        ev.sort(key=lambda e: e["time"])
        run = Run(ev, "main", INTERVAL_S)
        want = direct(run)
        got, _ = compute(run, nodes=3, sim=False)
        assert got["CK-01"] == want / INTERVAL_S, seed
        assert got["CK-02"] == want / 3600 * 3, seed
        seen.add(want > 0)
    assert seen == {True, False}                                      # both a risk and no risk were tried


def test_a_run_of_one_month_is_computed_in_seconds():
    ev = [event(0, "train.started", step=0)]
    for minute in range(1, 30 * 24 * 60 + 1):
        ev.append(step(minute * 60, minute * 10))
        if minute % 10 == 0:
            ev.append(commit(minute * 60 + 5, minute * 10))
    run = Run(ev, "main", INTERVAL_S)
    t0 = time.perf_counter()
    got, _ = compute(run, nodes=1, sim=False)
    took = time.perf_counter() - t0
    assert got["CK-01"] == 1.0                                        # start to the last step before the first commit
    assert took < 15, f"{took:.1f} s for {len(ev)} events"            # the old loop took 156 s on a laptop
