"""CK-21: a save that started and has neither committed nor failed pages someone (#1935).

At the end of training the final save runs after the last step. CK-01 (time since the last commit) is measured at
train.step events, so it stops rising there, and when the final upload hangs the events stop at
checkpoint.started. Nothing else alerts. CK-21 is the age of the oldest open save: from its checkpoint.started to
a checkpoint.committed or checkpoint.failed for the same step, or to the end of the attempt (job.ended,
train.exit) or the start of a new one (job.started, train.started, restore.done). metrics/watch.py measures it to
the clock; metrics/evaluate.py, a report after the fact, to the last event.

The first tests build the events by hand. The last one runs the real Checkpointer on the folder store with the
step-4 upload blocked, as the test in #1932 does, and reads the events it writes.

    cd teams/07-infrastructure/support/tests && python -m pytest test_open_save_alert.py -q
"""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
import time
from datetime import datetime, timezone
from unittest import mock

import pytest
import yaml

HERE = Path(__file__).resolve().parent
TEAM7 = HERE.parents[1]
sys.path[:0] = [str(TEAM7), str(HERE.parent / "simulation")]
from common.events import read_all  # noqa: E402
from metrics.evaluate import CATALOG, Run, compute, severity  # noqa: E402

RUN = "v5main"
T0 = 1_765_000_000.0
CK21 = next(m for m in yaml.safe_load(open(CATALOG, encoding="utf-8"))["metrics"] if m["id"] == "CK-21")


def iso(t):
    return datetime.fromtimestamp(t, timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def ev(name, t, base=T0, **fields):
    return {"schema": "v5-event/1", "time": iso(base + t), "host": "gpu-1", "run_id": RUN, "job_id": "7",
            "event": name, **fields}


def committed(step, t, base=T0):
    return ev("checkpoint.committed", t, base, step=step, branch="main", reason="interval", stall_s=1.0,
              backpressure_s=0.0, commit_latency_s=60.0, bytes=1000)


def training(base=T0):
    """One attempt: steps every 10 s from 10 s to 600 s (steps 1 to 60); the interval save of step 30 commits."""
    out = [ev("job.started", 0, base), ev("train.started", 1, base)]
    out += [ev("train.step", 10 * s, base, step=s, step_s=1.0, rank=0) for s in range(1, 61)]
    out += [ev("checkpoint.started", 300, base, step=30, reason="interval", branch="main"), committed(30, 360, base)]
    return out


def final_save(base=T0):
    return ev("checkpoint.started", 605, base, step=60, reason="final", branch="main")


def metrics(events, now=None):
    m, detail = compute(Run([dict(e) for e in events], RUN, 600), 2, False, now=None if now is None else T0 + now)
    return m["CK-21"], m, detail


# ------------------------------------------------------------------ the case of #1935
def test_a_final_save_that_hangs_pages_while_ck01_stays_flat():
    events = training() + [final_save()]
    after_700, m700, _ = metrics(events, 605 + 700)
    after_1260, m1260, detail = metrics(events, 605 + 1260)
    assert (after_700, severity(CK21, after_700)) == (700, "medium")
    assert (after_1260, severity(CK21, after_1260)) == (1260, "high")
    open_save, = detail["checkpoint"]["open_saves"]
    assert (open_save["step"], open_save["reason"], open_save["job_id"]) == (60, "final", "7")
    assert m700["CK-01"] == m1260["CK-01"]               # CK-01 is measured at steps: it does not see the hang


def test_control_a_final_save_that_commits_is_not_open():
    value, _, detail = metrics(training() + [final_save(), committed(60, 700)], 605 + 1260)
    assert value == 0 and severity(CK21, value) is None and detail["checkpoint"]["open_saves"] == []


@pytest.mark.parametrize("end", [
    ev("checkpoint.failed", 700, step=60, cause="UploadTimeout"),   # #1946: wait() gives up
    ev("job.ended", 700, exit=75),                                   # #1970: the final-save watchdog exits 75
    ev("train.exit", 700, code=75),
    ev("job.started", 700),                                          # a requeue: the old process is gone
    ev("train.started", 700),
    ev("restore.done", 700, step=30),
])
def test_a_save_ends_with_its_outcome_or_its_attempt(end):
    value, _, _ = metrics(training() + [final_save(), end], 605 + 1260)
    assert value == 0


def test_an_outcome_for_another_step_does_not_close_the_save():
    value, _, _ = metrics(training() + [final_save(), ev("checkpoint.failed", 700, step=59, cause="nvme_full")],
                          605 + 1260)
    assert value == 1260


def test_no_save_yet_is_not_computed():
    value, _, _ = metrics([e for e in training() if not e["event"].startswith("checkpoint.")], 2000)
    assert value is None


def test_a_report_after_the_fact_measures_to_the_last_event():
    """evaluate.py has no clock: a hang shows only when other events came after it (an interval upload that hangs
    while training goes on); a final save that hangs is the last event, so only watch.py sees it."""
    interval = [e for e in training() if not (e["event"] == "train.step" and e["step"] > 45)]
    interval += [ev("checkpoint.started", 455, step=45, reason="interval", branch="main")]
    interval += [ev("train.step", 10 * s, step=s, step_s=1.0, rank=0) for s in range(46, 61)]
    assert metrics(interval)[0] == 600 - 455
    assert metrics(training() + [final_save()])[0] == 0


# ------------------------------------------------------------------ the live watcher pages
def test_watch_pages_a_final_save_that_hangs(tmp_path):
    events, out = tmp_path / "events", tmp_path / "alerts"
    events.mkdir()
    base = time.time() - 605 - 1300                     # the final save started 1300 s ago
    with open(events / "gpu-1-1.jsonl", "w") as f:
        for e in training(base) + [final_save(base)]:
            f.write(json.dumps(e) + "\n")
    p = subprocess.run([sys.executable, str(TEAM7 / "metrics" / "watch.py"), "--events", str(events), "--run", RUN,
                        "--interval-s", "600", "--once"], capture_output=True, text=True, timeout=120,
                       env={**os.environ, "V5_EVENTS_DIR": str(out), "V5_ALERT_WEBHOOK": ""})
    assert p.returncode == 0, p.stderr
    alerts = [json.loads(line) for line in p.stdout.splitlines() if line.startswith("{")]
    ck21 = [a for a in alerts if a["id"] == "CK-21"]
    assert len(ck21) == 1 and ck21[0]["severity"] == "high" and ck21[0]["value"] >= 1300, alerts
    fired = [e for e in read_all(str(out)) if e["event"] == "alert.fired" and e["id"] == "CK-21"]
    assert fired and fired[0]["page"] is True


# ------------------------------------------------------------------ the real Checkpointer's events
def test_the_checkpointers_events_for_a_stuck_upload_open_a_save():
    """The scenario of #1935 with the real save path: step 2 commits; the step-4 upload blocks in put_file."""
    torch = pytest.importorskip("torch")
    from ckpt.ckpt import Checkpointer
    from trainer.tiny import SyntheticLoader, TinyLM, lm_loss, make_probe_fn

    def train(model, optim, loader, n):
        for _ in range(n):
            ntp, mtp = lm_loss(model, loader.next())
            optim.zero_grad(set_to_none=True)
            (ntp + 0.0 * mtp).backward()
            optim.step()

    with TemporaryDirectory() as tmp:
        events = os.path.join(tmp, "events")
        entered, release = threading.Event(), threading.Event()
        with mock.patch.dict(os.environ, {"V5_EVENTS_DIR": events, "V5_ASYNC_SAVE": "0", "RUN_ID": "stuck"}):
            cp = Checkpointer("stuck", os.path.join(tmp, "nvme"), os.path.join(tmp, "store"), seed=1234,
                              upload_timeout_s=60)
            store_cls = type(cp.store)
            real_put = store_cls.put_file

            def put_file(self, src, key):
                if "step_00000004" in key:
                    entered.set()
                    release.wait(120)                   # a store that does not answer
                return real_put(self, src, key)

            model = TinyLM(1234)
            optim, loader, probe = torch.optim.AdamW(model.parameters(), lr=1e-3), SyntheticLoader(1234, 8, 0, 1), \
                make_probe_fn(1234)
            assert cp.restore(model, optim, loader, probe) is None
            with mock.patch.object(store_cls, "put_file", put_file):
                train(model, optim, loader, 2)
                cp.save(2, model, optim, loader, probe)
                assert cp.wait()
                train(model, optim, loader, 2)
                cp.save(4, model, optim, loader, probe, reason="final")
                waiter = threading.Thread(target=cp.wait, daemon=True)
                waiter.start()
                assert entered.wait(60), "the step-4 upload never reached put_file"
                stuck = read_all(events)
                started = [e for e in stuck if e["event"] == "checkpoint.started" and e["step"] == 4]
                release.set()
                waiter.join(120)
            done = read_all(events)
    assert len(started) == 1
    t_start = datetime.fromisoformat(started[0]["time"].replace("Z", "+00:00")).timestamp()
    m, detail = compute(Run(stuck, "stuck", 600), 1, False, now=t_start + 1300)
    assert m["CK-21"] >= 1300 - 1 and severity(CK21, m["CK-21"]) == "high"
    assert [o["step"] for o in detail["checkpoint"]["open_saves"]] == [4]
    assert [e["step"] for e in done if e["event"] == "checkpoint.committed"] == [2, 4]   # released: it commits
    m, _ = compute(Run(done, "stuck", 600), 1, False, now=t_start + 1300)
    assert m["CK-21"] == 0
