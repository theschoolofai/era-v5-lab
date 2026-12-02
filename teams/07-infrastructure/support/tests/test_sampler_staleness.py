"""H-25, "sampler silent": a node whose sampler wrote no system sample for 3 x its interval, while a job is running.

In simple words: `metrics/sysmon.py` leaves a small heartbeat file per node (common/sampler_beat.py). These tests check
the file helpers, the rule in `metrics/evaluate.py` (when is a node silent, and when must it NOT be called silent), the
alert round in `metrics/watch.py` (once per episode, again after a recovery or when another node joins), and both
entry points end to end.
"""
import json
import os
import sys
from datetime import datetime, timezone

import pytest
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
SUB = os.path.join(HERE, "..", "..")
sys.path.insert(0, SUB)
from common import sampler_beat as heartbeat  # noqa: E402
from common.events import SCHEMA, read_all  # noqa: E402
from metrics import evaluate, watch  # noqa: E402
from metrics.evaluate import Run, compute, severity  # noqa: E402

CAT = yaml.safe_load(open(os.path.join(SUB, "metrics", "catalog.yaml")))
H25 = next(m for m in CAT["metrics"] if m["id"] == "H-25")
T0 = 1_800_000_000.0                                              # a start time; every other time is relative to it


def iso(t):
    return datetime.fromtimestamp(t, timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def ev(t, name, run="r", **f):
    return {"schema": SCHEMA, "time": iso(t), "host": "h", "run_id": run, "job_id": "1", "event": name, **f}


def beat(t, node="node-0", run="r", interval=10.0):
    return {"schema": heartbeat.SCHEMA, "run_id": run, "node_id": node, "time": iso(t), "t": t,
            "interval_s": interval, "gpus": 1, "errors": 0}


def judge(events, beats, now, grace=0.0):
    run = Run(events, "r", 1800)
    m, detail = compute(run, 1, False, beats=beats, now=now, beat_grace_s=grace)
    return m["H-25"], detail["sampler_staleness"]


RUNNING = [ev(T0, "job.started")]


# --- the catalog entry --------------------------------------------------------------------------------------------

def test_the_threshold_is_three_intervals_and_medium_only():
    assert (H25["low"], H25["medium"], H25["high"], H25["direction"]) == (None, 3, None, "above")
    assert severity(H25, 2.9) is None and severity(H25, 3.0) == "medium" and severity(H25, 500.0) == "medium"
    assert H25["sim"] is False                                      # the Docker drills do not run the sampler


# --- the heartbeat file ---------------------------------------------------------------------------------------------

def test_write_then_read_a_beat(tmp_path):
    path = heartbeat.write_beat(str(tmp_path), "dryrun5", "node-0", 10.0, gpus=2, errors=1)
    assert os.path.basename(path) == "sysmon-dryrun5-node-0.alive"
    assert os.listdir(tmp_path) == ["sysmon-dryrun5-node-0.alive"]  # no .tmp left behind
    (b,) = heartbeat.read_beats(str(tmp_path))
    assert (b["run_id"], b["node_id"], b["interval_s"], b["gpus"], b["errors"]) == ("dryrun5", "node-0", 10.0, 2, 1)
    assert abs(b["t"] - datetime.now(timezone.utc).timestamp()) < 5     # the writer's own clock, now


def test_a_second_write_replaces_the_first_and_odd_names_are_made_safe(tmp_path):
    heartbeat.write_beat(str(tmp_path), "run/1 x", "node-0", 10.0)
    first = heartbeat.read_beats(str(tmp_path))[0]["t"]
    heartbeat.write_beat(str(tmp_path), "run/1 x", "node-0", 10.0)
    beats = heartbeat.read_beats(str(tmp_path))
    assert len(beats) == 1 and beats[0]["t"] >= first and beats[0]["run_id"] == "run/1 x"   # the content keeps the real id
    assert os.listdir(tmp_path) == ["sysmon-run_1_x-node-0.alive"]                        # the file name does not


def test_unreadable_files_and_other_files_are_skipped(tmp_path):
    (tmp_path / "sysmon-r-node-0.alive").write_text('{"schema": "v5-sysmon-beat/1", "run_id": "r", "node_id"')   # torn
    (tmp_path / "sysmon-r-node-1.alive").write_text(json.dumps({"schema": "other/1", "time": iso(T0)}))
    (tmp_path / "sysmon-r-node-2.alive").write_text(json.dumps({"schema": heartbeat.SCHEMA, "run_id": "r", "node_id": "n",
                                                                "time": iso(T0), "interval_s": 0}))      # a zero interval
    (tmp_path / "x.jsonl").write_text("{}\n")
    (tmp_path / "sysmon-r-node-3.alive.123.tmp").write_text("{}")
    assert heartbeat.read_beats(str(tmp_path)) == []
    assert heartbeat.read_beats(str(tmp_path / "missing")) == []
    assert heartbeat.read_beats(None) == []


def test_event_readers_do_not_see_a_heartbeat(tmp_path):
    heartbeat.write_beat(str(tmp_path), "r", "node-0", 10.0)
    assert read_all(str(tmp_path)) == []                           # events.py reads *.jsonl only (so does Team 08's loader)


# --- the rule: when a node is silent --------------------------------------------------------------------------------

def test_a_node_is_silent_from_three_intervals():
    just_under, s = judge(RUNNING, [beat(T0 + 5)], now=T0 + 5 + 29.0)
    assert just_under == pytest.approx(2.9) and severity(H25, just_under) is None
    at, s = judge(RUNNING, [beat(T0 + 5)], now=T0 + 5 + 31.0)
    assert at == pytest.approx(3.1) and severity(H25, at) == "medium" and set(s) == {"node-0"}


def test_the_ratio_uses_each_nodes_own_interval():
    value, s = judge(RUNNING, [beat(T0 + 5, "node-0", interval=10.0), beat(T0 + 5, "node-1", interval=60.0)], now=T0 + 5 + 45)
    assert s == {"node-0": pytest.approx(4.5), "node-1": pytest.approx(0.75)} and value == pytest.approx(4.5)


def test_one_dead_node_among_two_is_named():
    value, s = judge(RUNNING, [beat(T0 + 60, "node-0"), beat(T0 + 6, "node-1")], now=T0 + 67)
    assert s["node-0"] == pytest.approx(0.7) and s["node-1"] == pytest.approx(6.1) and value == pytest.approx(6.1)


def test_no_judgement_when_no_job_is_running():
    ended = RUNNING + [ev(T0 + 100, "job.ended", exit=0)]
    assert judge(ended, [beat(T0 + 90)], now=T0 + 5000) == (None, {})              # a finished run is not "silent"
    assert judge(RUNNING + [ev(T0 + 100, "train.exit", code=75)], [beat(T0 + 90)], now=T0 + 5000)[0] is None
    assert judge(RUNNING + [ev(T0 + 100, "supervisor.done")], [beat(T0 + 90)], now=T0 + 5000)[0] is None
    assert judge([], [beat(T0)], now=T0 + 5000)[0] is None                         # no start event at all


def test_a_new_attempt_is_judged_again_but_only_on_its_own_heartbeats():
    attempts = RUNNING + [ev(T0 + 100, "job.ended", exit=75), ev(T0 + 190, "job.started")]
    assert judge(attempts, [beat(T0 + 95)], now=T0 + 200)[0] is None   # the old process' heartbeat: not this attempt's
    value, _ = judge(attempts, [beat(T0 + 192)], now=T0 + 230)
    assert value == pytest.approx(3.8)                                  # the new sampler wrote once, then went silent


def test_a_node_that_never_wrote_a_heartbeat_is_not_judged():
    assert judge(RUNNING, [], now=T0 + 9999) == (None, {})              # never started is a launch problem, not a dead sampler


def test_another_runs_heartbeat_is_ignored():
    assert judge(RUNNING, [beat(T0 + 5, run="other")], now=T0 + 500)[0] is None


def test_the_shipping_delay_is_taken_off():
    value, _ = judge(RUNNING, [beat(T0 + 5)], now=T0 + 5 + 35, grace=10.0)
    assert value == pytest.approx(2.5) and severity(H25, value) is None


def test_a_clock_a_little_ahead_is_not_a_negative_age():
    assert judge(RUNNING, [beat(T0 + 50)], now=T0 + 45)[0] == 0.0


def test_without_beats_the_metric_is_not_computed():
    run = Run(list(RUNNING), "r", 1800)
    m, detail = compute(run, 1, False)                                 # an old caller: no beats argument
    assert m["H-25"] is None and detail["sampler_staleness"] == {}


# --- a node whose sampler lacks a package --------------------------------------------------------------------------

class _OneGpu:
    """Stands in for `sysmon.Gpus`: one GPU with one reading, or none."""
    def __init__(self, n=1):
        self.handles = list(range(n))

    def read(self):
        return [({"index": i}, {"util": 5.0}) for i in self.handles]


def _run_sampler(tmp_path, monkeypatch, gpus):
    from metrics import sysmon
    monkeypatch.setitem(sys.modules, "psutil", None)              # `import psutil` fails, as on a node without it
    monkeypatch.setattr(sysmon, "Gpus", lambda: gpus)
    events, out = tmp_path / "events", tmp_path / "sys.jsonl"
    assert sysmon.main(["--run-id", "r", "--events", str(events), "--out", str(out), "--interval-s", "0.05",
                        "--count", "2"]) == 0
    rows = [json.loads(x) for x in out.read_text().splitlines()] if out.exists() else []
    return events, rows


def test_a_node_without_psutil_still_beats_from_its_gpu_rows_so_h25_does_not_alert(tmp_path, monkeypatch):
    """Not what an operator wants to find out late: no CPU, disk or network rows, yet the node looks alive to H-25.
    `mainrun.sbatch` says so in the job log; this test pins the behaviour that text describes."""
    events, rows = _run_sampler(tmp_path, monkeypatch, _OneGpu())
    assert rows and {x["event"] for x in rows} == {"gpu_sample"}
    (b,) = heartbeat.read_beats(str(events))
    value, nodes = judge([ev(b["t"] - 100, "job.started")], [b], now=b["t"] + 0.01)   # a job running since before the beat; 0.2 x the 0.05 s interval
    assert value is not None and severity(H25, value) is None and set(nodes) == {"node-0"}


def test_a_node_with_neither_package_writes_no_beat_and_h25_has_nothing_to_judge(tmp_path, monkeypatch):
    events, rows = _run_sampler(tmp_path, monkeypatch, _OneGpu(0))
    assert rows == [] and heartbeat.read_beats(str(events)) == []
    assert judge(RUNNING, [], now=T0 + 600)[0] is None


# --- the alert round ------------------------------------------------------------------------------------------------

def rounds(steps):
    """Run `round_alerts` over (metric value, per-node ratios) steps; returns the alerts of each round."""
    state, known, out = {}, {}, []
    for value, nodes in steps:
        m = {"H-25": value}
        out.append(watch.round_alerts(CAT, m, {"sampler_staleness": nodes}, 1.0, state, known))
    return out


def test_one_alert_per_episode_naming_the_silent_node():
    r = rounds([(0.5, {"node-0": 0.5}), (3.4, {"node-0": 3.4}), (7.0, {"node-0": 7.0})])
    assert r[0] == [] and r[2] == []                                   # not before 3, and not again in the same episode
    (alert,) = r[1]
    assert alert["id"] == "H-25" and alert["severity"] == "medium" and alert["nodes"] == {"node-0": 3.4}
    assert "Nodes: node-0 (3.4 x interval)" in watch.message(alert) and "What to do:" in watch.message(alert)


def test_the_alert_fires_again_after_a_recovery():
    r = rounds([(4.0, {"node-0": 4.0}), (0.4, {"node-0": 0.4}), (None, {}), (4.0, {"node-0": 4.0})])
    assert [len(x) for x in r] == [1, 0, 0, 1]


def test_another_node_going_silent_is_a_new_alert():
    r = rounds([(4.0, {"node-0": 4.0, "node-1": 0.2}), (5.0, {"node-0": 5.0, "node-1": 3.2}), (6.0, {"node-0": 6.0, "node-1": 4.0})])
    assert [len(x) for x in r] == [1, 1, 0]
    assert sorted(r[1][0]["nodes"]) == ["node-0", "node-1"]


def test_a_node_that_recovers_and_dies_again_while_another_stays_silent_is_a_new_alert():
    both = {"node-0": 4.0, "node-1": 4.0}
    r = rounds([(4.0, both),
                (5.0, {"node-0": 0.5, "node-1": 5.0}),          # node-0 is back, node-1 is still silent: nothing new
                (6.0, {"node-0": 0.4, "node-1": 6.0}),
                (6.0, {"node-0": 3.5, "node-1": 7.0}),          # node-0 is silent again: a new episode for that node
                (7.0, {"node-0": 4.5, "node-1": 8.0})])         # same two nodes as the round before: no repeat
    assert [len(x) for x in r] == [1, 0, 0, 1, 0]
    assert sorted(r[0][0]["nodes"]) == ["node-0", "node-1"] and sorted(r[3][0]["nodes"]) == ["node-0", "node-1"]


def test_a_node_flapping_around_the_threshold_alerts_each_time_it_goes_silent():
    r = rounds([(3.1, {"node-0": 3.1}), (2.9, {"node-0": 2.9}), (3.1, {"node-0": 3.1}), (3.2, {"node-0": 3.2})])
    assert [len(x) for x in r] == [1, 0, 1, 0]                       # a known cost of the fix; --beat-grace-s removes it


def test_other_metrics_keep_their_once_only_behaviour():
    state, known, fired = {}, {}, []
    for v in (0, 2, 2, 0, 2):                                          # CK-03 high at 2 failed saves; it never re-arms
        fired.append(len(watch.round_alerts(CAT, {"CK-03": v}, {}, 1.0, state, known)))
    assert fired == [0, 1, 0, 0, 0]


# --- the entry points, end to end ---------------------------------------------------------------------------------

def stale_folder(tmp_path, age_s, job_ended=False):
    """An events folder: a job started a while ago, one node whose last heartbeat is `age_s` old."""
    now = datetime.now(timezone.utc).timestamp()
    d = tmp_path / "events"
    d.mkdir(parents=True)
    with open(d / "h-1.jsonl", "w") as f:
        f.write(json.dumps(ev(now - 600, "job.started")) + "\n")
        if job_ended:
            f.write(json.dumps(ev(now - 300, "job.ended", exit=0)) + "\n")
    rec = {"schema": heartbeat.SCHEMA, "run_id": "r", "node_id": "node-1", "time": iso(now - age_s), "interval_s": 10.0,
           "gpus": 1, "errors": 0}
    (d / "sysmon-r-node-1.alive").write_text(json.dumps(rec) + "\n")
    return d


def run_watch(monkeypatch, capsys, d, *extra):
    monkeypatch.setenv("V5_EVENTS_DIR", str(d))                        # alert.fired events go here too
    monkeypatch.delenv("V5_ALERT_WEBHOOK", raising=False)
    monkeypatch.setattr(sys, "argv", ["watch.py", "--events", str(d), "--run", "r", "--once", *extra])
    assert watch.main() == 0
    return [json.loads(x) for x in capsys.readouterr().out.splitlines() if x.startswith("{")]


def test_watch_pages_a_silent_sampler(tmp_path, monkeypatch, capsys):
    alerts = run_watch(monkeypatch, capsys, stale_folder(tmp_path, age_s=61))
    (a,) = [x for x in alerts if x["id"] == "H-25"]
    assert a["severity"] == "medium" and list(a["nodes"]) == ["node-1"] and a["nodes"]["node-1"] >= 6.0
    fired = [e for e in read_all(str(tmp_path / "events")) if e["event"] == "alert.fired" and e["id"] == "H-25"]
    assert len(fired) == 1 and fired[0]["page"] is False              # medium is not paged at night


def test_watch_is_quiet_for_a_fresh_heartbeat_a_finished_job_and_a_known_delay(tmp_path, monkeypatch, capsys):
    assert not [x for x in run_watch(monkeypatch, capsys, stale_folder(tmp_path / "a", age_s=8)) if x["id"] == "H-25"]
    assert not [x for x in run_watch(monkeypatch, capsys, stale_folder(tmp_path / "b", age_s=61, job_ended=True))
                if x["id"] == "H-25"]
    assert not [x for x in run_watch(monkeypatch, capsys, stale_folder(tmp_path / "c", age_s=61), "--beat-grace-s", "40")
                if x["id"] == "H-25"]


def test_the_report_flags_a_run_that_stopped_while_a_sampler_was_silent(tmp_path, monkeypatch):
    d = tmp_path / "events"
    d.mkdir()
    now = datetime.now(timezone.utc).timestamp()
    with open(d / "h-1.jsonl", "w") as f:           # the run is still going at its last event, 90 s after the last heartbeat
        for e in (ev(now - 600, "job.started"), ev(now - 100, "train.step", step=1, loss=1.0, step_s=1.0)):
            f.write(json.dumps(e) + "\n")
    rec = {"schema": heartbeat.SCHEMA, "run_id": "r", "node_id": "node-0", "time": iso(now - 190), "interval_s": 10.0,
           "gpus": 1, "errors": 0}
    (d / "sysmon-r-node-0.alive").write_text(json.dumps(rec) + "\n")
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["evaluate.py", "--events", str(d), "--out", str(out), "--run", "r"])
    assert evaluate.main() == 0
    metrics = json.load(open(out / "metrics.json"))
    assert metrics["H-25"]["computed"] and metrics["H-25"]["severity"] == "medium"
    assert metrics["H-25"]["value"] == pytest.approx(9.0, abs=0.2)     # 90 s between the heartbeat and the last event, 10 s interval
