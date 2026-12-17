"""The live watcher's expert-load alarm on the trainer's snapshots (#2062).

The trainer writes expert_load only every --expert-load-every steps (dry run 2: 50). r1_rules.py built AlarmMonitor()
with alarms.py's defaults, moe_gap_steps 1 and moe_patience 1000, and had no option to change them, so the streak reset
at every snapshot and moe_routing could never fire on the main run. The watcher now learns the gap from the first two
rows that carry expert_load (or takes --moe-gap), counts the patience as 1,000 steps of snapshots, and passes --bound and
--indic-* through. Fake metrics, fake clock, no network.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

ALARMS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ALARMS))
from alarms import AlarmMonitor  # noqa: E402
import r1_rules  # noqa: E402
from r1_rules import Watcher, configure_moe  # noqa: E402

T0 = 1_796_000_000.0
EVERY = 50                                    # the trainer's --expert-load-every
HEALTHY = [[0.25, 0.25, 0.25, 0.25]] * 2      # two layers, four experts, balanced
DEAD = [[0.5, 0.5, 0.0, 0.0]] * 2             # two dead experts in each layer


def write(path, last_step, load_at=lambda step: DEAD):
    with open(path, "w", encoding="utf-8") as f:
        for step in range(1, last_step + 1):
            row = {"step": step, "time": T0 + step, "loss_ntp": 3.0, "tokens_per_second": 50_000.0}
            if step % EVERY == 0:
                row["expert_load"] = load_at(step)
            f.write(json.dumps(row) + "\n")


def moe(hits):
    return [h for h in hits if h["rule"] == "moe_routing"]


def test_dead_experts_in_every_snapshot_fire_after_1000_steps_of_snapshots(tmp_path):
    metrics = tmp_path / "metrics.jsonl"
    write(metrics, 999)                       # 19 snapshots: 950 steps of them
    w = Watcher(metrics=metrics)
    assert moe(w.poll(T0 + 999)) == []
    assert (w.monitor.moe_gap_steps, w.monitor.moe_patience) == (EVERY, 20)
    with open(metrics, "a", encoding="utf-8") as f:
        f.write(json.dumps({"step": 1000, "time": T0 + 1000, "loss_ntp": 3.0, "expert_load": DEAD}) + "\n")
    hits = moe(w.poll(T0 + 1000))
    assert sorted(h["layer"] for h in hits) == [0, 1] and all(h["step"] == 1000 for h in hits)


def test_on_main_the_default_monitor_never_fires_on_snapshots(tmp_path):
    """The failure #2062 reports, kept as a control: a monitor with alarms.py's defaults, passed in as it is."""
    metrics = tmp_path / "metrics.jsonl"
    write(metrics, 5000)
    w = Watcher(metrics=metrics, monitor=AlarmMonitor())
    assert moe(w.poll(T0 + 5000)) == []
    assert w.monitor.coverage()["moe_routing"]["status"] == "not_evaluated"


def test_a_healthy_snapshot_resets_the_streak(tmp_path):
    metrics = tmp_path / "metrics.jsonl"
    write(metrics, 1700, load_at=lambda step: HEALTHY if step == 600 else DEAD)
    hits = moe(Watcher(metrics=metrics).poll(T0 + 1700))
    assert sorted({h["step"] for h in hits}) == [1600]   # 11 bad snapshots, the healthy one at 600, then 650 ... 1600: 20


def test_moe_gap_option_sets_the_monitor_at_once():
    w = Watcher(moe_gap=100, moe_patience_steps=1000)
    assert (w.monitor.moe_gap_steps, w.monitor.moe_patience) == (100, 10)
    assert configure_moe(AlarmMonitor(), 7) == 143               # ceil(1000 / 7)
    with pytest.raises(ValueError):
        configure_moe(AlarmMonitor(), 0)


def test_main_passes_bounds_and_indic_options_and_learns_the_gap(tmp_path, monkeypatch, capsys):
    metrics = tmp_path / "metrics.jsonl"
    write(metrics, 1000)
    built = {}
    real = r1_rules.Watcher

    def spy(*a, **k):
        built["w"] = real(*a, **k)
        return built["w"]
    monkeypatch.setattr(r1_rules, "Watcher", spy)
    assert r1_rules.main(["--metrics", str(metrics), "--once", "--no-notify", "--bound", "loss_ntp::2.5",
                          "--indic-target", "0.1", "--indic-window", "20"]) == 0
    m = built["w"].monitor
    assert m.bounds == {"loss_ntp": (None, 2.5), "update_weight_ratio": (None, 1e-2)}   # plus DEFAULT_BOUNDS
    assert m.indic_target == 0.1 and m.indic_window == 20
    assert (m.moe_gap_steps, m.moe_patience) == (EVERY, 20)
    out = [json.loads(l) for l in capsys.readouterr().out.splitlines() if l.startswith("{")]
    assert {h["rule"] for h in out} >= {"moe_routing", "static_bound"}


def test_a_watcher_restarted_from_its_state_keeps_the_options_and_the_learned_gap(tmp_path):
    """#1957's --state rebuilds the monitor from a file: it must come back with --bound / --indic-* and the gap."""
    metrics, state = tmp_path / "metrics.jsonl", tmp_path / "state.json"
    write(metrics, 500)
    options = dict(bounds={"loss_ntp": (None, 2.5)}, indic_window=20)
    first = Watcher(metrics=metrics, state=state, monitor_options=options)
    first.poll(T0 + 500)
    first._save_state()
    again = Watcher(metrics=tmp_path / "none.jsonl", state=state, monitor_options=options)
    m = again.monitor
    assert m.bounds == {"loss_ntp": (None, 2.5)} and m.indic_window == 20
    assert (again.moe_gap, m.moe_gap_steps, m.moe_patience) == (EVERY, EVERY, 20)
