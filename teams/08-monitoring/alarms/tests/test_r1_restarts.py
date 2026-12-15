"""R1 alarms across main-run restarts.

The main run (Team 07's slurm/mainrun.sbatch) gives every attempt a fresh trainer --out:
<out_root>/<run>/<job>.<restart>/train/metrics.jsonl. A restored attempt trains again from its restore step, so the
steps between that checkpoint and the crash are trained a second time; Team 05's train_week2.py starts each attempt's
file empty, and Team 07's drill files also copy the rows up to the restore step. These tests check that the watcher
follows the newest attempt, checks every re-trained step (TSAI's review of #1957: a NaN there was missed), does not
alarm twice on rows that are exact copies, and keeps its alarm memory across its own restart when given a state file.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from r1_rules import Watcher, main  # noqa: E402

T0 = 1_796_000_000.0   # fixed start, Unix seconds (Dec 2026)
STEP_S = 2.0           # one training step every 2 s


def row(step, **m):
    base = {"step": step, "time": T0 + step * STEP_S, "loss_ntp": 3.0 + 0.01 * ((step * 7919) % 13 - 6),
            "tokens_per_second": 50_000.0}
    base.update(m)
    return base


def attempt(run_dir, name, rows):
    """Write one attempt's metrics.jsonl, as the trainer does under <run_dir>/<job>.<restart>/train/."""
    path = Path(run_dir) / name / "train" / "metrics.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return path


def spike_rows(last, spikes=()):
    rows = [row(s) for s in range(1, last + 1)]
    for s in spikes:
        rows[s - 1]["loss_ntp"] = 30.0
    return rows


def rules(hits):
    return [(h["rule"], h["step"]) for h in hits]


def test_follows_the_newest_attempt(tmp_path):
    run = tmp_path / "v5main"
    attempt(run, "42.0", [row(s) for s in range(1, 101)])
    w = Watcher(run_dir=run)
    assert w.poll(T0 + 100 * STEP_S + 5) == []
    attempt(run, "42.1", [row(s) for s in range(1, 151)])          # restored at 100, went on to 150
    assert w.poll(T0 + 150 * STEP_S + 5) == []
    assert w.no_new_step.last_step == 150
    assert rules(w.poll(T0 + 150 * STEP_S + 700)) == [("no_new_step", 150)]


def test_steps_after_a_restart_still_reach_the_row_rules(tmp_path):
    run = tmp_path / "v5main"
    attempt(run, "42.0", [row(s) for s in range(1, 251)])
    w = Watcher(run_dir=run)
    w.poll(T0 + 250 * STEP_S)
    attempt(run, "42.1", [row(s) for s in range(1, 300)] + [row(300, loss_ntp="nan")])
    assert rules(w.poll(T0 + 300 * STEP_S + 60)) == [("non_finite", 300)]


def test_copied_rows_do_not_alarm_twice(tmp_path):
    run = tmp_path / "v5main"
    attempt(run, "42.0", spike_rows(520, spikes=[500]))
    w = Watcher(run_dir=run)
    assert rules(w.poll(T0 + 520 * STEP_S)) == [("spike_score", 500)]
    attempt(run, "42.1", spike_rows(600, spikes=[500, 580]))      # rows 1..520 copied, spike 500 included
    assert rules(w.poll(T0 + 600 * STEP_S)) == [("spike_score", 580)]


def test_retrained_steps_after_a_restore_are_checked(tmp_path):
    """TSAI's reproduction on #1957: attempt 0 trains to step 34 and dies; attempt 1 restores the step-23 checkpoint and
    trains 24..80 in a fresh file. Step 30 is trained again and goes NaN: the alarm must fire."""
    run = tmp_path / "v5main"
    attempt(run, "42.0", [row(s) for s in range(1, 35)])
    w = Watcher(run_dir=run)
    assert w.poll(T0 + 34 * STEP_S) == []
    later = 600.0                                                  # the requeue took 10 minutes
    retrained = [row(s, time=T0 + later + s * STEP_S) for s in range(24, 81)]
    retrained[30 - 24]["loss_ntp"] = "nan"
    attempt(run, "42.1", retrained)
    assert ("non_finite", 30) in rules(w.poll(T0 + later + 80 * STEP_S))


def test_a_retrained_row_is_checked_but_an_exact_copy_is_not(tmp_path):
    run = tmp_path / "v5main"
    attempt(run, "42.0", [row(s) for s in range(1, 35)])
    w = Watcher(run_dir=run)
    seen = []
    orig = w.monitor.step
    w.monitor.step = lambda step, **m: seen.append(step) or orig(step, **m)
    w.poll(T0 + 34 * STEP_S)
    copied = [row(s) for s in range(1, 24)]                        # byte-for-byte copies of 1..23
    retrained = [row(s, time=T0 + 600 + s * STEP_S) for s in range(24, 41)]
    attempt(run, "42.1", copied + retrained)
    w.poll(T0 + 600 + 40 * STEP_S)
    assert seen == list(range(1, 35)) + list(range(24, 41))


def test_attempts_are_ordered_by_number_not_by_name(tmp_path):
    run = tmp_path / "v5main"
    attempt(run, "42.9", [row(s) for s in range(1, 11)])
    attempt(run, "42.10", [row(s) for s in range(1, 21)])
    attempt(run, "41.99", [row(s) for s in range(1, 31)])
    (run / "notes").mkdir()
    w = Watcher(run_dir=run)
    w.poll(T0 + 100)
    assert w.no_new_step.last_step == 20
    attempt(run, "43.0", [row(s) for s in range(1, 41)])            # a new Slurm job outranks every restart
    w.poll(T0 + 100)
    assert w.no_new_step.last_step == 40


def test_an_attempt_without_metrics_yet_is_not_followed(tmp_path):
    run = tmp_path / "v5main"
    attempt(run, "42.0", [row(s) for s in range(1, 51)])
    (run / "42.1" / "nccl_trace").mkdir(parents=True)                # the job made the folder; no trainer row yet
    w = Watcher(run_dir=run)
    w.poll(T0 + 50 * STEP_S)
    assert w.no_new_step.last_step == 50


def test_state_file_keeps_alarm_memory_across_a_watcher_restart(tmp_path):
    run, state = tmp_path / "v5main", tmp_path / "watch_state.json"
    attempt(run, "42.0", spike_rows(520, spikes=[500]))
    first = Watcher(run_dir=run, state=state)
    assert rules(first.poll(T0 + 520 * STEP_S)) == [("spike_score", 500)]
    assert json.loads(state.read_text(encoding="utf-8"))["last_step"] == 520

    attempt(run, "42.1", spike_rows(600, spikes=[500, 580]))      # the job restarted: a new watcher process
    second = Watcher(run_dir=run, state=state)
    assert rules(second.poll(T0 + 600 * STEP_S)) == [("spike_score", 580)]


def test_state_file_keeps_a_fired_stall_alarm_quiet(tmp_path):
    run, state = tmp_path / "v5main", tmp_path / "watch_state.json"
    attempt(run, "42.0", [row(s) for s in range(1, 101)])
    first = Watcher(run_dir=run, state=state)
    assert rules(first.poll(T0 + 100 * STEP_S + 700)) == [("no_new_step", 100)]
    second = Watcher(run_dir=run, state=state)                       # same stall, new watcher: no second page
    assert second.poll(T0 + 100 * STEP_S + 800) == []


def test_state_file_lets_a_new_watcher_check_retrained_steps(tmp_path):
    """A watcher restarted with --state for the next attempt still checks the re-trained steps (TSAI's case)."""
    run, state = tmp_path / "v5main", tmp_path / "watch_state.json"
    attempt(run, "42.0", [row(s) for s in range(1, 35)])
    Watcher(run_dir=run, state=state).poll(T0 + 34 * STEP_S)
    retrained = [row(s, time=T0 + 600 + s * STEP_S) for s in range(24, 81)]
    retrained[30 - 24]["loss_ntp"] = "nan"
    attempt(run, "42.1", retrained)
    assert ("non_finite", 30) in rules(Watcher(run_dir=run, state=state).poll(T0 + 600 + 80 * STEP_S))


def test_a_bad_state_file_starts_fresh(tmp_path):
    run, state = tmp_path / "v5main", tmp_path / "watch_state.json"
    attempt(run, "42.0", spike_rows(520, spikes=[500]))
    state.write_text("{not json", encoding="utf-8")
    assert rules(Watcher(run_dir=run, state=state).poll(T0 + 520 * STEP_S)) == [("spike_score", 500)]


def test_cli_run_dir_prints_alarms_and_writes_state(tmp_path, capsys):
    run, state = tmp_path / "v5main", tmp_path / "watch_state.json"
    attempt(run, "42.0", spike_rows(520, spikes=[500]))
    assert main(["--run-dir", str(run), "--state", str(state), "--once", "--no-notify"]) == 0
    lines = [json.loads(x) for x in capsys.readouterr().out.splitlines() if x.strip()]
    assert [(x["rule"], x["step"]) for x in lines if x["rule"] == "spike_score"] == [("spike_score", 500)]
    assert json.loads(state.read_text(encoding="utf-8"))["schema"] == "v5-r1-watch/1"


def test_team07_kill_drill_attempts(tmp_path):
    """Team 07's kill-drill rehearsal (1 Dec): attempt 0 reached step 34; attempt 1 restored step 23, copied rows
    0..23 as they were, trained 24..34 again and went on to 80. The re-trained rows came out byte-identical (the drill
    is deterministic), so they were already checked once: steps 0..80 reach the rules once each. A re-trained row
    that differs is checked again (test_a_retrained_row_is_checked_but_an_exact_copy_is_not)."""
    drill = HERE.parents[2] / "07-infrastructure" / "jobs" / "mainrun_drill_rehearsal" / "evidence"
    run = tmp_path / "rehearsal-1"
    for i in (0, 1):
        dst = run / f"7.{i}" / "train"
        dst.mkdir(parents=True)
        (dst / "metrics.jsonl").write_bytes((drill / f"attempt{i}" / "metrics.jsonl").read_bytes())
    w = Watcher(run_dir=run)
    seen = []
    orig = w.monitor.step
    w.monitor.step = lambda step, **m: seen.append(step) or orig(step, **m)
    w.poll(T0)
    assert w.metrics.attempt == "7.1"
    assert seen == list(range(0, 81))
