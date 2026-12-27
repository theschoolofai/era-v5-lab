"""The main-run watcher warns when update_weight_ratio runs away (private panel 24's alarm).

Team 05's trainer writes update_weight_ratio on --expert-load-every steps (#2096). r1_rules.py adds a default
static_bound for it (DEFAULT_BOUNDS: above 1e-2 warns, no lower side), so the main run needs no extra flag.
No network, no GPU.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import pytest

ALARMS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ALARMS))
from r1_rules import DEFAULT_BOUNDS, main  # noqa: E402


def rows(path, ratios):
    """One training row per step; a None ratio is a step the trainer did not sample (no key at all)."""
    now = time.time()
    with open(path, "w", encoding="utf-8") as f:
        for step, ratio in enumerate(ratios, start=1):
            r = {"step": step, "time": now, "loss_ntp": 3.0, "tokens_per_second": 50_000.0}
            if ratio is not None:
                r["update_weight_ratio"] = ratio
            f.write(json.dumps(r) + "\n")


def alarms(metrics, capsys, *flags):
    assert main(["--metrics", str(metrics), "--once", "--no-notify", *flags]) == 0
    return [json.loads(x) for x in capsys.readouterr().out.splitlines()]


def test_default_bound_is_upper_side_only():
    assert DEFAULT_BOUNDS == {"update_weight_ratio": (None, 1e-2)}


def test_a_runaway_ratio_warns_once_at_the_crossing(tmp_path, capsys):
    metrics = tmp_path / "metrics.jsonl"
    rows(metrics, [1e-3, None, 2e-3, 0.03, 0.05, None, 0.04])
    hits = alarms(metrics, capsys)
    assert [(h["rule"], h["step"], h["metric"], h["severity"]) for h in hits] == [
        ("static_bound", 4, "update_weight_ratio", "warn")]
    assert hits[0]["bound"] == 1e-2


def test_it_warns_again_after_the_ratio_comes_back(tmp_path, capsys):
    metrics = tmp_path / "metrics.jsonl"
    rows(metrics, [0.02, 1e-3, 0.02])
    assert [h["step"] for h in alarms(metrics, capsys)] == [1, 3]


def test_warmup_near_zero_and_normal_ratios_are_quiet(tmp_path, capsys):
    metrics = tmp_path / "metrics.jsonl"
    rows(metrics, [0.0, 1e-9, 1e-6, 1e-4, 1e-3, 5e-3, 1e-2, None])
    assert alarms(metrics, capsys) == []


def test_a_bound_flag_replaces_the_default(tmp_path, capsys):
    metrics = tmp_path / "metrics.jsonl"
    rows(metrics, [0.03, 0.06])
    hits = alarms(metrics, capsys, "--bound", "update_weight_ratio::0.05")
    assert [(h["step"], h["bound"]) for h in hits] == [(2, 0.05)]


def test_other_bound_flags_keep_the_default(tmp_path, capsys):
    metrics = tmp_path / "metrics.jsonl"
    rows(metrics, [0.03])
    hits = alarms(metrics, capsys, "--bound", "gpu_alloc_gib::40")
    assert [(h["metric"], h["step"]) for h in hits] == [("update_weight_ratio", 1)]


def test_no_default_bounds_turns_it_off(tmp_path, capsys):
    metrics = tmp_path / "metrics.jsonl"
    rows(metrics, [0.03, 0.06])
    assert alarms(metrics, capsys, "--no-default-bounds") == []


@pytest.mark.parametrize("flags", [(), ("--no-default-bounds",)])
def test_a_run_without_the_ratio_is_unchanged(tmp_path, capsys, flags):
    metrics = tmp_path / "metrics.jsonl"
    rows(metrics, [None, None, None])
    assert alarms(metrics, capsys, *flags) == []
