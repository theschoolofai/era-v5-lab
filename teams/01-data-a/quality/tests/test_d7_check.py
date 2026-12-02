"""Tests for quality/d7_check.py on a made-up analysis table and sampler summary (no real data)."""
import csv
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import d7_check as dc  # noqa: E402

ARM = dc.ARM
COLS = ["level", "kind", "name", "arm", "bpb_by_seed", "delta_vs_base", "delta_ci_lo", "delta_ci_hi", "threshold", "exceeds_seed_spread",
        "ci_excludes_0"]


def table(path):
    base = {"1234": 1.0, "1235": 1.2, "1236": 1.1}
    rows = []
    for lvl, kind, name in dc.LANES:
        rows.append([lvl, kind, name, "B0", json.dumps(base), "", "", "", "", "", ""])
        rows.append([lvl, kind, name, ARM, json.dumps({k: v + 0.01 for k, v in base.items()}), "0.01", "0.005", "0.015", "0.2", "False", "True"])
    rows.append(["h1", "lane", "english", "other", json.dumps(base), "", "", "", "", "", ""])
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        w.writerows(rows)
    return path


def test_objective_is_the_mean_of_five_lanes_paired_by_seed(tmp_path):
    r = dc.objective(table(tmp_path / "a.csv"))
    assert r["objective_delta_by_seed"] == {"1234": 0.01, "1235": 0.01, "1236": 0.01} and r["objective_delta_mean"] == 0.01
    assert r["seed_range"]["B0"] == 0.2
    assert r["lanes"]["h1/english"] == {"delta": 0.01, "ci": [0.005, 0.015], "threshold": 0.2, "passes_rule": False}


def test_a_missing_lane_stops(tmp_path):
    p = table(tmp_path / "a.csv")
    lines = [l for l in p.read_text().splitlines() if "code-adjacent" not in l]
    p.write_text("\n".join(lines) + "\n")
    with pytest.raises(SystemExit, match="no row"):
        dc.objective(p)


def test_phases_read_the_sampler_summary(tmp_path):
    d = tmp_path / "runs" / ARM / "s1234"
    d.mkdir(parents=True)
    d.joinpath("sampler_summary.json").write_text(json.dumps({
        "steps": 100, "lane_tokens_delivered": {"code": 10},
        "packs": {"code-go": {"lane": "code", "train_tokens": 100, "epoch": 0}, "ind-hi": {"lane": "indic", "train_tokens": 50, "epoch": 1}},
        "anneal": {"sha256": "ab", "tokens_served_after_switch": {"code-go": 5},
                   "switch": {"step": 91, "queued_tokens_dropped": {"code": 3},
                              "packs": {"code-go": {"anneal_tokens": 10, "tokens_served_before_switch": 40}}}}}))
    r = dc.phases(tmp_path / "runs")["s1234"]
    assert r["switch_step"] == 91 and r["packs_with_epoch_above_0"] == ["ind-hi"]
    assert r["annealed_packs"]["code-go"]["before_share_of_pack"] == 0.4 and r["annealed_packs"]["code-go"]["after_share_of_top_tier"] == 0.5
