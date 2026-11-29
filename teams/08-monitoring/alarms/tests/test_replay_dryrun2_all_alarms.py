"""Tests for unified Week 5 dryrun2-1234 alarm replay (`replay_dryrun2_all_alarms.py`)."""
from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from replay_dryrun2_all_alarms import ALL_RULES, run_all_replays


def test_all_nine_team8_alarms_fire_once_on_dryrun2_replay():
    res = run_all_replays()
    assert res["steps"] == 1222
    assert res["natural_count"] == 3
    fired = res["events_by_rule"]
    assert set(fired.keys()) == set(ALL_RULES), f"missing rules: {set(ALL_RULES) - set(fired.keys())}"

    # Verify natural dryrun2-1234 firings match real #869 record
    assert fired["indic_share"]["step"] == 50
    assert fired["indic_share"]["severity"] == "page"
    assert fired["throughput_drop"]["step"] == 226
    assert fired["throughput_drop"]["severity"] == "warn"
    assert fired["spike_score"]["step"] == 1184
    assert fired["spike_score"]["severity"] == "page"

    # Verify injected / opt-in firings
    assert fired["non_finite"]["severity"] == "stop"
    assert fired["ema_z"]["severity"] == "warn"
    assert fired["moe_routing"]["severity"] == "warn"
    assert fired["static_bound"]["severity"] == "warn"
    assert fired["val_regression"]["severity"] == "warn"
    assert fired["eval_lag"]["severity"] == "page"
    assert fired["eval_lag"]["lag_s"] > 1200.0
