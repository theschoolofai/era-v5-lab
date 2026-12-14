"""act_outlier (warn): one layer's activation outlier ratio jumps far above its own recent values.

Team 05's train_week2.py (#1958) writes act/absmax_layer_<i> and act/rms_layer_<i> on the steps that sample expert
load (every 50 in the main run). The ratio absmax / rms is how far the largest value of block i's output stands
above its typical size. The rule keeps each layer's last 20 ratios and warns when a new ratio is at least 3x their
median, once per excursion, after 10 earlier ratios. There is no fixed limit: each layer is compared with itself.
"""
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from alarms import RULES, AlarmMonitor  # noqa: E402

EVERY = 50


def row(ratios, rms=2.0):
    """One sampled row: {layer: ratio} -> the trainer's act/ fields."""
    out = {}
    for i, r in ratios.items():
        out[f"act/absmax_layer_{i}"] = r * rms
        out[f"act/rms_layer_{i}"] = rms
    return out


def feed(mon, rows, start=0):
    fired = []
    for k, r in enumerate(rows):
        fired += [a for a in mon.step(start + k * EVERY, **r) if a["rule"] == "act_outlier"]
    return fired


def steady(n, layers=(0, 1, 2), base=4.0):
    # small wobble so the median is a real median, not a constant
    return [row({i: base + 0.1 * ((k + i) % 3) for i in layers}) for k in range(n)]


def test_rule_is_listed():
    assert "act_outlier" in RULES


def test_steady_ratios_never_warn():
    assert feed(AlarmMonitor(), steady(200)) == []


def test_one_layer_jumping_warns_once_and_names_the_layer():
    mon = AlarmMonitor()
    feed(mon, steady(20))
    fired = feed(mon, [row({0: 4.0, 1: 16.0, 2: 4.1})], start=20 * EVERY)
    assert len(fired) == 1
    a = fired[0]
    assert a["severity"] == "warn" and a["metric"] == "act/absmax_layer_1" and a["layer"] == 1
    assert a["step"] == 20 * EVERY and a["value"] == 16.0
    assert 3.9 <= a["median"] <= 4.2 and a["factor"] == 3.0
    assert "layer 1" in a["detail"]


def test_staying_high_does_not_repeat_and_falling_back_rearms():
    mon = AlarmMonitor()
    feed(mon, steady(20))
    high = [row({0: 4.0, 1: 16.0, 2: 4.0})] * 5
    assert len(feed(mon, high, start=20 * EVERY)) == 1
    back = steady(3)
    assert feed(mon, back, start=25 * EVERY) == []
    assert len(feed(mon, high[:1], start=28 * EVERY)) == 1


def test_a_warning_value_does_not_become_normal():
    """Ratios that warn are kept out of the history, so a long excursion does not raise the median to meet it."""
    mon = AlarmMonitor()
    feed(mon, steady(20))
    feed(mon, [row({1: 16.0})] * 30, start=20 * EVERY)
    assert len(feed(mon, steady(1), start=50 * EVERY)) == 0
    assert len(feed(mon, [row({1: 16.0})], start=51 * EVERY)) == 1


def test_no_warning_before_ten_earlier_ratios():
    mon = AlarmMonitor()
    feed(mon, steady(9))
    assert feed(mon, [row({1: 40.0})], start=9 * EVERY) == []
    mon = AlarmMonitor()
    feed(mon, steady(10))
    assert len(feed(mon, [row({1: 40.0})], start=10 * EVERY)) == 1


def test_history_is_the_last_twenty():
    """A slow, steady rise is normal growth: the median follows it, so it never warns."""
    mon = AlarmMonitor()
    rows = [row({0: 4.0 * (1.03 ** k)}) for k in range(200)]       # x370 over 200 samples, 3% a sample
    assert feed(mon, rows) == []


def test_rows_without_both_numbers_or_with_zero_rms_are_skipped():
    mon = AlarmMonitor()
    feed(mon, steady(20))
    assert feed(mon, [{"act/absmax_layer_1": 999.0}], start=20 * EVERY) == []
    assert feed(mon, [{"act/absmax_layer_1": 999.0, "act/rms_layer_1": 0.0}], start=21 * EVERY) == []
    assert feed(mon, [{"act/absmax_layer_x": 999.0, "act/rms_layer_x": 1.0}], start=22 * EVERY) == []


def test_history_survives_save_and_restore():
    mon = AlarmMonitor()
    feed(mon, steady(20))
    feed(mon, [row({1: 16.0})], start=20 * EVERY)               # layer 1 is now in an excursion
    state = json.loads(json.dumps(mon.state_dict()))
    new = AlarmMonitor()
    new.load_state_dict(state)
    assert feed(new, [row({1: 16.0})], start=21 * EVERY) == []    # still the same excursion: no repeat
    assert len(feed(new, [row({2: 16.0})], start=22 * EVERY)) == 1  # layer 2's history came across too


def test_old_state_without_the_rule_still_loads():
    state = AlarmMonitor().state_dict()
    state.pop("act", None)
    AlarmMonitor().load_state_dict(state)


def test_coverage():
    mon = AlarmMonitor()
    assert mon.coverage()["act_outlier"]["reason"] == "no row has act/absmax_layer_<i> with act/rms_layer_<i>"
    feed(mon, steady(5))
    cov = mon.coverage()["act_outlier"]
    assert cov["status"] == "not_evaluated" and "fewer than 10" in cov["reason"]
    feed(mon, steady(20), start=5 * EVERY)
    assert mon.coverage()["act_outlier"]["status"] == "evaluated"
