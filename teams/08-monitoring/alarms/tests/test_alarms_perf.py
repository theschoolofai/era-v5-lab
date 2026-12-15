"""TDD performance and equivalence tests for AlarmMonitor trailing-window stats."""
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from alarms import AlarmMonitor, _TrailingStats


def test_trailing_stats_matches_exact_naive_and_handles_clear():
    """O(1) running stats must match naive sum/variance across evictions and clear()."""
    stats = _TrailingStats(maxlen=50)
    vals = [1.5 + 0.1 * ((i * 7) % 19) for i in range(2500)]
    buf = []
    for x in vals:
        stats.push(x)
        buf.append(x)
        if len(buf) > 50:
            buf.pop(0)
        mean, std = stats.mean_std()
        exp_mean = sum(buf) / len(buf)
        exp_var = sum((v - exp_mean) ** 2 for v in buf) / len(buf)
        exp_std = math.sqrt(max(exp_var, 1e-12))
        assert math.isclose(mean, exp_mean, rel_tol=1e-9, abs_tol=1e-9)
        assert math.isclose(std, exp_std, rel_tol=1e-9, abs_tol=1e-9)

    stats.clear()
    assert len(stats) == 0
    assert stats.mean_std() == (0.0, 0.0)


def test_alarm_monitor_step_throughput_under_budget():
    """5,000 steps with window=1000 and indic_window=500 must complete in < 0.25s on CPU."""
    mon = AlarmMonitor(window=1000, min_window=100, indic_window=500)
    t0 = time.perf_counter()
    for s in range(1, 5001):
        mon.step(
            s,
            loss_ntp=2.5 + (s % 17) * 0.01,
            gradient_norm=1.0 + (s % 13) * 0.01,
            learning_rate=1e-4,
            moe_aux_loss=0.01,
            tokens_per_second=10000.0 + (s % 50),
            indic_share=0.25 + (s % 10) * 0.001,
        )
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.25, f"AlarmMonitor.step() too slow: {elapsed:.4f}s (expected < 0.25s)"


def test_trailing_stats_large_offset_no_cancellation():
    """Large-offset small-variance series must not suffer catastrophic cancellation."""
    stats = _TrailingStats(maxlen=100)
    vals = [1e8 + (0.1 if i % 2 else 0.0) for i in range(1500)]
    buf = []
    for x in vals:
        stats.push(x)
        buf.append(x)
        if len(buf) > 100:
            buf.pop(0)
        mean, std = stats.mean_std()
        exp_mean = sum(buf) / len(buf)
        exp_var = sum((v - exp_mean) ** 2 for v in buf) / len(buf)
        exp_std = math.sqrt(max(exp_var, 1e-12))
        assert math.isclose(mean, exp_mean, rel_tol=1e-9, abs_tol=1e-9)
        assert math.isclose(std, exp_std, rel_tol=1e-6, abs_tol=1e-6)


def test_alarm_monitor_large_offset_gradient_norm_no_false_spike():
    """Regression test: 1e8-offset alternating gradient_norm must not trigger spike_score."""
    mon = AlarmMonitor(window=100, min_window=100)
    for step in range(1, 101):
        g = 100000000.0 if step % 2 else 100000000.1
        alarms = mon.step(step, gradient_norm=g)
        assert alarms == []

    mean, std = mon._trailing["gradient_norm"].mean_std()
    assert math.isclose(mean, 100000000.05, rel_tol=1e-9, abs_tol=1e-6)
    assert math.isclose(std, 0.05, rel_tol=1e-5, abs_tol=1e-6)

    alarms = mon.step(101, gradient_norm=100000000.15)
    assert alarms == []


def test_trailing_stats_recomputes_on_outlier_eviction():
    """Evicting a 1e9 spike must immediately restore std ~ 0.003 without waiting for resync."""
    stats = _TrailingStats(maxlen=1000)
    stats.push(1e9)
    for i in range(999):
        stats.push(1.0 + (0.003 if i % 2 else -0.003))
    # Evict the 1e9 spike at push 1001 (before the 1024-step periodic resync).
    stats.push(1.0)
    mean, std = stats.mean_std()
    exp_mean = math.fsum(stats.buf) / len(stats.buf)
    exp_std = math.sqrt(math.fsum((v - exp_mean) ** 2 for v in stats.buf) / len(stats.buf))
    assert math.isclose(mean, exp_mean, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(std, exp_std, rel_tol=1e-9, abs_tol=1e-9)
    assert std < 0.0031


def test_alarm_monitor_detects_spike_after_warmup_outlier_eviction():
    """After a warmup 1e9 outlier leaves the window, a subsequent 10-sigma spike must fire."""
    mon = AlarmMonitor(window=100, min_window=50)
    assert mon.step(1, gradient_norm=1e9) == []
    for step in range(2, 101):
        val = 1.0 + (0.003 if step % 2 else -0.003)
        assert mon.step(step, gradient_norm=val) == []
    # Step 101 evicts the warmup 1e9 spike.
    assert mon.step(101, gradient_norm=1.0) == []
    # Step 102: 1.03 is ~10 sigma above ~1.0 (std ~ 0.003); would be missed if std stayed ~2.26.
    alarms = mon.step(102, gradient_norm=1.03)
    assert any(a["rule"] == "spike_score" and a["metric"] == "gradient_norm" for a in alarms)
