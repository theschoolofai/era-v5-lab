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
