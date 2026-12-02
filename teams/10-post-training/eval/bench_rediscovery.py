"""Timing check for eval/rediscovery.py: the problem-level bootstrap three ways, 10,000 replicates each.

    python teams/10-post-training/eval/bench_rediscovery.py

Cohorts: 68 problems (the cell counts of the E1 initial 0/8 cohort) and 5,000 problems (a large
held-out set). Synthetic deltas only. Not imported by any job.
"""
import random
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rediscovery as rd  # noqa: E402


def python_loop(delta, replicates=10_000, seed=2711):
    rng = random.Random(seed)
    n = len(delta)
    means = [sum(rng.choices(delta, k=n)) / n for _ in range(replicates)]
    q = statistics.quantiles(means, n=40, method="inclusive")
    return q[0], q[-1]


def numpy_index(delta, replicates=10_000, seed=2711):
    d = np.asarray(delta, dtype=float)
    idx = np.random.default_rng(seed).integers(0, d.size, size=(replicates, d.size))
    return np.quantile(d[idx].mean(axis=1), [0.025, 0.975])


def median_time(fn, delta, reps):
    times = []
    for _ in range(reps):
        start = time.perf_counter()
        out = fn(delta)
        times.append(time.perf_counter() - start)
    return statistics.median(times), out


def main():
    for n, (minus, zero, plus) in ((68, (3, 59, 6)), (5000, (220, 4430, 350))):
        delta = [-1] * minus + [0] * zero + [1] * plus
        arms = (("python random.choices loop", python_loop, 3 if n > 100 else 7),
                ("numpy index resampling", numpy_index, 7),
                ("shipped multinomial", rd.paired_interval, 21))
        for name, fn, reps in arms:
            seconds, (lo, hi) = median_time(fn, delta, reps)
            print(f"n={n:5d} {name:28s} median {1000 * seconds:9.2f} ms  ci95_pp=[{100 * lo:.3f}, {100 * hi:.3f}]")


if __name__ == "__main__":
    main()
