"""TDD performance, memory, and parity tests for MixtureLoader 0/1 subset-sum DP."""
import random
import time
import tracemalloc


def _py_subset_sum_dp(sizes: list[int], cap: int) -> list[int]:
    if cap <= 0 or not sizes:
        return []
    mask = (1 << (cap + 1)) - 1
    reach = [1]
    for s in sizes:
        reach.append((reach[-1] | (reach[-1] << s)) & mask)
    t = reach[-1].bit_length() - 1
    chosen = []
    for j in range(len(sizes), 0, -1):
        if not (reach[j - 1] >> t) & 1:
            chosen.append(j - 1)
            t -= sizes[j - 1]
    return chosen


def test_subset_sum_dp_parity_speed_and_memory():
    """2,000 calls with cap=32768, 64 windows must complete in < 0.25s and < 0.1 MB Python heap."""
    import mixture_dp_rs as _dp_rs

    rng = random.Random(42)
    cases = [([rng.randint(256, 2048) for _ in range(64)], 32768) for _ in range(200)]

    # Exact parity on diverse edge cases.
    for sizes, cap in cases[:20] + [([100, 200, 300], 350), ([500, 500], 400), ([1, 2, 4, 8], 15)]:
        assert _dp_rs.subset_sum_dp_rs(sizes, cap) == _py_subset_sum_dp(sizes, cap)

    tracemalloc.start()
    t0 = time.perf_counter()
    for _ in range(10):
        for sizes, cap in cases:
            _dp_rs.subset_sum_dp_rs(sizes, cap)
    elapsed = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_mb = peak / (1024.0 * 1024.0)

    assert elapsed < 0.25, f"subset_sum_dp_rs too slow: {elapsed:.4f}s (expected < 0.25s)"
    assert peak_mb < 0.1, f"subset_sum_dp_rs Python heap too high: {peak_mb:.2f} MB"
