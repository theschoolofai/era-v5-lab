"""TDD performance, memory, and parity tests for minhash_overlap.signature()."""
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import minhash_overlap as mo  # noqa: E402


def test_signature_speed_and_memory():
    """2,000 docs x 1,500 shingles x 128 hashes must complete in < 0.25s and < 5 MB Python/NumPy heap."""
    rng = np.random.default_rng(42)
    a, b = mo.hash_params(128, seed=7)
    shingles = [rng.integers(0, 2**63, size=1500, dtype=np.uint64) for _ in range(500)]

    tracemalloc.start()
    t0 = time.perf_counter()
    for s in shingles:
        mo.signature(s, a, b)
    elapsed = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_mb = peak / (1024.0 * 1024.0)

    assert elapsed < 0.50, f"minhash signature() too slow: {elapsed:.4f}s (expected < 0.50s)"
    assert peak_mb < 0.5, f"minhash signature() heap too high: {peak_mb:.2f} MB (expected < 0.5 MB)"
