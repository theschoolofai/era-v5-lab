"""TDD performance and memory tests for cross_stage_overlap.match()."""
import resource
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cross_stage_overlap as cso  # noqa: E402


def _make_dataset(n_rl: int = 2500, n_pack: int = 2500):
    base = "compute the integral of polynomial function alpha beta gamma delta epsilon "
    rl = {
        f"rl_{i}": f"{base} variant {i} extra words " + " ".join(f"w{(i + j) % 97}" for j in range(25))
        for i in range(n_rl)
    }
    pack = {
        f"pk_{i}": (
            rl[f"rl_{i}"]
            if i < 200
            else f"other problem {i} " + " ".join(f"u{(i * 3 + j) % 101}" for j in range(30))
        )
        for i in range(n_pack)
    }
    return rl, pack


def test_match_throughput_and_memory():
    """2,500 RL x 2,500 pack match() must complete in < 0.35s and use < 40 MB RSS delta."""
    rl, pack = _make_dataset()
    rss_before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    t0 = time.perf_counter()
    res = cso.match(rl, pack)
    elapsed = time.perf_counter() - t0
    rss_after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_delta_mb = (rss_after - rss_before) / 1024.0

    assert len(res) >= 200
    assert res["rl_0"][0].tier == "key"
    if cso._rs is not None:
        assert elapsed < 0.35, f"cross_stage_overlap.match() too slow: {elapsed:.4f}s (expected < 0.35s)"
    assert rss_delta_mb < 40.0, f"RSS growth too high: {rss_delta_mb:.1f} MB (expected < 40 MB)"
