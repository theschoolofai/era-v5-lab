"""Tests for the full-supply MinHash experiments in dedup/scale/ (pipeline/minhash_full_supply_v1.md).

- E1 (key ranges) and E3 (spill to disk) must give exactly minhash_overlap.band_pairs' candidate pairs, on made-up
  signatures with planted exact and near copies and one bucket above max_bucket (star edges), for two band shapes.
- footprint.read (macOS and Linux) must count private memory and not the pages of a memory-mapped file that was read;
  its Linux parser must read VmRSS and RssAnon, and raise OSError for an exited process.

  python3 -B -m pytest dedup/tests/test_scale_experiments.py
"""
import sys
from pathlib import Path

import numpy as np
import pytest

DEDUP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEDUP))
sys.path.insert(0, str(DEDUP / "scale"))
import minhash_overlap as mo  # noqa: E402
import e1_e3_bands as e13  # noqa: E402


def made_up_signatures(tmp_path, seed=7):
    """Three parts of hash-major (128 x docs) uint64 signatures, with exact copies, near copies (100 of 128 hashes the
    same) and 30 documents that share band 0 of 32x4 (a bucket above max_bucket 10)."""
    rng = np.random.default_rng(seed)
    sizes = (400, 350, 250)
    sig = rng.integers(0, 2**63, size=(128, sum(sizes)), dtype=np.uint64)
    n = sig.shape[1]
    for a, b in rng.integers(0, n, size=(40, 2)):          # exact copies
        sig[:, b] = sig[:, a]
    for a, b in rng.integers(0, n, size=(40, 2)):          # near copies
        keep = rng.choice(128, size=100, replace=False)
        sig[keep, b] = sig[keep, a]
    big = rng.choice(n, size=30, replace=False)            # one large bucket in band 0 of 32x4
    sig[0:4, big] = sig[0:4, big[:1]]
    files, lo = [], 0
    for i, s in enumerate(sizes):
        f = tmp_path / f"p{i}.sig.npy"
        np.save(f, np.ascontiguousarray(sig[:, lo:lo + s]))
        files.append(f)
        lo += s
    eligible = rng.random(n) > 0.05
    return files, np.r_[0, np.cumsum(sizes)], eligible


@pytest.mark.parametrize("bands,rows", [(32, 4), (16, 8)])
def test_ranges_and_spill_give_band_pairs_exactly(tmp_path, bands, rows):
    files, offsets, eligible = made_up_signatures(tmp_path)
    expected, stats = mo.band_pairs(files, len(eligible), bands, rows, eligible, 10)
    assert len(expected) > 0
    if (bands, rows) == (32, 4):
        assert stats["star_buckets"] >= 1
    ctx = e13.Ctx(files, offsets, eligible, bands, rows, 10, mo.mix)
    for K in (1, 3, 7):
        keys, _ = e13.run_ranges(ctx, K)
        assert np.array_equal(keys, expected), f"ranges K={K}"
    for P in (1, 4, 16):
        keys, st = e13.run_spill(ctx, P, tmp_path)
        assert np.array_equal(keys, expected), f"spill P={P}"
        assert st["disk_bytes_written"] == 16 * int(eligible.sum()) * bands


def test_footprint_parses_linux_status():
    import footprint
    status = "Name:\tpython3\nVmPeak:\t  900000 kB\nVmRSS:\t  300000 kB\nRssAnon:\t  250000 kB\nRssFile:\t   49000 kB\n"
    assert footprint.parse_status(status) == (300000 * 1024, 250000 * 1024)
    with pytest.raises(OSError):  # an exited (zombie) process has no VmRSS or RssAnon line
        footprint.parse_status("Name:\tpython3\nState:\tZ (zombie)\n")


@pytest.mark.skipif(sys.platform != "darwin" and not sys.platform.startswith("linux"),
                    reason="footprint.read supports macOS (proc_pid_rusage) and Linux (/proc/<pid>/status)")
def test_footprint_counts_private_memory_not_mapped_file_pages(tmp_path):
    import os
    import footprint
    r0, f0 = footprint.read(os.getpid())
    private = np.ones(200 * 2**20 // 8)
    r1, f1 = footprint.read(os.getpid())
    assert f1 - f0 > 150 * 2**20
    path = tmp_path / "m.npy"
    np.save(path, np.ones(200 * 2**20 // 8))
    del private
    r2, f2 = footprint.read(os.getpid())
    mapped = np.load(path, mmap_mode="r")
    assert float(mapped.sum()) > 0
    r3, f3 = footprint.read(os.getpid())
    assert r3 - r2 > 150 * 2**20
    assert f3 - f2 < 50 * 2**20
