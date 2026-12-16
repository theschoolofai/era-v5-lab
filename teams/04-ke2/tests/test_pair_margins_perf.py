"""Parity, edge-case, fallback, and performance tests for pair_margins_rs (no torch/kronecker required)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
for p in (SRC / "margins", SRC):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import pair_margins as pm  # noqa: E402
from ke2.tables import ByteTable  # noqa: E402

pytestmark = pytest.mark.no_kronecker


def _make_table(rows: list[bytes], P: int) -> ByteTable:
    buf = np.zeros((len(rows), P), dtype=np.uint8)
    lens = np.zeros(len(rows), dtype=np.int64)
    for i, r in enumerate(rows):
        buf[i, : len(r)] = np.frombuffer(r, dtype=np.uint8)
        lens[i] = len(r)
    return ByteTable(kind="raw", pos_dim=P, bytes=buf, lengths=lens, n_truncated=0, n_fffd_rows=0)


def _synthetic_table(V: int, P: int, seed: int = 42) -> ByteTable:
    rng = np.random.default_rng(seed)
    lens = rng.integers(0, P + 1, size=V, dtype=np.int64)
    buf = rng.integers(0, 256, size=(V, P), dtype=np.uint8)
    for i, l in enumerate(lens):
        buf[i, l:] = 0
    return ByteTable(kind="raw", pos_dim=P, bytes=buf, lengths=lens, n_truncated=0, n_fffd_rows=0)


def test_overlap_counts_parity(monkeypatch):
    t = _make_table([b"abc", b"abd", b"ab", b"xbc", b"a\x00", b"a", b""], P=4)
    rs_k = pm.overlap_counts(t.bytes, t.lengths, t.bytes, t.lengths)
    monkeypatch.setenv("PAIR_MARGINS_NO_RUST", "1")
    py_k = pm.overlap_counts(t.bytes, t.lengths, t.bytes, t.lengths)
    assert rs_k.dtype == np.int16
    assert np.array_equal(rs_k, py_k)


def test_pair_cosines_parity(monkeypatch):
    t = _synthetic_table(64, 8, seed=7)
    vals = pm.exact_values(t)
    q = np.array([0, 5, 17, 63], dtype=np.int64)
    k = pm.overlap_counts(t.bytes[q], t.lengths[q], t.bytes, t.lengths)
    rs_cos = pm.pair_cosines(q, k, vals)
    monkeypatch.setenv("PAIR_MARGINS_NO_RUST", "1")
    py_cos = pm.pair_cosines(q, k, vals)
    np.testing.assert_allclose(rs_cos, py_cos, rtol=0, atol=1e-15)


def test_self_margins_uniform_parity_and_edge_cases(monkeypatch):
    t = _make_table([b"", b"ab", b"ac", b"ab", b"a\x00", b"a", b"xyz", b""], P=6)
    v64 = pm.exact_values(t)
    # Simulated rounded fp32/bf16 values (still uniform per length)
    v32 = pm.CodeValues("fp32", v64.pos_dim, v64.char_dim, v64.lengths, np.float32(v64.high).astype(np.float64), np.float32(v64.low).astype(np.float64))
    q = np.array([7, 3, 0, 1, 5, 3], dtype=np.int64)

    rs_res = pm.self_margins(t, [v64, v32], query_ids=q)
    monkeypatch.setenv("PAIR_MARGINS_NO_RUST", "1")
    py_res = pm.self_margins(t, [v64, v32], query_ids=q, chunk_rows=2)

    for p in ("fp64", "fp32"):
        assert np.array_equal(rs_res[p].token_ids, py_res[p].token_ids)
        assert np.array_equal(rs_res[p].rival_ids, py_res[p].rival_ids)
        assert np.array_equal(rs_res[p].overlaps, py_res[p].overlaps)
        np.testing.assert_allclose(rs_res[p].self_scores, py_res[p].self_scores, rtol=0, atol=1e-15)
        np.testing.assert_allclose(rs_res[p].margins, py_res[p].margins, rtol=0, atol=1e-15)


def test_self_margins_non_uniform_fallback_parity(monkeypatch):
    t = _synthetic_table(40, 8, seed=99)
    v = pm.exact_values(t)
    # Perturb high values so they are not uniform per length
    rng = np.random.default_rng(123)
    h_mod = v.high.copy()
    mask = v.lengths > 0
    h_mod[mask] += rng.uniform(0.0, 0.05, size=int(mask.sum()))
    v_custom = pm.CodeValues("fp64", v.pos_dim, v.char_dim, v.lengths, h_mod, v.low)

    rs_res = pm.self_margins(t, [v_custom])["fp64"]
    monkeypatch.setenv("PAIR_MARGINS_NO_RUST", "1")
    py_res = pm.self_margins(t, [v_custom])["fp64"]

    assert np.array_equal(rs_res.rival_ids, py_res.rival_ids)
    assert np.array_equal(rs_res.overlaps, py_res.overlaps)
    np.testing.assert_allclose(rs_res.margins, py_res.margins, rtol=0, atol=1e-15)


def test_self_margins_benchmark_speedup(monkeypatch):
    t = _synthetic_table(1024, 32, seed=11)
    v64 = pm.exact_values(t)
    v32 = pm.CodeValues("fp32", v64.pos_dim, v64.char_dim, v64.lengths, np.float32(v64.high).astype(np.float64), np.float32(v64.low).astype(np.float64))
    v16 = pm.CodeValues("bf16", v64.pos_dim, v64.char_dim, v64.lengths, v32.high * 0.999, v32.low * 1.001)

    t0 = time.perf_counter()
    rs_res = pm.self_margins(t, [v64, v32, v16])
    t_rs = time.perf_counter() - t0

    monkeypatch.setenv("PAIR_MARGINS_NO_RUST", "1")
    t1 = time.perf_counter()
    py_res = pm.self_margins(t, [v64, v32, v16], chunk_rows=64)
    t_py = time.perf_counter() - t1

    for p in ("fp64", "fp32", "bf16"):
        assert np.array_equal(rs_res[p].rival_ids, py_res[p].rival_ids)
        np.testing.assert_allclose(rs_res[p].margins, py_res[p].margins, rtol=0, atol=1e-14)
    assert t_rs < t_py
