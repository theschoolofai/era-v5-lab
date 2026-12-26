"""Parity, edge-case, fallback, and performance tests for pair_margins_rs (no torch/kronecker required)."""

from __future__ import annotations

import os
import subprocess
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
    for i, length in enumerate(lens):
        buf[i, length:] = 0
    return ByteTable(kind="raw", pos_dim=P, bytes=buf, lengths=lens, n_truncated=0, n_fffd_rows=0)


@pytest.mark.skipif(not pm._use_rust(), reason="pair_margins_rs extension not active")
def test_overlap_counts_parity(monkeypatch):
    t = _make_table([b"abc", b"abd", b"ab", b"xbc", b"a\x00", b"a", b""], P=4)
    rs_k = pm.overlap_counts(t.bytes, t.lengths, t.bytes, t.lengths)
    monkeypatch.setenv("PAIR_MARGINS_NO_RUST", "1")
    py_k = pm.overlap_counts(t.bytes, t.lengths, t.bytes, t.lengths)
    assert rs_k.dtype == np.int16
    assert np.array_equal(rs_k, py_k)


@pytest.mark.skipif(not pm._use_rust(), reason="pair_margins_rs extension not active")
def test_pair_cosines_parity(monkeypatch):
    t = _synthetic_table(64, 8, seed=7)
    vals = pm.exact_values(t)
    q = np.array([0, 5, 17, 63], dtype=np.int64)
    k = pm.overlap_counts(t.bytes[q], t.lengths[q], t.bytes, t.lengths)
    rs_cos = pm.pair_cosines(q, k, vals)
    monkeypatch.setenv("PAIR_MARGINS_NO_RUST", "1")
    py_cos = pm.pair_cosines(q, k, vals)
    assert np.array_equal(rs_cos, py_cos)


@pytest.mark.skipif(not pm._use_rust(), reason="pair_margins_rs extension not active")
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
        assert np.array_equal(rs_res[p].self_scores, py_res[p].self_scores)
        assert np.array_equal(rs_res[p].margins, py_res[p].margins)


@pytest.mark.skipif(not pm._use_rust(), reason="pair_margins_rs extension not active")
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
    assert np.array_equal(rs_res.self_scores, py_res.self_scores)
    assert np.array_equal(rs_res.margins, py_res.margins)


@pytest.mark.skipif(not pm._use_rust(), reason="pair_margins_rs extension not active")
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
        assert np.array_equal(rs_res[p].overlaps, py_res[p].overlaps)
        assert np.array_equal(rs_res[p].self_scores, py_res[p].self_scores)
        assert np.array_equal(rs_res[p].margins, py_res[p].margins)
    print(f"self_margins (V=1024, P=32, 3 precisions): Rust={t_rs:.4f}s, Python={t_py:.4f}s")


@pytest.mark.skipif(not pm._use_rust(), reason="pair_margins_rs extension not active")
def test_self_margins_fp64_norm_parity_p32(monkeypatch):
    """Verify exact IEEE-754 fp64 parity at lengths (12, 20, 21, 31) where norm rounding differs if reassociated."""
    rng = np.random.default_rng(2026)
    rows = [rng.integers(0, 256, size=length, dtype=np.uint8).tobytes() for length in (0, 12, 12, 20, 21, 31, 31, 32)]
    t = _make_table(rows, P=32)
    v64 = pm.exact_values(t)

    rs_res = pm.self_margins(t, [v64])["fp64"]
    monkeypatch.setenv("PAIR_MARGINS_NO_RUST", "1")
    py_res = pm.self_margins(t, [v64])["fp64"]

    assert np.array_equal(rs_res.rival_ids, py_res.rival_ids)
    assert np.array_equal(rs_res.overlaps, py_res.overlaps)
    assert np.array_equal(rs_res.self_scores, py_res.self_scores)
    assert np.array_equal(rs_res.margins, py_res.margins)


@pytest.mark.parametrize("bad_id", [-1, 8, 100])
def test_query_ids_out_of_range_raises_value_error(bad_id):
    t = _synthetic_table(8, 4, seed=5)
    v64 = pm.exact_values(t)
    with pytest.raises(ValueError, match="out of range"):
        pm.self_margins(t, [v64], query_ids=np.array([0, bad_id], dtype=np.int64))
    overlaps = np.zeros((1, 8), dtype=np.int16)
    with pytest.raises(ValueError, match="out of range"):
        pm.pair_cosines(np.array([bad_id], dtype=np.int64), overlaps, v64)


def test_namespace_package_falls_back_to_python(tmp_path):
    """Subprocess with src/margins on sys.path and a namespace dir for pair_margins_rs must set pm._rs = None."""
    (tmp_path / "pair_margins_rs").mkdir()
    code = (
        "import importlib.machinery, sys\n"
        f"ns_dir = {str(tmp_path)!r}\n"
        "class _OnlyNamespace:\n"
        "    def find_spec(self, name, path, target=None):\n"
        "        if name == 'pair_margins_rs':\n"
        "            return importlib.machinery.PathFinder.find_spec(name, [ns_dir], target)\n"
        "        return None\n"
        "sys.meta_path.insert(0, _OnlyNamespace()); "
        f"sys.path.insert(0, {str(SRC)!r}); "
        f"sys.path.insert(0, {str(SRC / 'margins')!r}); "
        "import pair_margins as pm; "
        "assert pm._rs is None, f'expected None, got {pm._rs}'; "
        "assert not pm._use_rust(); "
        "from ke2.tables import ByteTable; import numpy as np; "
        "t = ByteTable(kind='raw', pos_dim=4, bytes=np.zeros((2, 4), dtype=np.uint8), "
        "lengths=np.array([1, 2], dtype=np.int64), n_truncated=0, n_fffd_rows=0); "
        "res = pm.self_margins(t, [pm.exact_values(t)])['fp64']; "
        "assert res.margins.shape == (2,)"
    )
    env = {k: v for k, v in os.environ.items() if k != "PAIR_MARGINS_NO_RUST"}
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}"


def test_pair_margins_no_rust_env_disables_rust(monkeypatch):
    monkeypatch.setenv("PAIR_MARGINS_NO_RUST", "1")
    assert not pm._use_rust()


def test_empty_and_zero_length_inputs(monkeypatch):
    t_zero = _make_table([b"", b"", b""], P=4)
    v_zero = pm.exact_values(t_zero)
    empty_q = np.array([], dtype=np.int64)

    # Empty query_ids and empty values list
    assert pm.self_margins(t_zero, []) == {}
    res_empty = pm.self_margins(t_zero, [v_zero], query_ids=empty_q)["fp64"]
    assert res_empty.margins.shape == (0,)
    assert res_empty.rival_ids.shape == (0,)

    # All L=0 tokens (zero norms): cos == 0.0 everywhere, lowest c != q wins with k=0
    res_zero = pm.self_margins(t_zero, [v_zero])["fp64"]
    assert np.array_equal(res_zero.rival_ids, np.array([1, 0, 0], dtype=np.int64))
    assert np.array_equal(res_zero.overlaps, np.array([0, 0, 0], dtype=np.int64))
    assert np.array_equal(res_zero.margins, np.zeros(3, dtype=np.float64))

    # Empty overlap_counts / pair_cosines
    k_empty = pm.overlap_counts(np.zeros((0, 4), dtype=np.uint8), empty_q, t_zero.bytes, t_zero.lengths)
    assert k_empty.shape == (0, 3)
    cos_empty = pm.pair_cosines(empty_q, k_empty, v_zero)
    assert cos_empty.shape == (0, 3)

    if pm._use_rust():
        monkeypatch.setenv("PAIR_MARGINS_NO_RUST", "1")
        py_zero = pm.self_margins(t_zero, [v_zero])["fp64"]
        assert np.array_equal(res_zero.rival_ids, py_zero.rival_ids)
        assert np.array_equal(res_zero.overlaps, py_zero.overlaps)
        assert np.array_equal(res_zero.margins, py_zero.margins)
