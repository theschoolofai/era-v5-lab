"""Regression tests for multi-shard offset/count windowing in sft/convert.hf_file_rows."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "chat-format"))

import convert as c  # noqa: E402


def _patch_shards(monkeypatch, shards: dict[str, list[dict]], fail_once: dict[tuple[str, int], int] | None = None):
    calls: list[tuple[str, int, int]] = []
    failures = dict(fail_once or {})

    monkeypatch.setattr(c, "expand_paths", lambda _d, _p: list(shards))
    monkeypatch.setattr(c.time, "sleep", lambda _s: None)

    def fake_one(dataset: str, path: str, offset: int, n: int):
        calls.append((path, offset, n))
        rows = shards[path][offset : offset + n]
        for idx, row in enumerate(rows):
            key = (path, offset + idx)
            if failures.get(key, 0) > 0:
                failures[key] -= 1
                raise OSError(f"simulated disconnect at {key}")
            yield row

    monkeypatch.setattr(c, "_one_file_rows", fake_one)
    return calls


@pytest.mark.parametrize(
    "shards",
    [
        {"A": [{"i": 0}, {"i": 1}, {"i": 2}, {"i": 3}], "B": [{"i": 4}, {"i": 5}, {"i": 6}]},
        {"E0": [], "A": [{"i": 0}], "E1": [], "B": [{"i": 1}, {"i": 2}], "C": [{"i": 3}, {"i": 4}, {"i": 5}]},
        {"A": [{"i": 0}, {"i": 1}], "B": []},
    ],
)
def test_hf_file_rows_matches_concatenated_slice_exhaustively(monkeypatch, shards):
    flat = [row for rows in shards.values() for row in rows]
    _patch_shards(monkeypatch, shards)
    for offset in range(len(flat) + 2):
        for n in range(len(flat) + 3):
            got = list(c.hf_file_rows("ds", "|".join(shards), offset, n))
            assert got == flat[offset : offset + n], f"offset={offset} n={n}"


def test_hf_file_rows_bounded_offset_does_not_substitute_next_shard(monkeypatch):
    shards = {"A": [{"i": i} for i in range(4)], "B": [{"i": i} for i in range(4, 7)]}
    calls = _patch_shards(monkeypatch, shards)
    got = [r["i"] for r in c.hf_file_rows("ds", "A|B", 2, 2)]
    assert got == [2, 3]
    assert calls == [("A", 0, 4)]


def test_hf_file_rows_mid_file_retries_before_and_after_offset(monkeypatch):
    shards = {"A": [{"i": i} for i in range(5)], "B": [{"i": i} for i in range(5, 9)]}
    # Fail once during skipping (row 1 of A), once during yielding (row 3 of A), and once in B (row 1 of B).
    calls = _patch_shards(monkeypatch, shards, fail_once={("A", 1): 1, ("A", 3): 1, ("B", 1): 1})
    got = [r["i"] for r in c.hf_file_rows("ds", "A|B", 2, 5)]
    assert got == [2, 3, 4, 5, 6]
    # Exact remaining budget requested on every retry:
    # A@0: need (2-0)+(5-0)=7; fails at row 1 (done=1, skipped=1)
    # A@1: need (2-1)+(5-0)=6; fails at row 3 (done=3, skipped=2, left=1)
    # A@3: need (2-2)+(5-1)=4; yields 3,4 (done=5, left=3), finishes A
    # B@0: need (2-2)+(5-3)=2; fails at row 1 (done=1, left=4)
    # B@1: need (2-2)+(5-4)=1; yields 6 (left=5 -> returns)
    assert calls == [("A", 0, 7), ("A", 1, 6), ("A", 3, 4), ("B", 0, 2), ("B", 1, 1)]


def test_hf_file_rows_validates_negative_bounds(monkeypatch):
    calls = _patch_shards(monkeypatch, {"A": [{"i": 0}]})
    with pytest.raises(ValueError, match="offset"):
        list(c.hf_file_rows("ds", "A", -1, 1))
    with pytest.raises(ValueError, match="n"):
        list(c.hf_file_rows("ds", "A", 0, -1))
    assert list(c.hf_file_rows("ds", "A", 0, 0)) == []
    assert calls == []
