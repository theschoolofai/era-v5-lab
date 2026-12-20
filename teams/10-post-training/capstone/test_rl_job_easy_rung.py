"""Tests for --easy-rung-tasks wiring in capstone/rl_job_v1.py."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

CAPSTONE = Path(__file__).resolve().parent
if str(CAPSTONE) not in sys.path:
    sys.path.insert(0, str(CAPSTONE))

import rl_job_v1  # noqa: E402


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def test_effective_rl_tasks_switches_only_when_easy_rung_is_given(tmp_path: Path):
    base = tmp_path / "cc.jsonl"
    a_plain = SimpleNamespace(rl_tasks=base, easy_rung_tasks=None)
    assert rl_job_v1.effective_rl_tasks(a_plain, tmp_path) == base

    a_merged = SimpleNamespace(rl_tasks=base, easy_rung_tasks=tmp_path / "easy.jsonl")
    assert rl_job_v1.effective_rl_tasks(a_merged, tmp_path) == tmp_path / "rl_tasks_with_easy_rung.jsonl"


def test_merge_easy_rung_tasks_validates_and_writes_merged_jsonl(tmp_path: Path):
    base = _write_jsonl(tmp_path / "cc.jsonl", [
        {"id": "cc-1", "kind": "stdio", "statement": "add two ints", "tests": [{"input": "1 2\n", "output": "3\n"}]},
    ])
    easy = _write_jsonl(tmp_path / "easy.jsonl", [
        {"id": "easy-1", "kind": "stdio", "statement": "print n", "tests": [{"input": "5\n", "output": "5\n"}]},
        {"id": "easy-2", "kind": "stdio", "statement": "double n", "tests": [{"input": "5\n", "output": "10\n"}]},
    ])
    merged = tmp_path / "out" / "rl_tasks_with_easy_rung.jsonl"
    ids = rl_job_v1.merge_easy_rung_tasks(base, easy, merged, heldout_ids={"held-1"}, excluded_ids={"excl-1"})
    assert ids == ["easy-1", "easy-2"]
    loaded = [json.loads(line)["id"] for line in merged.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert loaded == ["cc-1", "easy-1", "easy-2"]


def test_merge_easy_rung_tasks_rejects_collisions_and_bad_records(tmp_path: Path):
    base = _write_jsonl(tmp_path / "cc.jsonl", [
        {"id": "cc-1", "kind": "stdio", "statement": "add two ints", "tests": [{"input": "1 2\n", "output": "3\n"}]},
    ])
    out = tmp_path / "merged.jsonl"

    colliding = _write_jsonl(tmp_path / "colliding.jsonl", [
        {"id": "held-1", "kind": "stdio", "statement": "s", "tests": [{"input": "1\n", "output": "1\n"}]},
    ])
    with pytest.raises(ValueError, match="collides"):
        rl_job_v1.merge_easy_rung_tasks(base, colliding, out, heldout_ids={"held-1"}, excluded_ids=set())

    bad_kind = _write_jsonl(tmp_path / "bad_kind.jsonl", [
        {"id": "easy-1", "kind": "pyfunc_asserts", "statement": "s", "tests": ["assert True"]},
    ])
    with pytest.raises(ValueError, match="invalid easy_rung stdio record"):
        rl_job_v1.merge_easy_rung_tasks(base, bad_kind, out, heldout_ids=set(), excluded_ids=set())


def test_parse_args_accepts_optional_easy_rung_tasks(tmp_path: Path):
    easy = tmp_path / "easy.jsonl"
    a = rl_job_v1.parse_args([
        "--g5-root", str(tmp_path), "--run-folder", str(tmp_path), "--tokenizer", str(tmp_path / "tok.json"),
        "--byte-table", str(tmp_path / "bt.npz"), "--rl-tasks", str(tmp_path / "cc.jsonl"),
        "--train-pool", str(tmp_path / "tr.jsonl"), "--heldout-pool", str(tmp_path / "ho.jsonl"),
        "--easy-rung-tasks", str(easy), "--out", str(tmp_path / "out"),
    ])
    assert a.easy_rung_tasks == easy
