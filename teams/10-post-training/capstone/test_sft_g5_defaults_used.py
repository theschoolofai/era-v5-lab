"""sft_g5.py records which of --steps, --batch and --lr a run left at their default (`defaults_used`), warns about them, and keeps the
same values and the same resume key as before: a hand run that relies on 3e-4 is visible in its own report, and nothing else changes."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[0] / "rl-loop")]
torch = pytest.importorskip("torch")
import sft_g5  # noqa: E402


def argv(tmp_path, *extra):
    train = tmp_path / "train.jsonl"
    train.write_text('{"id": "r"}\n')
    return ["--adapter-config", str(tmp_path / "a.yaml"), "--train", str(train), "--eval", str(train), "--method", "full",
            "--out", str(tmp_path / "out"), *extra]


def test_left_out_knobs_take_the_old_defaults_and_are_named(tmp_path, capsys):
    a = sft_g5.parse_args(argv(tmp_path))
    assert (a.steps, a.batch, a.lr) == (200, 16, 3e-4)
    assert a.defaults_used == ["steps", "batch", "lr"]
    err = capsys.readouterr().err
    assert "--steps 200" in err and "--batch 16" in err and "--lr 0.0003" in err


def test_given_knobs_are_not_listed_even_when_equal_to_the_default(tmp_path, capsys):
    a = sft_g5.parse_args(argv(tmp_path, "--steps", "300", "--lr", "3e-4"))
    assert (a.steps, a.batch, a.lr) == (300, 16, 3e-4)
    assert a.defaults_used == ["batch"]
    capsys.readouterr()
    b = sft_g5.parse_args(argv(tmp_path, "--steps", "1", "--batch", "2", "--lr", "1e-4"))
    assert b.defaults_used == [] and "[sft_g5]" not in capsys.readouterr().err     # nothing left out: no warning


def test_the_record_does_not_change_the_resume_key(tmp_path):
    base = torch.nn.Linear(2, 2)
    left_out = sft_g5.parse_args(argv(tmp_path))
    given = sft_g5.parse_args(argv(tmp_path, "--steps", "200", "--batch", "16", "--lr", "3e-4"))
    assert left_out.defaults_used != given.defaults_used and "defaults_used" in sft_g5._RESUME_FREE
    assert sft_g5.resume_key(left_out, {}, base) == sft_g5.resume_key(given, {}, base)
