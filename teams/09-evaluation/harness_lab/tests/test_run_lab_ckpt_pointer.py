"""run_lab_ckpt.read_pointer on a commits.jsonl whose last line is half-written (an append in progress or cut off).

Team 7 ends every commit line with a newline. A line without one is an append that has not finished: Team 7's
append_line repairs it only on the next append (#1880), so a reader can meet it. read_pointer skips it, as
eval_watcher.py does. A complete line that is not JSON still fails. No torch and no checkpoint store needed.

    python -m pytest teams/09-evaluation/harness_lab/tests/test_run_lab_ckpt_pointer.py -q
"""
import importlib.util
import json
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("run_lab_ckpt", HERE.parent / "run_lab_ckpt.py")
rl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rl)


def line(step: int, path: str) -> bytes:
    return (json.dumps({"step": step, "branch": "main", "path": path}) + "\n").encode("utf-8")


def run_with(tmp_path: Path, raw: bytes) -> Path:
    (tmp_path / "commits.jsonl").write_bytes(raw)
    return tmp_path


TORN = line(10, "p1") + line(10, "p2") + b'{"step": 20, "branch": "ma'


def test_a_half_written_last_line_is_skipped(tmp_path):
    assert rl.read_pointer(run_with(tmp_path, TORN), 10)["path"] == "p2"  # the last complete line of the step wins


def test_a_step_only_in_the_half_written_line_is_not_committed(tmp_path):
    with pytest.raises(rl.PointerError, match=r"no commit at step 20 .*steps committed: \[10, 10\].*half-written"):
        rl.read_pointer(run_with(tmp_path, TORN), 20)


def test_a_cut_inside_a_utf8_character_is_skipped(tmp_path):
    raw = line(10, "p1") + '{"step": 20, "path": "é'.encode("utf-8")[:-1]
    assert rl.read_pointer(run_with(tmp_path, raw), 10)["path"] == "p1"


def test_a_file_with_only_a_half_written_line_has_no_commits(tmp_path):
    with pytest.raises(rl.PointerError, match=r"steps committed: \[\].*half-written"):
        rl.read_pointer(run_with(tmp_path, b'{"step": 10'), 10)


def test_a_bad_complete_line_still_fails(tmp_path):
    with pytest.raises(ValueError):
        rl.read_pointer(run_with(tmp_path, line(10, "p1") + b"not json\n"), 10)
