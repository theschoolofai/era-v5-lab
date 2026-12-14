"""run_lab_ckpt.write_atomic: the v1 result of a scorer without write_result is written through a temporary file.

A reader (the watcher keeping a scored file after a restart, a loader, a rerun) finds the old file or the whole new
one, never a part, and a failed write leaves no temporary file. No torch and no checkpoint store needed.

    python -m pytest teams/09-evaluation/harness_lab/tests/test_run_lab_ckpt_write.py -q
"""
import importlib.util
import os
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("run_lab_ckpt", HERE.parent / "run_lab_ckpt.py")
rl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rl)


def test_the_result_is_written_whole_and_its_folder_made(tmp_path):
    out = tmp_path / "a" / "b" / "out.json"
    rl.write_atomic(out, b'{"records": []}')
    assert out.read_bytes() == b'{"records": []}'
    assert os.listdir(out.parent) == ["out.json"]


def test_a_failed_replace_keeps_the_old_file_and_leaves_no_temporary_file(tmp_path, monkeypatch):
    out = tmp_path / "out.json"
    out.write_bytes(b"old")

    def refuse(src, dst):
        raise OSError("replace refused")

    monkeypatch.setattr(rl.os, "replace", refuse)
    with pytest.raises(OSError, match="replace refused"):
        rl.write_atomic(out, b"new")
    assert out.read_bytes() == b"old"
    assert os.listdir(tmp_path) == ["out.json"]


def test_a_failed_write_keeps_the_old_file_and_leaves_no_temporary_file(tmp_path):
    out = tmp_path / "out.json"
    out.write_bytes(b"old")
    with pytest.raises(TypeError):
        rl.write_atomic(out, "not bytes")  # the write itself fails, after the temporary file exists
    assert out.read_bytes() == b"old"
    assert os.listdir(tmp_path) == ["out.json"]


@pytest.mark.skipif(os.name == "nt", reason="POSIX file modes")
def test_the_file_mode_is_the_one_a_plain_write_gives(tmp_path):
    plain, atomic = tmp_path / "plain.json", tmp_path / "atomic.json"
    plain.write_bytes(b"x")  # what run_lab_ckpt.py wrote before (Path.write_bytes); a temporary file starts at 0600
    rl.write_atomic(atomic, b"x")
    assert oct(atomic.stat().st_mode & 0o777) == oct(plain.stat().st_mode & 0o777)
