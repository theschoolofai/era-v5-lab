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


def test_the_write_does_not_change_the_umask(tmp_path, monkeypatch):
    def refuse(mask):  # setting it and back changes it for every thread of the process for a moment
        raise AssertionError("write_atomic changed the umask")

    monkeypatch.setattr(rl.os, "umask", refuse)
    rl.write_atomic(tmp_path / "out.json", b"x")
    assert (tmp_path / "out.json").read_bytes() == b"x"


def test_the_bytes_are_fsynced_before_the_replace(tmp_path, monkeypatch):
    calls, real_fsync, real_replace = [], os.fsync, os.replace
    monkeypatch.setattr(rl.os, "fsync", lambda fd: (calls.append("fsync"), real_fsync(fd)))
    monkeypatch.setattr(rl.os, "replace", lambda src, dst: (calls.append("replace"), real_replace(src, dst)))
    rl.write_atomic(tmp_path / "out.json", b"x")  # else a machine crash after the replace can leave an empty file
    assert calls == ["fsync", "replace"]


@pytest.mark.skipif(os.name == "nt", reason="POSIX file modes")
def test_the_file_mode_is_the_one_a_plain_write_gives(tmp_path):
    plain, atomic = tmp_path / "plain.json", tmp_path / "atomic.json"
    plain.write_bytes(b"x")  # what run_lab_ckpt.py wrote before (Path.write_bytes); a temporary file starts at 0600
    rl.write_atomic(atomic, b"x")
    assert oct(atomic.stat().st_mode & 0o777) == oct(plain.stat().st_mode & 0o777)
