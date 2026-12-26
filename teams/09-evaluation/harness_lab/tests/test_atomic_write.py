"""lm_eval_lab.atomic_write, which writes every lab score, its guard file and the mini-benchmark results.

A result must be readable by whoever reads a plain file here, must be on disk before it takes the result's name, and a
failed write must leave nothing behind. No checkpoint, tokenizer or lm-eval run is needed.

    pytest teams/09-evaluation/harness_lab/tests/test_atomic_write.py -q
"""
import errno
import os
import stat
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import lm_eval_lab  # noqa: E402
from lm_eval_lab import atomic_write  # noqa: E402

OLD, NEW = b'{"records": "old"}\n', b'{"records": "new"}\n'


def names(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.iterdir())


@pytest.fixture
def umask_022():
    old = os.umask(0o022)
    yield 0o022
    os.umask(old)


@pytest.mark.skipif(os.name == "nt", reason="POSIX file modes")
def test_a_new_result_gets_the_mode_a_plain_write_gives(tmp_path, monkeypatch, umask_022):
    """Not the temporary file's 0600, which only the writer can read."""
    monkeypatch.setattr(lm_eval_lab, "_UMASK", umask_022, raising=False)
    plain = tmp_path / "plain.json"
    plain.write_bytes(NEW)

    atomic_write(tmp_path / "result.json", NEW)

    assert oct((tmp_path / "result.json").stat().st_mode & 0o777) == oct(plain.stat().st_mode & 0o777) == "0o644"


def test_the_bytes_are_synced_to_disk_before_the_file_takes_the_results_name(tmp_path, monkeypatch):
    out = tmp_path / "result.json"
    out.write_bytes(OLD)
    events = []
    real_fsync, real_replace = os.fsync, os.replace

    def fsync(fd):
        if not stat.S_ISDIR(os.fstat(fd).st_mode):   # the folder sync has its own test below
            events.append(("fsync", os.fstat(fd).st_size))
        real_fsync(fd)

    def replace(src, dst):
        events.append(("replace", Path(dst).name))
        real_replace(src, dst)

    monkeypatch.setattr(os, "fsync", fsync)
    monkeypatch.setattr(os, "replace", replace)

    atomic_write(out, NEW)

    assert events == [("fsync", len(NEW)), ("replace", "result.json")]   # all the bytes, then the name
    assert out.read_bytes() == NEW


@pytest.mark.skipif(os.name == "nt", reason="Windows cannot open a folder to sync it")
def test_the_folder_is_synced_after_the_file_takes_the_results_name(tmp_path, monkeypatch):
    """The new name is an entry in the folder: without this sync a machine crash can lose the rename itself."""
    out = tmp_path / "result.json"
    events = []
    real_fsync, real_replace = os.fsync, os.replace

    def fsync(fd):
        info = os.fstat(fd)
        events.append("folder" if stat.S_ISDIR(info.st_mode) and info.st_ino == tmp_path.stat().st_ino else "file")
        real_fsync(fd)

    def replace(src, dst):
        events.append("replace")
        real_replace(src, dst)

    monkeypatch.setattr(os, "fsync", fsync)
    monkeypatch.setattr(os, "replace", replace)

    atomic_write(out, NEW)

    assert events == ["file", "replace", "folder"]


@pytest.mark.skipif(os.name == "nt", reason="Windows cannot open a folder to sync it")
def test_a_filesystem_that_cannot_sync_a_folder_still_gets_the_result(tmp_path, monkeypatch):
    """Some filesystems answer EINVAL for a folder. The result is already in place, so the write is not a failure."""
    out = tmp_path / "result.json"
    real_fsync = os.fsync

    def fsync(fd):
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            raise OSError(errno.EINVAL, "this filesystem does not sync folders")
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", fsync)

    atomic_write(out, NEW)

    assert out.read_bytes() == NEW
    assert names(tmp_path) == ["result.json"]


@pytest.mark.skipif(os.name == "nt", reason="Windows cannot open a folder to sync it")
def test_a_folder_sync_that_fails_for_another_reason_is_raised(tmp_path, monkeypatch):
    out = tmp_path / "result.json"
    real_fsync = os.fsync

    def fsync(fd):
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            raise OSError(errno.EIO, "disk error")
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", fsync)

    with pytest.raises(OSError, match="disk error"):
        atomic_write(out, NEW)


def test_a_write_that_fails_keeps_the_old_result_and_leaves_no_temporary_file(tmp_path):
    out = tmp_path / "result.json"
    out.write_bytes(OLD)

    with pytest.raises(TypeError):
        atomic_write(out, "text, not bytes")

    assert out.read_bytes() == OLD
    assert names(tmp_path) == ["result.json"]


def test_a_replace_that_fails_keeps_the_old_result_and_leaves_no_temporary_file(tmp_path, monkeypatch):
    out = tmp_path / "result.json"
    out.write_bytes(OLD)

    def refuse(src, dst):
        raise PermissionError("the old file is open elsewhere")

    monkeypatch.setattr(os, "replace", refuse)

    with pytest.raises(PermissionError):
        atomic_write(out, NEW)

    assert out.read_bytes() == OLD
    assert names(tmp_path) == ["result.json"]


def test_the_process_umask_is_not_changed_by_a_write(tmp_path, monkeypatch, umask_022):
    """Changing the umask, even for a moment, changes it for every thread of the scorer."""
    calls = []
    real_umask = os.umask
    monkeypatch.setattr(os, "umask", lambda mask: (calls.append(mask), real_umask(mask))[1])

    atomic_write(tmp_path / "result.json", NEW)

    assert calls == []


def test_the_folder_is_made_and_the_result_holds_exactly_the_bytes(tmp_path):
    out = tmp_path / "a" / "b" / "result.json"

    atomic_write(out, NEW)

    assert out.read_bytes() == NEW
    assert names(out.parent) == ["result.json"]
