"""Process-level tests for LocalStore's advisory lock (CPU only)."""
import errno
import multiprocessing
import os
import sys
import time
from pathlib import Path
from unittest.mock import patch

import pytest

TEAM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TEAM))
from ckpt.store import LocalStore  # noqa: E402

fcntl = pytest.importorskip("fcntl")
parametrize = pytest.mark.parametrize


def _hold_lock(root, entered, release):
    store = LocalStore(root)
    with store._lock("claim.json"):
        entered.set()
        if not release.wait(5):
            raise TimeoutError("test parent did not release the lock")


def _try_lock(root, entered):
    store = LocalStore(root)
    with store._lock("claim.json"):
        entered.set()


def _write_with_contention_check(root, kind, checked, contended, done):
    store = LocalStore(root)
    flock = fcntl.flock

    def observe_flock(fd, operation):
        try:
            return flock(fd, operation)
        except OSError as exc:
            if exc.errno in (errno.EACCES, errno.EAGAIN):
                contended.set()
                checked.set()
            raise

    try:
        with patch.object(fcntl, "flock", observe_flock):
            if kind == "put_json_if":
                store.put_json_if("claim.json", {"who": "second"}, None)
            else:
                store.append_line("claim.json", "second")
        done.set()
    finally:
        checked.set()  # Wake the parent even if the write bypassed flock or failed.


def _join_ok(process):
    process.join(6)
    assert not process.is_alive(), f"{process.name} did not exit"
    assert process.exitcode == 0, f"{process.name} exited with {process.exitcode}"


@parametrize("kind", ["put_json_if", "append_line"])
def test_store_writes_wait_for_the_key_lock(tmp_path, kind):
    """Both write methods must contend on the live holder, regardless of lock-file age."""
    ctx = multiprocessing.get_context("spawn")
    first_entered = ctx.Event()
    release_first = ctx.Event()
    checked, contended, done = ctx.Event(), ctx.Event(), ctx.Event()
    first = ctx.Process(target=_hold_lock, args=(str(tmp_path), first_entered, release_first))
    second = ctx.Process(
        target=_write_with_contention_check,
        args=(str(tmp_path), kind, checked, contended, done),
    )

    first.start()
    assert first_entered.wait(3), "first process did not acquire the lock"
    lock_dir = tmp_path / ".locks"
    lock_files = list(lock_dir.glob("*.lock"))
    legacy_lock = tmp_path / "claim.json.lock"
    legacy_lock.touch(exist_ok=True)
    # Simulate an old lock's stale mtime. The previous O_EXCL implementation treated this as
    # proof of process death and deleted it even while its owner was alive.
    stale_time = time.time() - 120
    for path in [*lock_files, legacy_lock]:
        if path.exists():
            os.utime(path, (stale_time, stale_time))

    second.start()
    try:
        attempted = checked.wait(3)
        saw_contention = contended.is_set()
        finished_while_held = done.is_set()
    finally:
        release_first.set()
        _join_ok(first)
        _join_ok(second)
    assert attempted, "writer did not reach the lock or complete the write"
    assert saw_contention and not finished_while_held, f"{kind} bypassed the live owner's lock"
    assert done.is_set(), f"{kind} did not finish after release"
    assert len(lock_files) == 1 and lock_files[0].exists(), "lock file must persist for all waiters"
    store = LocalStore(str(tmp_path))
    if kind == "put_json_if":
        assert store.get_json("claim.json") == {"who": "second"}
    else:
        assert store.get_text("claim.json") == "second\n"
    assert [item["key"] for item in store.list()] == ["claim.json"]


def test_process_exit_releases_lock_without_stale_file_reaping(tmp_path):
    """The kernel releases flock on process death; the next writer reuses the same lock file."""
    ctx = multiprocessing.get_context("spawn")
    entered = ctx.Event()
    release = ctx.Event()
    first = ctx.Process(target=_hold_lock, args=(str(tmp_path), entered, release))
    first.start()
    assert entered.wait(3), "first process did not acquire the lock"
    first.terminate()
    first.join(3)
    assert first.exitcode is not None

    second_entered = ctx.Event()
    second = ctx.Process(target=_try_lock, args=(str(tmp_path), second_entered))
    second.start()
    assert second_entered.wait(3), "kernel-held lock was not released when owner exited"
    _join_ok(second)
    assert len(list((tmp_path / ".locks").glob("*.lock"))) == 1
