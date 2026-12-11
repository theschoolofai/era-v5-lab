"""Process-level tests for LocalStore's advisory lock (CPU only)."""
import multiprocessing
import os
import sys
import time
from pathlib import Path

import pytest

TEAM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TEAM))
from ckpt.store import LocalStore  # noqa: E402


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


def _join_ok(process):
    process.join(6)
    assert not process.is_alive(), f"{process.name} did not exit"
    assert process.exitcode == 0, f"{process.name} exited with {process.exitcode}"


def test_lock_serializes_processes_and_never_unlinks_lock_file(tmp_path):
    """A waiting writer cannot enter while the current process owns the key lock."""
    ctx = multiprocessing.get_context("spawn")
    first_entered = ctx.Event()
    release_first = ctx.Event()
    second_entered = ctx.Event()
    first = ctx.Process(target=_hold_lock, args=(str(tmp_path), first_entered, release_first))
    second = ctx.Process(target=_try_lock, args=(str(tmp_path), second_entered))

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
    entered_while_held = second_entered.wait(0.15)
    release_first.set()
    _join_ok(first)
    _join_ok(second)
    assert not entered_while_held, "second process entered while first still held a stale-mtime lock"
    assert second_entered.is_set(), "second process did not acquire the released lock"
    lock_files = list(lock_dir.glob("*.lock"))
    assert len(lock_files) == 1 and lock_files[0].exists(), "lock inode must persist for all waiters"
    assert LocalStore(str(tmp_path)).list() == [], "lock metadata must not appear as stored objects"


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
