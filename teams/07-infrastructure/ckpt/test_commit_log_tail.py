"""Test the folder-store commit log after a writer leaves an unfinished record."""
import json
import sys
from pathlib import Path

import pytest

TEAMS = Path(__file__).resolve().parents[2]
TEAM = TEAMS / "07-infrastructure"
sys.path[:0] = [str(TEAM), str(TEAM / "queue"), str(TEAMS / "09-evaluation" / "harness_lab")]
from ckpt.ckpt import Checkpointer, run_retention  # noqa: E402
from ckpt.store import LocalStore, StoreReadError, read_commit_log  # noqa: E402
from eval_watcher import CommitLog  # noqa: E402
from job_queue import start_mode  # noqa: E402

parametrize = pytest.mark.parametrize


def checkpoint(store, step, epoch=1):
    path = f"main/step_{step:08d}-e{epoch}"
    record = {"path": path, "step": step, "epoch": epoch, "branch": "main", "reason": "interval"}
    manifest = {k: {} for k in ("files", "env", "keys", "probe_loss", "frozen")}
    manifest.update(step=step, world_size=1, state_digest="fixture", tokens=32, next_batch=None)
    store.put_json(f"{path}/MANIFEST.json", manifest)
    store.put_json("latest.json", record)
    return record


def checkpointer(store):
    ck = object.__new__(Checkpointer)
    ck.store = store
    return ck


def test_incomplete_local_tail_keeps_resume_and_next_eval_working(tmp_path):
    run = tmp_path / "run"
    store = LocalStore(str(run))
    first = checkpoint(store, 1)
    store.append_line("commits.jsonl", json.dumps(first))
    log = run / "commits.jsonl"
    prefix = log.read_bytes()
    # Cut inside UTF-8 to ensure framing happens before decoding.
    with log.open("ab") as f:
        f.write(b'{"step":2,"note":"\xe2\x82')

    assert start_mode(str(tmp_path), "run", tries=1) == "resume"
    assert checkpointer(store).candidates() == [first]
    watcher = CommitLog(run)
    assert watcher.read() == [first]
    with pytest.raises(StoreReadError, match="retention cannot decide"):
        run_retention(str(run), dry_run=True)
    assert log.read_bytes().startswith(prefix)

    third = checkpoint(store, 3, epoch=2)
    store.append_line("commits.jsonl", json.dumps(third))
    assert log.read_bytes() == prefix + (json.dumps(third) + "\n").encode()
    assert watcher.read() == [first, third]
    assert checkpointer(store).candidates() == [third, first]
    assert third["path"] in run_retention(str(run), dry_run=True)["protected"]


@parametrize("prefix", [b"", b"older record\n"])
def test_append_recovers_a_tail_larger_than_one_read_block(tmp_path, prefix):
    store = LocalStore(str(tmp_path))
    log = tmp_path / "commits.jsonl"
    log.write_bytes(prefix + b"x" * 70000)
    store.append_line(log.name, "new record")
    assert log.read_bytes() == prefix + b"new record\n"


def test_torn_tail_without_candidate_blocks_start(tmp_path):
    run = tmp_path / "run"
    store = LocalStore(str(run))
    (run / "commits.jsonl").write_bytes(b'{"step":')
    with pytest.raises(OSError, match="unfinished last record"):
        start_mode(str(tmp_path), "run", tries=1)
    with pytest.raises(StoreReadError, match="unfinished last record"):
        checkpointer(store).candidates()


def test_malformed_complete_record_is_never_discarded(tmp_path):
    run = tmp_path / "run"
    store = LocalStore(str(run))
    first = checkpoint(store, 1)
    log = run / "commits.jsonl"
    log.write_bytes(b'{"step":\n')
    store.append_line(log.name, json.dumps(first))
    assert log.read_bytes().startswith(b'{"step":\n')
    with pytest.raises(StoreReadError, match="line 1 is invalid JSON"):
        read_commit_log(store)
    with pytest.raises(OSError, match="line 1 is invalid JSON"):
        start_mode(str(tmp_path), "run", tries=1)
    with pytest.raises(StoreReadError, match="line 1 is invalid JSON"):
        run_retention(str(run), dry_run=True)
