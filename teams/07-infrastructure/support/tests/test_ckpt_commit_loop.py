"""Consecutive failed commits hold the run (ckpt.py CommitLoopError, cause commit_loop).

In simple words: a save whose upload or commit fails is an event (checkpoint.failed) and training goes on, by design
(ADR 0001 §2: the next interval tries again). With nothing else, a store that stays broken lets the run train for
days with no committed checkpoint; only a page (CK-03) could stop it. These tests pin the new rule: after
COMMITLOOP_N failed commits in a row (default 3) the next save() raises CommitLoopError, which the trainer maps to
exit 78 with cause commit_loop, and a commit that succeeds resets the count.

Run:  python -m pytest -q support/tests/test_ckpt_commit_loop.py        (from teams/07-infrastructure)
"""
import os
import sys
from unittest import mock

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SUB = os.path.join(HERE, "..", "..")
SIM = os.path.join(HERE, "..", "simulation")
sys.path[:0] = [SUB, SIM]
from ckpt import ckpt as ckpt_module  # noqa: E402
from ckpt.ckpt import Checkpointer  # noqa: E402
from ckpt.store import LocalStore  # noqa: E402
from common.events import read_all  # noqa: E402
from trainer.tiny import SyntheticLoader, TinyLM, lm_loss, make_probe_fn  # noqa: E402


def train(model, optim, loader, n):
    for _ in range(n):
        ntp, mtp = lm_loss(model, loader.next())
        optim.zero_grad(set_to_none=True)
        (ntp + 0.0 * mtp).backward()
        optim.step()


class Run:
    """One in-process Checkpointer over a folder store whose put_file fails for the steps named in `failing`."""

    def __init__(self, tmp_path, failing, env=None):
        self.failing = set(failing)
        self.env = {"V5_EVENTS_DIR": str(tmp_path / "events"), "V5_ASYNC_SAVE": "0", **(env or {})}
        self.patch_env = mock.patch.dict(os.environ, self.env)
        self.patch_env.start()
        self.cp = Checkpointer("r", str(tmp_path / "nvme"), str(tmp_path / "store"), seed=1, upload_timeout_s=5)
        self.model, self.loader, self.probe = TinyLM(1), SyntheticLoader(1, 8, 0, 1), make_probe_fn(1)
        self.optim = torch.optim.AdamW(self.model.parameters(), lr=1e-3)
        assert self.cp.restore(self.model, self.optim, self.loader, self.probe) is None
        real = LocalStore.put_file
        failing = self.failing

        def put_file(store, src, key):
            if any(f"step_{s:08d}" in key for s in failing):
                raise OSError(28, "No space left on device (simulated persistent store failure)")
            return real(store, src, key)
        self.patch_put = mock.patch.object(LocalStore, "put_file", put_file)
        self.patch_put.start()

    def save(self, step):
        """An interval save as the trainer does it: save(), no wait(); the upload thread is joined so its outcome
        has happened before the next save, as it would have 600 s later."""
        train(self.model, self.optim, self.loader, 2)
        out = self.cp.save(step, self.model, self.optim, self.loader, self.probe)
        if self.cp._thread is not None:
            self.cp._thread.join(10)
        return out

    def events(self):
        return [(e["event"], e.get("step"), e.get("cause")) for e in read_all(self.env["V5_EVENTS_DIR"])
                if e["event"].startswith("checkpoint.")]

    def close(self):
        self.patch_put.stop()
        self.patch_env.stop()


def test_three_failed_commits_in_a_row_hold_the_run(tmp_path):
    run = Run(tmp_path, failing={4, 6, 8})
    try:
        assert run.save(2) is True and run.cp.last_commit_step == 2
        for step in (4, 6, 8):
            assert run.save(step) is True        # a failed commit is an event; the save call itself returns
        assert run.cp.last_commit_step == 2
        with pytest.raises(ckpt_module.CommitLoopError) as held:
            run.save(10)
        assert held.value.cause == "commit_loop"
        assert "3 commits in a row" in str(held.value) and "committed step is 2" in str(held.value)
        events = run.events()
        assert [e for e in events if e[0] == "checkpoint.failed"] == [
            ("checkpoint.failed", 4, "OSError"), ("checkpoint.failed", 6, "OSError"), ("checkpoint.failed", 8, "OSError")]
        assert ("checkpoint.commit_loop", 10, "commit_loop") in events
        assert run.cp.store.get_json("latest.json")["step"] == 2    # nothing after step 2 was ever committed
    finally:
        run.close()


def test_a_commit_that_succeeds_resets_the_count(tmp_path):
    run = Run(tmp_path, failing={4, 6, 10, 12})
    try:
        for step in (2, 4, 6, 8, 10, 12):
            assert run.save(step) is True
        assert run.cp.last_commit_step == 8
        assert run.save(14) is True                 # two failures since the last commit: no hold yet
        assert run.cp.last_commit_step == 14
    finally:
        run.close()


def test_commitloop_n_is_the_setting_and_zero_turns_the_hold_off(tmp_path):
    run = Run(tmp_path / "one", failing={4}, env={"COMMITLOOP_N": "1"})
    try:
        assert run.save(2) is True and run.save(4) is True
        with pytest.raises(ckpt_module.CommitLoopError):
            run.save(6)
    finally:
        run.close()
    run = Run(tmp_path / "off", failing={4, 6, 8, 10}, env={"COMMITLOOP_N": "0"})
    try:
        for step in (2, 4, 6, 8, 10, 12):
            assert run.save(step) is True           # the old behaviour, on request
        assert run.cp.last_commit_step == 12
    finally:
        run.close()


def test_a_full_local_disk_counts_as_a_failed_commit(tmp_path):
    """save() skips the save with checkpoint.failed cause=nvme_full when the node's disk cannot hold it (Team 7's
    second read of #2044): a skipped save protects nothing, so a disk that stays full holds the run as well."""
    run = Run(tmp_path, failing=set())
    try:
        assert run.save(2) is True and run.cp.last_commit_step == 2
        full = mock.Mock(return_value=mock.Mock(free=0, total=1, used=1))
        with mock.patch.object(ckpt_module.shutil, "disk_usage", full):
            for step in (4, 6, 8):
                assert run.save(step) is False       # skipped, as before
            with pytest.raises(ckpt_module.CommitLoopError):
                run.save(10)
        events = run.events()
        assert [e for e in events if e[0] == "checkpoint.failed"] == [
            ("checkpoint.failed", 4, "nvme_full"), ("checkpoint.failed", 6, "nvme_full"), ("checkpoint.failed", 8, "nvme_full")]
        assert run.cp.last_commit_step == 2
    finally:
        run.close()


def test_commit_loop_is_in_team_7s_cause_catalogue():
    import sys
    sys.path.insert(0, SUB)
    from common.reasons import CAUSES
    assert "commit_loop" in CAUSES and CAUSES["commit_loop"]["severity"] == "high"


def test_the_error_is_a_checkpoint_error_the_trainer_maps_to_a_hold():
    assert issubclass(ckpt_module.CommitLoopError, ckpt_module.CheckpointError)
    assert ckpt_module.CommitLoopError("x").cause == "commit_loop"
