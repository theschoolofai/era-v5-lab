"""wait() is False when the newest save() was skipped, so a trainer does not exit 0 with its final state unsaved.

Run from teams/07-infrastructure/:  python -m pytest -q ckpt/test_skipped_save_wait.py   (CPU only, a few seconds)

In simple words: save() returns False when the node disk cannot hold the checkpoint, and the save never runs. wait()
used to compare the last commit with the step of the newest save that did run, so a skipped final save still read as
committed, and train.py exited 0 with the final state unsaved. Now wait() reports False for a skipped newest save, and
a save that runs after it is reported as committed again.
"""
import sys
from pathlib import Path

import pytest
import torch

TEAM = Path(__file__).resolve().parents[1]
SIM = TEAM / "support" / "simulation"              # the tiny test trainer
sys.path[:0] = [str(TEAM), str(SIM)]
from ckpt.ckpt import Checkpointer  # noqa: E402
from trainer.tiny import SyntheticLoader, TinyLM, lm_loss, make_probe_fn  # noqa: E402

SEED = 1234
FULL_DISK = 1e15      # more room than any disk has: save() skips for lack of space


def train(model, optim, loader, n):
    for _ in range(n):
        ntp, mtp = lm_loss(model, loader.next())
        optim.zero_grad(set_to_none=True)
        (ntp + 0.0 * mtp).backward()
        optim.step()


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setenv("V5_EVENTS_DIR", str(tmp_path / "events"))
    model = TinyLM(SEED)
    optim = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loader = SyntheticLoader(SEED, 8, 0, 1)
    probe = make_probe_fn(SEED)
    ck = Checkpointer("r", str(tmp_path / "nvme"), str(tmp_path / "s3"))

    def train_and_save(step, reason="interval"):
        train(model, optim, loader, 2)
        return ck.save(step, model, optim, loader, probe, reason=reason)
    return ck, train_and_save


def test_wait_is_false_when_the_newest_save_was_skipped_for_disk_space(run):
    ck, save = run
    assert save(2) and ck.wait()
    ck.nvme_headroom = FULL_DISK
    assert save(4, reason="final") is False
    assert ck.wait() is False
    assert ck.last_commit_step == 2       # step 4 never ran, and nothing says it did


def test_a_save_that_runs_after_a_skipped_one_is_reported_as_committed(run):
    ck, save = run
    assert save(2) and ck.wait()
    headroom = ck.nvme_headroom
    ck.nvme_headroom = FULL_DISK
    assert save(4) is False
    ck.nvme_headroom = headroom
    assert save(6) and ck.wait()
    assert ck.last_commit_step == 6


def test_a_first_save_skipped_for_disk_space_is_not_reported_as_committed(run):
    ck, save = run
    ck.last_rank_bytes = 1 << 20          # the disk check sizes the next save from the last one: make it need room
    ck.nvme_headroom = FULL_DISK
    assert save(2) is False
    assert ck.wait() is False
    assert ck.last_commit_step is None


def test_a_save_skipped_behind_a_given_up_upload_also_makes_wait_false(run):
    from ckpt.ckpt import Timer
    ck, save = run
    assert save(2) and ck.wait()
    assert ck._skip_behind_given_up(4, True, Timer()) is True     # the shared skip of both backends
    assert ck.wait() is False


def test_the_deepspeed_backend_reports_a_skipped_disk_full_save_too(run, tmp_path, monkeypatch):
    import ckpt.ds_ckpt as ds
    ck = ds.DSCheckpointer("r", str(tmp_path / "nvme_ds"), str(tmp_path / "s3_ds"))
    ck._saved_step, ck.last_commit_step = 2, 2                     # as after a committed save of step 2
    monkeypatch.setattr(ds, "ds_digest", lambda model: ("d", [], {}, "w"))   # no DeepSpeed engine needed
    ck.last_rank_bytes, ck.nvme_headroom = 1, FULL_DISK            # a size from the earlier save, and no room
    assert ck.save(4, None, None, None, None, reason="final") is False
    assert ck.wait() is False
