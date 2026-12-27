"""A restore refused for its environment does not fence the attempt that owns the run.

In simple words: each attempt claims the run (epoch + 1 in latest.json) before it restores, and from then on an older
attempt cannot commit. The pins were checked before the claim, but the environment (image, torch/CUDA/NCCL, config,
tokenizer, dictionary) only after it. So a second start with another config was refused (EnvMismatchError, exit 78)
and still took the claim: the healthy attempt's next save was fenced, and both stopped. Now the environment of the
commit latest.json names is checked before the claim, and a refusal leaves latest.json as it was.

Run: python -m pytest -q support/tests/test_ckpt_env_refusal_before_claim.py (from teams/07-infrastructure)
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
from common.events import read_all  # noqa: E402
from trainer.tiny import SyntheticLoader, TinyLM, make_probe_fn  # noqa: E402


class Attempt:
    """One attempt of run "r" on a shared folder store, with its own node disk and config file."""

    def __init__(self, tmp_path, name, config_text):
        cfg = tmp_path / f"{name}.yaml"
        cfg.write_text(config_text)
        self.cp = Checkpointer("r", str(tmp_path / f"nvme-{name}"), str(tmp_path / "store"), seed=1,
                               config_path=str(cfg), upload_timeout_s=5)
        self.model, self.loader, self.probe = TinyLM(1), SyntheticLoader(1, 8, 0, 1), make_probe_fn(1)
        self.optim = torch.optim.AdamW(self.model.parameters(), lr=1e-3)

    def restore(self, **kw):
        return self.cp.restore(self.model, self.optim, self.loader, self.probe, **kw)

    def save(self, step):
        out = self.cp.save(step, self.model, self.optim, self.loader, self.probe)
        if self.cp._thread is not None:
            self.cp._thread.join(10)   # the upload finishes before the next step, as 600 s later in a run
        return out


@pytest.fixture
def events(tmp_path):
    env = {"V5_EVENTS_DIR": str(tmp_path / "events"), "V5_ASYNC_SAVE": "0"}
    with mock.patch.dict(os.environ, env):
        yield lambda: [e["event"] for e in read_all(env["V5_EVENTS_DIR"])]


def latest(a):
    return a.cp.store.get_json("latest.json")


def test_a_start_with_another_config_is_refused_without_fencing_the_live_attempt(tmp_path, events):
    live = Attempt(tmp_path, "live", "lr: 1\n")
    assert live.restore() is None
    live.save(2)
    assert (latest(live)["step"], latest(live)["epoch"]) == (2, 1)

    wrong = Attempt(tmp_path, "wrong", "lr: 2\n")      # a second start, with an edited config
    with pytest.raises(ckpt_module.EnvMismatchError):
        wrong.restore()
    assert latest(live)["epoch"] == 1, "the refused attempt took the claim"

    live.save(4)                                      # the live attempt's next interval save commits
    assert not live.cp.fenced
    assert (latest(live)["step"], latest(live)["epoch"]) == (4, 1)
    assert "checkpoint.fenced" not in events()


def test_control_the_same_config_claims_and_fences_the_older_attempt(tmp_path, events):
    old = Attempt(tmp_path, "old", "lr: 1\n")
    assert old.restore() is None
    old.save(2)

    new = Attempt(tmp_path, "new", "lr: 1\n")          # a real restart: it takes the run over
    assert new.restore()["step"] == 2
    assert latest(new)["epoch"] == 2

    old.save(4)                                       # the older attempt can no longer commit
    assert old.cp.fenced and latest(new)["step"] == 2


def test_control_allow_env_change_still_restores_and_claims(tmp_path, events):
    live = Attempt(tmp_path, "live", "lr: 1\n")
    assert live.restore() is None
    live.save(2)

    changed = Attempt(tmp_path, "changed", "lr: 2\n")
    assert changed.restore(allow_env_change=True)["step"] == 2
    assert latest(changed)["epoch"] == 2
