"""The probe-loss proof is checked only on the kind of device the checkpoint was saved on (by design, ckpt/README.md 4).

A save records the probe loss under its device class (`cpu`, `cuda:<GPU model>`), because CPU and each GPU model give
different, but repeatable, bits. A restore on another device class has no saved value to compare with, so the probe
proof is skipped there. The restore goes on, and `restore.done` says so with `probe_recorded: false`. The other
proofs (state digest, scalars, next batch, frozen fingerprints) still run. On the same device class a wrong probe
value is still refused.

Team 12 raised this on 12 Dec. Team 7 keeps it (Suresh, 15 Dec) and documents it; these tests pin what the README says.

  cd teams/07-infrastructure/support/tests && python -m pytest test_ckpt_probe_device_class.py -q
"""

import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

import torch

HERE = Path(__file__).resolve().parent
TEAM7 = HERE.parents[1]
sys.path[:0] = [str(TEAM7), str(HERE.parent / "simulation")]
from ckpt.ckpt import CheckpointError, Checkpointer  # noqa: E402
from common.events import read_all  # noqa: E402
from trainer.tiny import SyntheticLoader, TinyLM, lm_loss, make_probe_fn  # noqa: E402

SEED = 1234
OTHER = "cuda:Another GPU model (test)"


def tiny_state():
    model = TinyLM(SEED)
    return model, torch.optim.AdamW(model.parameters(), lr=1e-3), SyntheticLoader(SEED, 8, 0, 1), make_probe_fn(SEED)


def other_bits(probe_fn):
    """A probe whose loss differs in the last bits, as the same batch on another device would."""
    return lambda model: probe_fn(model) * (1 + 2 ** -20)


class ProbeDeviceClassTests(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        tmp = self._tmp.name
        self.remote = os.path.join(tmp, "store")
        self.events = os.path.join(tmp, "events")
        self.env = mock.patch.dict(os.environ, {"V5_EVENTS_DIR": self.events, "V5_ASYNC_SAVE": "0"})
        self.env.start()
        self.n = 0
        ck, (model, optim, loader, probe) = self.checkpointer(), tiny_state()
        ck.restore(model, optim, loader, probe)
        for _ in range(2):
            ntp, mtp = lm_loss(model, loader.next())
            optim.zero_grad(set_to_none=True)
            (ntp + 0.0 * mtp).backward()
            optim.step()
        ck.save(2, model, optim, loader, probe)
        self.assertTrue(ck.wait())

    def tearDown(self):
        self.env.stop()
        self._tmp.cleanup()

    def checkpointer(self):
        self.n += 1
        return Checkpointer("run", os.path.join(self._tmp.name, f"nvme{self.n}"), self.remote, seed=SEED)

    def restore_done(self):
        return [e for e in read_all(self.events) if e["event"] == "restore.done"][-1]

    def test_another_device_class_skips_the_probe_proof_and_says_so(self):
        model, optim, loader, probe = tiny_state()
        with mock.patch("ckpt.ckpt.device_class", return_value=OTHER):
            info = self.checkpointer().restore(model, optim, loader, other_bits(probe))
        self.assertEqual(info["step"], 2)
        self.assertIs(self.restore_done()["probe_recorded"], False)

    def test_same_device_class_refuses_a_different_probe_value(self):
        model, optim, loader, probe = tiny_state()
        with self.assertRaisesRegex(CheckpointError, "probe loss bits"):
            self.checkpointer().restore(model, optim, loader, other_bits(probe))

    def test_control_same_device_class_and_same_probe_restores_and_compares(self):
        model, optim, loader, probe = tiny_state()
        info = self.checkpointer().restore(model, optim, loader, probe)
        self.assertEqual(info["step"], 2)
        self.assertIs(self.restore_done()["probe_recorded"], True)


if __name__ == "__main__":
    unittest.main()
