"""T2 (#891), run.head_chunk: scoring the head in chunks of positions gives the same loss and gradients as one piece.

The KAS v2 head scores every unit at every position, so one 4,096-position row needs 2 GiB of logits in fp32; with
run.head_chunk the trainer scores at most that many positions at a time and recomputes each chunk in the backward pass.
"""
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

TEAM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TEAM / "harness"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_week2_model import fixture  # noqa: E402
from week2.config import validate  # noqa: E402
from week2.model import LanguageModel  # noqa: E402
from train_week2 import scored_ntp_loss  # noqa: E402


def loss_and_grads(model, x, y, chunk):
    model.zero_grad(set_to_none=True)
    loss = scored_ntp_loss(model, x, y, chunk=chunk)
    loss.backward()
    return loss.detach().clone(), {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}


class HeadChunkTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)
        cfg, rows, lengths = fixture()
        self.model = LanguageModel(cfg["model"], rows, lengths)
        g = torch.Generator().manual_seed(11)
        self.x = torch.randint(2, 31, (3, 8), generator=g)
        self.y = torch.randint(2, 31, (3, 8), generator=g)
        self.y[0, :2] = -100          # some unscored positions, as in packed rows
        self.y[2, 5:] = -100

    def test_chunked_loss_and_gradients_match_one_piece(self):
        ref_loss, ref_grads = loss_and_grads(self.model, self.x, self.y, 0)
        for chunk in (1, 3, 7, 100):
            loss, grads = loss_and_grads(self.model, self.x, self.y, chunk)
            torch.testing.assert_close(loss, ref_loss, rtol=1e-6, atol=1e-5)
            self.assertEqual(grads.keys(), ref_grads.keys())
            for name in ref_grads:
                torch.testing.assert_close(grads[name], ref_grads[name], rtol=1e-5, atol=1e-6, msg=name)

    def test_zero_and_large_chunks_are_the_exact_one_piece_path(self):
        ref_loss, _ = loss_and_grads(self.model, self.x, self.y, 0)
        for chunk in (0, 1000):
            loss, _ = loss_and_grads(self.model, self.x, self.y, chunk)
            self.assertTrue(torch.equal(loss, ref_loss))

    def test_config_accepts_only_a_whole_number(self):
        cfg, _, _ = fixture()
        cfg["run"]["head_chunk"] = 1024
        self.assertFalse([e for e in validate(cfg) if "head_chunk" in e])
        for bad in (-1, 1.5, "1024"):
            cfg["run"]["head_chunk"] = bad
            self.assertTrue([e for e in validate(cfg) if "head_chunk" in e], bad)


if __name__ == "__main__":
    unittest.main()
