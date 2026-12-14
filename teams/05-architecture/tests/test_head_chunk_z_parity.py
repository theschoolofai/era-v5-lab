"""#1889: run.head_chunk holds on the z-loss path, with the same sums and gradients as one piece.

Any run.z_loss_weight other than None, 0.0 included, scores the head through scored_ntp_and_z, which ignored
run.head_chunk and scored every position of a microbatch in one call. It now chunks as scored_ntp_loss does (#891):
at most `chunk` positions per head call, each recomputed in the backward pass, and the KAS head's row dropout drawn
once and passed to every chunk. These tests check the NLL, z and z squared sums and the gradients against one piece,
with dropout on and in bf16, as test_head_chunk.py does for scored_ntp_loss.

  cd teams/05-architecture/tests && python -m pytest test_head_chunk_z_parity.py -q
"""
from pathlib import Path
import sys
import tempfile
import unittest

import torch

TEAM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TEAM / "harness"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_head_chunk import kas_model  # noqa: E402
from test_week2_model import fixture  # noqa: E402
from week2.model import LanguageModel  # noqa: E402
from train_week2 import scored_ntp_and_z  # noqa: E402

Z_WEIGHT = 0.1


def sums_and_grads(model, x, y, chunk, seed=None, autocast=None):
    """(NLL, z, z squared) sums and the gradients of NLL + Z_WEIGHT x z squared, as the z-loss trains."""
    model.zero_grad(set_to_none=True)
    if seed is not None:
        torch.manual_seed(seed)
    if autocast:
        with torch.autocast(device_type=autocast, dtype=torch.bfloat16):
            nll, z, z2 = scored_ntp_and_z(model, x, y, chunk=chunk)
    else:
        nll, z, z2 = scored_ntp_and_z(model, x, y, chunk=chunk)
    (nll + Z_WEIGHT * z2).backward()
    sums = torch.stack((nll.detach(), z.detach(), z2.detach()))
    return sums, {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}


def batch():
    g = torch.Generator().manual_seed(11)
    x = torch.randint(2, 31, (3, 8), generator=g)
    y = torch.randint(2, 31, (3, 8), generator=g)
    y[0, :2] = -100          # some unscored positions, as in packed rows
    y[2, 5:] = -100
    return x, y


class Match:
    def assert_match(self, a, b, rtol, atol):
        torch.testing.assert_close(a[0], b[0], rtol=rtol, atol=atol)
        self.assertEqual(a[1].keys(), b[1].keys())
        for name in b[1]:
            torch.testing.assert_close(a[1][name], b[1][name], rtol=rtol, atol=atol, msg=name)


class ZHeadChunkTests(Match, unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)
        cfg, rows, lengths = fixture()
        self.model = LanguageModel(cfg["model"], rows, lengths)
        self.x, self.y = batch()

    def test_chunked_sums_and_gradients_match_one_piece(self):
        ref = sums_and_grads(self.model, self.x, self.y, 0)
        for chunk in (1, 3, 7, 100):
            self.assert_match(sums_and_grads(self.model, self.x, self.y, chunk), ref, 1e-5, 1e-6)

    def test_zero_and_large_chunks_are_the_exact_one_piece_path(self):
        ref, _ = sums_and_grads(self.model, self.x, self.y, 0)
        for chunk in (0, 1000):
            sums, _ = sums_and_grads(self.model, self.x, self.y, chunk)
            self.assertTrue(torch.equal(sums, ref))

    def test_each_head_call_scores_at_most_the_chunk(self):
        sizes = []
        hook = self.model.head.register_forward_hook(lambda module, args, out: sizes.append(args[0].shape[0]))
        self.addCleanup(hook.remove)
        sums_and_grads(self.model, self.x, self.y, 2)
        scored = int((self.y != -100).sum())
        self.assertLessEqual(max(sizes), 2, sizes)
        self.assertGreaterEqual(sum(sizes), scored, sizes)   # every scored position reaches the head


class KASZHeadChunkTests(Match, unittest.TestCase):
    """With the KAS head's row dropout on, the chunks share one mask, and in bf16 (TSAI's review of #891)."""

    def setUp(self):
        torch.manual_seed(3)
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.model = kas_model(root.name).train()
        self.model.head.tok_dropout = 0.3
        self.x, self.y = batch()

    def test_dropout_is_on_and_the_chunks_share_one_mask(self):
        ref = sums_and_grads(self.model, self.x, self.y, 0, seed=5)
        other = sums_and_grads(self.model, self.x, self.y, 0, seed=6)
        self.assertFalse(torch.equal(ref[0], other[0]))
        self.assertIn("head.tok_u", ref[1])
        for chunk in (1, 3, 7):
            self.assert_match(sums_and_grads(self.model, self.x, self.y, chunk, seed=5), ref, 1e-5, 1e-5)

    def test_the_rng_after_a_chunked_step_is_the_one_piece_steps(self):
        after = []
        for chunk in (0, 3):
            sums_and_grads(self.model, self.x, self.y, chunk, seed=5)
            after.append(torch.rand(4))
        torch.testing.assert_close(after[0], after[1], rtol=0, atol=0)

    def test_bf16_autocast_matches_within_bf16_tolerance(self):
        ref = sums_and_grads(self.model, self.x, self.y, 0, seed=5, autocast="cpu")
        for chunk in (1, 3, 7):
            self.assert_match(sums_and_grads(self.model, self.x, self.y, chunk, seed=5, autocast="cpu"), ref, 2e-2, 2e-2)


if __name__ == "__main__":
    unittest.main()
