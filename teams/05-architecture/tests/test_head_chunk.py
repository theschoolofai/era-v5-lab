"""T2 (#891), run.head_chunk: scoring the head in chunks of positions gives the same loss and gradients as one piece.

The KAS v2 head scores every unit at every position, so one 4,096-position row needs 2 GiB of logits in fp32; with
run.head_chunk the trainer scores at most that many positions at a time and recomputes each chunk in the backward pass.

TSAI's review of #891 (30 Nov) asked for the same check with head dropout on and in bf16, and for the chunk to come
from a memory budget: `KASHeadChunkTests` and `BudgetTests`.
"""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

TEAM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TEAM / "harness"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_week2_model import fixture  # noqa: E402
from week2.config import validate  # noqa: E402
from week2.model import LanguageModel  # noqa: E402
from train_week2 import HEAD_CHUNK_MULTIPLE, head_chunk_size, scored_ntp_loss  # noqa: E402


def loss_and_grads(model, x, y, chunk, seed=None, autocast=None):
    """Loss and gradients; `seed` resets the RNG first (the head's dropout draws from it); `autocast` a device type."""
    model.zero_grad(set_to_none=True)
    if seed is not None:
        torch.manual_seed(seed)
    if autocast:
        with torch.autocast(device_type=autocast, dtype=torch.bfloat16):
            loss = scored_ntp_loss(model, x, y, chunk=chunk)
    else:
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


def kas_model(root):
    """The fixture model with the KAS v2 head (whose tok_u row dropout is the head dropout), as test_week2_kas_v2."""
    cfg, rows, lengths = fixture()
    rows = np.pad(rows, ((0, 0), (0, 28)))
    count = len(rows)
    path = Path(root) / "counts.json"
    path.write_text(json.dumps({
        "tokenizer_sha256": "a" * 64, "vocab_size": count, "total": [1] * count, "special_ids": [0, 1], "eos_id": 0,
        "summary": {"tokens": count, "ids_seen": count, "ids_zero": 0, "special_ids_seen": 2, "docs": 1},
        "sources": {"fixture": {"sha256": "b" * 64, "bytes": count, "tokens": count, "docs": 1}}}))
    cfg["model"].update(head_mode="kas_v2", ke_max_pos=32, kas_prior={
        "path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "tokenizer_sha256": "a" * 64, "add_eos_per_document": False})
    return LanguageModel(cfg["model"], rows, lengths)


class KASHeadChunkTests(unittest.TestCase):
    """TSAI's review of #891: loss and gradients match the one-piece path with head dropout on, and in bf16."""

    def setUp(self):
        torch.manual_seed(3)
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.model = kas_model(root.name).train()
        self.model.head.tok_dropout = 0.3            # well above the 0.05 default, so a different mask shows
        g = torch.Generator().manual_seed(11)
        self.x = torch.randint(2, 31, (3, 8), generator=g)
        self.y = torch.randint(2, 31, (3, 8), generator=g)
        self.y[0, :2] = -100
        self.y[2, 5:] = -100

    def assert_match(self, a, b, rtol, atol):
        torch.testing.assert_close(a[0], b[0], rtol=rtol, atol=atol)
        self.assertEqual(a[1].keys(), b[1].keys())
        for name in b[1]:
            torch.testing.assert_close(a[1][name], b[1][name], rtol=rtol, atol=atol, msg=name)

    def test_dropout_is_on_and_the_chunks_share_one_mask(self):
        ref = loss_and_grads(self.model, self.x, self.y, 0, seed=5)
        other = loss_and_grads(self.model, self.x, self.y, 0, seed=6)
        self.assertFalse(torch.equal(ref[0], other[0]))                  # the mask changes the loss: dropout is on
        self.assertIn("head.tok_u", ref[1])
        for chunk in (1, 3, 7):
            self.assert_match(loss_and_grads(self.model, self.x, self.y, chunk, seed=5), ref, 1e-5, 1e-6)

    def test_the_rng_after_a_chunked_step_is_the_one_piece_steps(self):
        """One mask is drawn whatever the chunk, so the next step's random numbers do not depend on the chunk."""
        after = []
        for chunk in (0, 3):
            loss_and_grads(self.model, self.x, self.y, chunk, seed=5)
            after.append(torch.rand(4))
        torch.testing.assert_close(after[0], after[1], rtol=0, atol=0)

    def test_bf16_autocast_matches_within_bf16_tolerance(self):
        ref = loss_and_grads(self.model, self.x, self.y, 0, seed=5, autocast="cpu")
        for chunk in (1, 3, 7):
            self.assert_match(loss_and_grads(self.model, self.x, self.y, chunk, seed=5, autocast="cpu"), ref, 2e-2, 2e-2)

    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
    def test_bf16_on_cuda(self):
        self.model.cuda()
        x, y = self.x.cuda(), self.y.cuda()
        ref = loss_and_grads(self.model, x, y, 0, seed=5, autocast="cuda")
        for chunk in (1, 3, 7):
            self.assert_match(loss_and_grads(self.model, x, y, chunk, seed=5, autocast="cuda"), ref, 2e-2, 2e-2)


class BudgetTests(unittest.TestCase):
    """run.head_chunk: auto picks the chunk from run.head_chunk_budget_mb (TSAI's review of #891)."""

    def test_the_chunk_is_the_budget_over_the_scores_rounded_down_to_64(self):
        vocab = 131_072                                       # p1536: one fp32 position of scores is 512 KiB
        self.assertEqual(head_chunk_size({"head_chunk": "auto", "head_chunk_budget_mb": 512}, vocab), 1024)
        self.assertEqual(head_chunk_size({"head_chunk": "auto", "head_chunk_budget_mb": 100}, vocab), 192)  # 200 -> 192
        self.assertEqual(head_chunk_size({"head_chunk": 1024}, vocab), 1024)                   # by hand: as given
        self.assertEqual(head_chunk_size({}, vocab), 0)
        for size in (head_chunk_size({"head_chunk": "auto", "head_chunk_budget_mb": mb}, vocab) for mb in (33, 77, 2048)):
            self.assertEqual(size % HEAD_CHUNK_MULTIPLE, 0)

    def test_the_budget_is_divided_by_the_copies_a_chunk_holds(self):   # #2050
        vocab, budget = 131_072, {"head_chunk": "auto", "head_chunk_budget_mb": 512}
        self.assertEqual(head_chunk_size(budget, vocab, copies=8), 128)   # 512 MiB / (8 x 512 KiB)
        self.assertEqual(head_chunk_size(budget, vocab, copies=4), 256)
        self.assertEqual(head_chunk_size({"head_chunk": 1024}, vocab, copies=8), 1024)   # by hand: as given
        with self.assertRaisesRegex(ValueError, "8 copies at the peak"):
            head_chunk_size({"head_chunk": "auto", "head_chunk_budget_mb": 255}, vocab, copies=8)

    def test_the_kas_head_counts_eight_copies_and_a_dense_head_four(self):   # #2050
        import torch
        from week2.kas_v2 import KASHead
        from train_week2 import DENSE_CHUNK_COPIES, head_chunk_copies
        self.assertEqual(KASHead.CHUNK_COPIES, 8)
        self.assertEqual(head_chunk_copies(torch.nn.Linear(4, 4)), DENSE_CHUNK_COPIES)
        self.assertEqual(DENSE_CHUNK_COPIES, 4)
        kas = KASHead.__new__(KASHead)                                  # the class attribute is what the trainer reads
        self.assertEqual(head_chunk_copies(kas), 8)

    def test_a_budget_below_64_positions_is_refused(self):
        with self.assertRaisesRegex(ValueError, "fewer than 64 positions"):
            head_chunk_size({"head_chunk": "auto", "head_chunk_budget_mb": 31}, 131_072)

    def test_config(self):
        cfg, _, _ = fixture()
        cfg["run"].update(head_chunk="auto", head_chunk_budget_mb=512)
        self.assertFalse([e for e in validate(cfg) if "head_chunk" in e])
        for run in ({"head_chunk": "auto"}, {"head_chunk": "auto", "head_chunk_budget_mb": 0},
                    {"head_chunk": 1024, "head_chunk_budget_mb": 512}, {"head_chunk": "AUTO"}):
            cfg["run"].pop("head_chunk_budget_mb", None)
            cfg["run"].update(run)
            self.assertTrue([e for e in validate(cfg) if "head_chunk" in e], run)


class UnsupportedLossTests(unittest.TestCase):
    """validate refuses run.head_chunk with MTP or TST: both losses ignore the limit (#1889)."""

    ON = ({"head_chunk": 1024}, {"head_chunk": "auto", "head_chunk_budget_mb": 512})
    OFF = ({}, {"head_chunk": 0}, {"head_chunk": None})
    TST = {"tst": True, "tst_bag": 2, "tst_frac": 0.3}

    def errors(self, run, mtp=False, mtp_weight=None):
        cfg, _, _ = fixture(mtp=mtp)
        if mtp_weight is not None:
            cfg["model"]["mtp_weight"] = mtp_weight
        cfg["run"].update(run)
        return [e for e in validate(cfg) if "head_chunk" in e]

    def test_mtp_is_refused_at_any_weight(self):
        for run in self.ON:
            for weight in (1.0, 0.0):          # at weight 0 the trainer still builds both logits tensors
                errors = self.errors(run, mtp=True, mtp_weight=weight)
                self.assertEqual(len(errors), 1, (run, weight, errors))
                self.assertIn("model.mtp", errors[0])

    def test_tst_is_refused(self):
        for run in self.ON:
            errors = self.errors({**run, **self.TST})
            self.assertEqual(len(errors), 1, (run, errors))
            self.assertIn("run.tst", errors[0])

    def test_both_are_named(self):
        self.assertEqual(len(self.errors({"head_chunk": 64, **self.TST}, mtp=True)), 2)

    def test_everything_else_is_still_accepted(self):
        for run in self.OFF:                   # no chunking: MTP and TST as before
            self.assertEqual(self.errors(run, mtp=True), [])
            self.assertEqual(self.errors({**run, **self.TST}), [])
        for run in self.ON:                    # chunking without MTP or TST
            self.assertEqual(self.errors(run), [])
            self.assertEqual(self.errors({**run, "tst": False}), [])


if __name__ == "__main__":
    unittest.main()
