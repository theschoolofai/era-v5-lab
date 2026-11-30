"""TST in the paper's form (#1089): plain bag weights and tst_bag x the rows per TST step.

The paper (Peng, Gigant, Quesnelle, arXiv 2605.06546) averages the bag's targets plainly and feeds s x the tokens per
step, so a TST step costs what a normal step costs and sees s x the text. Both settings are off by default; the
power-weight, same-batch form (TSAI's 21 Nov recipe) is unchanged (tests/test_week2_tst.py).
"""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from test_week2_model import fixture
import train_week2
from week2 import tst
from week2.config import validate
from week2.model import LanguageModel


class WeightTests(unittest.TestCase):
    def tearDown(self):
        tst.set_weights("power")

    def test_plain_is_one_over_s_and_power_is_unchanged(self):
        torch.testing.assert_close(tst.bag_weights(4, "plain"), torch.full((4,), 0.25))
        torch.testing.assert_close(tst.bag_weights(6, "power"), tst.power_weights(6))
        self.assertEqual(tst._weights, "power")                                    # the default
        with self.assertRaises(ValueError):
            tst.set_weights("uniform")

    def test_plain_loss_matches_a_slow_reference(self):
        c, rows, lengths = fixture()
        c["model"]["block_size"] = 12
        torch.manual_seed(1234)
        m = LanguageModel(c["model"], rows, lengths)
        x = torch.arange(24).reshape(2, 12) % 31
        y = torch.cat([x[:, 1:], torch.full((2, 1), -100)], 1)
        s = 4
        got = tst.tst_loss(m, x, y, s, weights="plain").detach()
        tst.set_weights("plain")                                                   # the trainer's way: the same
        self.assertEqual(float(tst.tst_loss(m, x, y, s).detach()), float(got.detach()))
        n = tst.bag_count(12, s)
        emb = m.embedding(x[:, : s * n]).float()
        h = torch.stack([emb[:, s * j : s * j + s].mean(1) for j in range(n)], 1)
        for block in m.blocks:
            h = block(h, torch.ones(2, n, dtype=torch.bool))
        logp = F.log_softmax(m.head(m.norm(h)).float(), -1)
        want = sum(-float(logp[b, j, int(y[b, s * (j + 1) + i - 1])].detach()) / s
                   for b in range(2) for j in range(n) for i in range(s) if int(y[b, s * (j + 1) + i - 1]) != -100)
        self.assertAlmostEqual(float(got), want, places=4)


class StepBatchTests(unittest.TestCase):
    class Stream:
        def __init__(self):
            self.n = 0

        def next(self, device):
            self.n += 1
            return torch.full((2, 8), self.n), torch.full((2, 8), -self.n), torch.ones(2, 8)

    def test_more_rows_joins_tst_bag_batches_in_the_tst_phase_only(self):
        run = {"tst": True, "tst_bag": 4, "tst_frac": 0.3, "tst_more_rows": True}
        s = self.Stream()
        x, y, lengths = tst.step_batch(s, "cpu", run, tst_on=True)
        self.assertEqual(tuple(x.shape), (8, 8))                                   # 4 batches of 2 rows
        self.assertEqual(x[:, 0].tolist(), [1, 1, 2, 2, 3, 3, 4, 4])               # in stream order
        self.assertEqual(y[:, 0].tolist(), [-1, -1, -2, -2, -3, -3, -4, -4])
        x, _, _ = tst.step_batch(s, "cpu", run, tst_on=False)                      # after the phase: one batch
        self.assertEqual((tuple(x.shape), int(x[0, 0])), ((2, 8), 5))
        x, _, _ = tst.step_batch(s, "cpu", {**run, "tst_more_rows": False}, tst_on=True)
        self.assertEqual(tuple(x.shape), (2, 8))


class ConfigTests(unittest.TestCase):
    def test_paper_form_settings(self):
        c, _, _ = fixture()
        c["model"]["block_size"] = 16
        c["run"].update(tst=True, tst_bag=4, tst_frac=0.3, tst_weights="plain", tst_more_rows=True)
        self.assertFalse([e for e in validate(c) if "tst" in e])
        for bad in ({"tst_weights": "uniform"}, {"tst_more_rows": "yes"}, {"tst_more_rows": 1}):
            c2, _, _ = fixture()
            c2["model"]["block_size"] = 16
            c2["run"].update(tst=True, tst_bag=4, tst_frac=0.3, **bad)
            self.assertTrue([e for e in validate(c2) if "tst_" in e], bad)
        c3, _, _ = fixture()
        c3["run"].update(tst_weights="plain")                                      # tst off: would be ignored
        self.assertTrue([e for e in validate(c3) if "tst_weights" in e])


class TrainerTests(unittest.TestCase):
    """Through the real trainer: in the TST phase a step reads tst_bag x the rows; after it, the normal batch."""

    def run_trainer(self, **tst_settings):
        cfg, byte_rows, _ = fixture()
        cfg["model"]["ke_max_pos"] = byte_rows.shape[1]
        cfg["model"]["block_size"] = 12
        cfg["run"].update(tst=True, tst_bag=3, tst_frac=0.5, **tst_settings)
        artifacts = SimpleNamespace(
            bytes=byte_rows, lengths=np.ones(len(byte_rows), dtype=np.int16), pos_dim=byte_rows.shape[1],
            bos_id=0, pad_id=1, normalize_input=False,
            encode=lambda text: [ord(char) - ord("a") + 2 for char in text], identity=lambda: {},
        )
        with TemporaryDirectory() as temp:
            root = Path(temp)
            train, val = root / "train.jsonl", root / "val.jsonl"
            train.write_text("".join('{"text":"' + ("abcdefghijklmnop"[k:] + "abcdefghijklmnop"[:k]) * 3 + '"}\n' for k in range(8)),
                             encoding="utf8")
            val.write_text('{"text":"' + "ponmlkjihgfedcba" * 2 + '"}\n', encoding="utf8")
            argv = [
                "train_week2.py", "--config", "fixture.yaml", "--tokenizer", "fixture.json", "--byte-table",
                "fixture.npz", "--train-data", str(train), "--heldout-data", str(val), "--smoke", "--smoke-steps", "4",
                "--smoke-batch-size", "1", "--smoke-seq-len", "12", "--no-checkpoint", "--out", str(root / "out"),
            ]
            with (
                patch.object(train_week2, "load_runtime", return_value=cfg),
                patch.object(train_week2, "Artifacts", return_value=artifacts),
                patch.object(sys, "argv", argv),
            ):
                train_week2.main()
            rows = [json.loads(l) for l in (root / "out" / "metrics.jsonl").read_text(encoding="utf8").splitlines()]
        tst.set_weights("power")
        return [r for r in rows if "perf/step_ms" in r]

    def test_tst_steps_read_tst_bag_times_the_rows(self):
        same = self.run_trainer()
        paper = self.run_trainer(tst_weights="plain", tst_more_rows=True)
        self.assertEqual(len(paper), 4)
        tokens = [r["train/scored_tokens"] for r in paper]
        # TST phase (steps 1-2): 3 batches each, so about 3x a normal step's real tokens; steps 3-4 are normal.
        self.assertEqual(tokens[0], 3 * tokens[2])                     # full windows: exactly 3x
        self.assertEqual(tokens[1], 3 * tokens[3])
        self.assertEqual(tokens[0], 3 * same[0]["train/scored_tokens"])
        self.assertNotEqual(paper[0]["loss_ntp"], same[0]["loss_ntp"])
        self.assertTrue(all(np.isfinite(r["loss_ntp"]) for r in paper))


if __name__ == "__main__":
    unittest.main()
