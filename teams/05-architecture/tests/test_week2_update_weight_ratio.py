"""Team 8 dashboard (G2): the update-to-weight ratio on --expert-load-every steps.

Team 8's private panel 24 and its ema_z rule read `update_weight_ratio`; before this change the trainer never wrote it,
so the panel stayed empty on every run.
"""

import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from test_week2_model import TEAM, fixture
import train_week2
from week2.model import LanguageModel


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


class UpdateWeightRatioTests(unittest.TestCase):
    def test_ratio_is_the_global_norm_of_the_change_over_the_global_norm_of_the_weights(self):
        before = [torch.tensor([3.0, 4.0]), torch.tensor([[0.0, 12.0]], dtype=torch.bfloat16)]
        after = [torch.tensor([3.0, 7.0]), torch.tensor([[4.0, 12.0]], dtype=torch.bfloat16)]
        # ||(0, 3, 4, 0)|| / ||(3, 4, 0, 12)|| = 5 / 13
        self.assertAlmostEqual(train_week2.update_weight_ratio(before, after), 5 / 13, places=12)
        self.assertEqual(train_week2.update_weight_ratio(before, before), 0.0)

    def test_zero_or_nonfinite_weights_give_none_and_a_nonfinite_change_is_not_hidden(self):
        zeros = [torch.zeros(3)]
        self.assertIsNone(train_week2.update_weight_ratio(zeros, [torch.ones(3)]))
        self.assertIsNone(train_week2.update_weight_ratio([torch.tensor([float("inf")])], [torch.ones(1)]))
        ratio = train_week2.update_weight_ratio([torch.ones(2)], [torch.tensor([1.0, float("nan")])])
        self.assertTrue(math.isnan(ratio))

    def test_matches_an_independent_reference_on_a_real_optimizer_step(self):
        cfg, byte_rows, lengths = fixture()
        torch.manual_seed(0)
        model = LanguageModel(cfg["model"], byte_rows, lengths).train()
        params = [q for q in model.parameters() if q.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=1e-2, weight_decay=0.1)
        ids = torch.randint(0, len(byte_rows), (2, 5))
        model.hidden(ids, torch.ones_like(ids, dtype=torch.bool)).square().mean().backward()
        before = [q.detach().clone() for q in params]
        reference_before = [q.detach().double().clone() for q in params]
        optimizer.step()
        ratio = train_week2.update_weight_ratio(before, params)
        moved = math.sqrt(sum(float((q.detach().double() - b).square().sum()) for q, b in zip(params, reference_before)))
        size = math.sqrt(sum(float(b.square().sum()) for b in reference_before))
        self.assertGreater(ratio, 0.0)
        self.assertAlmostEqual(ratio, moved / size, places=6)

    def test_rows_carry_the_ratio_on_expert_load_steps_only_without_changing_training(self):
        cfg, byte_rows, _ = fixture()
        cfg["model"]["ke_max_pos"] = byte_rows.shape[1]
        cfg["run"].update(batch_size=2, micro_batch_size=1)
        artifacts = SimpleNamespace(
            bytes=byte_rows,
            lengths=np.ones(len(byte_rows), dtype=np.int16),
            pos_dim=byte_rows.shape[1],
            bos_id=0,
            pad_id=1,
            encode=lambda text: [ord(char) - ord("a") + 2 for char in text],
            identity=lambda: {},
            normalize_input=False,
        )
        logger_dir = TEAM.parent / "08-monitoring" / "metrics_logger"
        with TemporaryDirectory() as temp:
            root = Path(temp)
            train = root / "train.jsonl"
            val = root / "val.jsonl"
            train.write_text('{"text":"aaaa"}\n{"text":"aaa"}\n', encoding="utf8")
            val.write_text('{"text":"bbbb"}\n', encoding="utf8")
            common = [
                "train_week2.py", "--config", "fixture.yaml",
                "--tokenizer", "fixture.json", "--byte-table", "fixture.npz",
                "--train-data", str(train), "--heldout-data", str(val), "--eval-batch-tokens", "64",
                "--smoke", "--smoke-steps", "4", "--no-checkpoint",
                "--logger-factory", "g5_adapter:make_writer",
            ]

            def run(name, *args):
                out = root / name
                with patch.object(sys, "argv", [*common, "--out", str(out), *args]):
                    train_week2.main()
                return out

            with (
                patch.object(train_week2, "load_runtime", return_value=cfg),
                patch.object(train_week2, "Artifacts", return_value=artifacts),
                patch.object(sys, "path", [str(logger_dir), str(TEAM.parent / "07-infrastructure"), *sys.path]),
            ):
                plain = run("plain")
                sampled = run("sampled", "--expert-load-every", "2")

            plain_rows = read_rows(plain / "metrics.jsonl")
            sampled_rows = read_rows(sampled / "metrics.jsonl")
            self.assertTrue(all("update_weight_ratio" not in row for row in plain_rows))
            # Same steps as the routing and activation picks.
            self.assertEqual([row["step"] for row in sampled_rows if "update_weight_ratio" in row], [2, 4])
            self.assertEqual([row["step"] for row in sampled_rows if "expert_load" in row], [2, 4])
            for row in sampled_rows:
                if "update_weight_ratio" in row:
                    value = row["update_weight_ratio"]
                    self.assertIs(type(value), float)
                    self.assertTrue(0.0 < value < 1.0)
            # Team 8's file (what ClickHouse and panel 24 read) carries the same values at the same steps.
            g8_rows = read_rows(sampled / "g8" / "metrics.jsonl")
            g8 = {row["step"]: row["update_weight_ratio"] for row in g8_rows if row.get("update_weight_ratio") is not None}
            ours = {row["step"]: row["update_weight_ratio"] for row in sampled_rows if "update_weight_ratio" in row}
            self.assertEqual(g8, ours)
            # Measuring reads the weights only: the training itself is unchanged.
            self.assertEqual((sampled / "losses.txt").read_bytes(), (plain / "losses.txt").read_bytes())
            summaries = [json.loads((out / "summary.json").read_text(encoding="utf8")) for out in (plain, sampled)]
            self.assertEqual(summaries[0]["final_model_sha256"], summaries[1]["final_model_sha256"])


if __name__ == "__main__":
    unittest.main()
