"""Team 8 dashboard (M6): the batch wait on every row, and each block's activation peak and RMS on --expert-load-every steps."""

from contextlib import redirect_stderr
import io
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


class ActivationStatsTests(unittest.TestCase):
    def test_peak_and_rms_per_block_over_valid_positions_of_training_forwards_only(self):
        cfg, byte_rows, lengths = fixture()
        torch.manual_seed(0)
        model = LanguageModel(cfg["model"], byte_rows, lengths)
        ids = torch.randint(0, len(byte_rows), (2, 5))
        valid = torch.tensor([[True, True, True, False, False], [True, True, False, False, False]])
        # The reference: each block's own output, read by an independent hook, over the valid positions only.
        seen = [[] for _ in model.blocks]
        refs = [
            block.register_forward_hook(lambda m, i, o, k=k: seen[k].append(o.detach()[i[1]].double()))
            for k, block in enumerate(model.blocks)
        ]
        model.train()
        model.start_activation_stats()
        model.hidden(ids, valid)                       # microbatch 1
        model.hidden(ids.flip(0), valid.flip(0))       # microbatch 2: the step's stats cover both
        model.eval()
        model.hidden(ids, torch.ones_like(valid))      # evaluation forward: not counted
        model.train()
        stats = model.finish_activation_stats()
        for handle in refs:
            handle.remove()
        self.assertEqual(len(stats), cfg["model"]["n_layer"])
        for k, (peak, rms) in enumerate(stats):
            both = torch.cat([seen[k][0].flatten(), seen[k][1].flatten()])   # the two training forwards only
            self.assertAlmostEqual(peak, float(both.abs().max()), places=6)
            self.assertAlmostEqual(rms, float(both.square().mean().sqrt()), places=5)
            self.assertGreater(peak, rms)
        # Hooks are gone: nothing is left attached.
        self.assertTrue(all(len(block._forward_hooks) == 0 for block in model.blocks))
        self.assertIsNone(model._act_stats)
        # A step that stops between start and finish leaves no extra hooks behind at the next sampled step.
        model.start_activation_stats()
        model.start_activation_stats()
        self.assertTrue(all(len(block._forward_hooks) == 1 for block in model.blocks))
        model.finish_activation_stats()
        self.assertTrue(all(len(block._forward_hooks) == 0 for block in model.blocks))

    def test_padding_positions_do_not_count(self):
        cfg, byte_rows, lengths = fixture()
        torch.manual_seed(0)
        model = LanguageModel(cfg["model"], byte_rows, lengths).train()
        ids = torch.randint(0, len(byte_rows), (1, 4))
        valid = torch.tensor([[True, True, False, False]])
        model.start_activation_stats()
        model.hidden(ids, valid)
        masked = model.finish_activation_stats()
        model.start_activation_stats()
        model.hidden(ids[:, :2], valid[:, :2])
        prefix = model.finish_activation_stats()
        # Causal attention: the first two positions do not see the padding, so their outputs (and stats) match.
        for (peak_a, rms_a), (peak_b, rms_b) in zip(masked, prefix):
            self.assertAlmostEqual(peak_a, peak_b, places=5)
            self.assertAlmostEqual(rms_a, rms_b, places=5)

    def test_all_padding_reports_nothing_and_a_nan_is_not_hidden(self):
        cfg, byte_rows, lengths = fixture()
        torch.manual_seed(0)
        model = LanguageModel(cfg["model"], byte_rows, lengths).train()
        ids = torch.randint(0, len(byte_rows), (1, 4))
        model.start_activation_stats()
        model.hidden(ids, torch.zeros((1, 4), dtype=torch.bool))     # no valid position at all
        self.assertTrue(all(stat == (None, None) for stat in model.finish_activation_stats()))
        with torch.no_grad():
            next(model.blocks[0].parameters()).fill_(float("nan"))
        model.start_activation_stats()
        model.hidden(ids, torch.ones((1, 4), dtype=torch.bool))
        peak, rms = model.finish_activation_stats()[0]
        self.assertTrue(math.isnan(peak) and math.isnan(rms))

    def test_rows_carry_fetch_time_always_and_stats_on_expert_load_steps_without_changing_training(self):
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
                with patch.object(
                    LanguageModel, "start_activation_stats",
                    side_effect=AssertionError("The default must not add hooks"),
                ):
                    plain = run("plain")
                sampled = run("sampled", "--expert-load-every", "2")

            plain_rows = read_rows(plain / "metrics.jsonl")
            sampled_rows = read_rows(sampled / "metrics.jsonl")
            n_layer = cfg["model"]["n_layer"]
            keys = [f"act/{kind}_layer_{i}" for kind in ("absmax", "rms") for i in range(n_layer)]
            training = [row for row in sampled_rows if row["step"] > 0]
            for row in [r for r in plain_rows if r["step"] > 0] + training:
                self.assertIsInstance(row["perf/batch_fetch_ms"], float)
                self.assertGreaterEqual(row["perf/batch_fetch_ms"], 0.0)
            self.assertTrue(all(not any(k in row for k in keys) for row in plain_rows))
            # Same steps as the routing picks.
            self.assertEqual([row["step"] for row in sampled_rows if keys[0] in row], [2, 4])
            self.assertEqual([row["step"] for row in sampled_rows if "expert_load" in row], [2, 4])
            for row in sampled_rows:
                if keys[0] in row:
                    self.assertTrue(all(type(row[k]) is float and row[k] > 0 for k in keys))
                    for i in range(n_layer):
                        self.assertGreater(row[f"act/absmax_layer_{i}"], row[f"act/rms_layer_{i}"])
            # Sampling reads activations only: the training itself is unchanged.
            self.assertEqual((sampled / "losses.txt").read_bytes(), (plain / "losses.txt").read_bytes())
            summaries = [json.loads((out / "summary.json").read_text(encoding="utf8")) for out in (plain, sampled)]
            self.assertEqual(summaries[0]["final_model_sha256"], summaries[1]["final_model_sha256"])


if __name__ == "__main__":
    unittest.main()
