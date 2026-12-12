"""A non-finite step leaves a row in metrics.jsonl before the trainer exits.

Team 8's `non_finite` stop alarm (alarms.py) reads `loss_ntp` as the string "nan" or "inf" from the metrics rows.
Until now the trainer raised NonfiniteTrainingError before the step's row was written, so a NaN loss produced no row
at all: the only live signal was the 600 s `no_new_step` silence, with no cause. The row is written whether the
run exits through the Team 7 checkpointer (exit 78) or re-raises without one (--no-checkpoint).

    python -m pytest teams/05-architecture/tests/test_week2_nonfinite_row.py -q
"""
from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "harness"))
import train_week2  # noqa: E402
from test_week2_model import fixture  # noqa: E402


class NonfiniteRowTests(unittest.TestCase):
    def run_nan_gradient(self, root):
        cfg, byte_rows, _ = fixture()
        cfg["model"]["ke_max_pos"] = byte_rows.shape[1]
        artifacts = SimpleNamespace(
            bytes=byte_rows, lengths=np.ones(len(byte_rows), dtype=np.int16),
            pos_dim=byte_rows.shape[1], bos_id=0, pad_id=1, normalize_input=False,
            encode=lambda text: [ord(char) - ord("a") + 2 for char in text], identity=lambda: {},
        )
        original_build = train_week2.build_optimizer

        def build(model, settings):
            model.embedding.projection.weight.register_hook(lambda gradient: gradient * float("nan"))
            return original_build(model, settings)

        train, heldout = root / "train.jsonl", root / "heldout.jsonl"
        train.write_text('{"text":"aaaa"}\n', encoding="utf8")
        heldout.write_text('{"text":"bbbb"}\n', encoding="utf8")
        with (
            patch.object(sys, "argv", ["train_week2.py", "--config", "fixture.yaml",
                "--tokenizer", "fixture.json", "--byte-table", "fixture.npz",
                "--train-data", str(train), "--heldout-data", str(heldout), "--eval-batch-tokens", "64",
                "--smoke", "--smoke-steps", "3", "--device", "cpu", "--no-checkpoint", "--out", str(root / "out")]),
            patch.object(train_week2, "load_runtime", return_value=deepcopy(cfg)),
            patch.object(train_week2, "Artifacts", return_value=artifacts),
            patch.object(train_week2, "build_optimizer", side_effect=build),
        ):
            with self.assertRaises(train_week2.NonfiniteTrainingError) as error:
                train_week2.main()
        return str(error.exception)

    def test_nan_gradient_writes_a_nan_row_before_the_trainer_exits(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            message = self.run_nan_gradient(root)
            rows = [json.loads(line) for line in (root / "out" / "metrics.jsonl").read_text().splitlines()]
        failed = [row for row in rows if "nonfinite_cause" in row]
        self.assertEqual(len(failed), 1, f"expected one row for the failed step, rows: {rows}")
        last = failed[0]
        self.assertIs(last, rows[-1])                    # the last row of the run
        self.assertEqual(last["step"], 1)                # the first optimizer step failed (step 0 rows are evaluation)
        self.assertEqual(last["loss_ntp"], "nan")        # what alarms._to_float reads as float("nan")
        self.assertEqual(last["loss"], "nan")
        self.assertEqual(last["nonfinite_cause"], message[:400])
        self.assertTrue(all(row["step"] == 0 for row in rows[:-1]))   # no finished training step came before it


if __name__ == "__main__":
    unittest.main()
