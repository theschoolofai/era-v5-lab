"""A NaN exit of train_week2 leaves an exit note whose cause Team 7's job queue knows.

train_week2.py exits 78 on a NonfiniteTrainingError and writes an exit note (common/reasons.py write_exit_note). Team 7's
job queue (queue/job_queue.py explain) looks the note's cause up in common/reasons.py. The "nonfinite" entry gives the
hold its title ("NaN: held"), severity high, the rollback command and alert CK-07. A cause the table does not list gets
a medium "unlisted cause" entry with none of them. Team 7's simulation trainer writes "nonfinite" for the same fault
(support/simulation/trainer/train.py).

Expected to fail on main 3d7c3f8f: the note's cause is "NonfiniteTrainingError", which common/reasons.py does not list
(#1864, comment 7646675041). Remove @unittest.expectedFailure with the fix; until then a pass is an unexpected success.

  cd teams/05-architecture/tests && python -m pytest test_week2_exit_cause.py -q
"""

import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from test_week2_model import TEAM, fixture
import train_week2


class NanExitCauseTests(unittest.TestCase):
    @unittest.expectedFailure
    def test_a_nan_exit_names_the_cause_the_job_queue_knows(self):
        team7 = TEAM.parent / "07-infrastructure"
        score = train_week2.scored_ntp_loss
        with TemporaryDirectory() as temp:
            root = Path(temp)
            cfg, byte_rows, _ = fixture()
            cfg["model"]["ke_max_pos"] = byte_rows.shape[1]
            artifacts = SimpleNamespace(
                bytes=byte_rows, lengths=np.ones(len(byte_rows), dtype=np.int16),
                pos_dim=byte_rows.shape[1], bos_id=0, pad_id=1,
                encode=lambda text: [ord(char) - ord("a") + 2 for char in text],
                identity=lambda: {}, normalize_input=False,
            )
            train, val = root / "train.jsonl", root / "val.jsonl"
            train.write_text('{"text":"aaaa"}\n', encoding="utf8")
            val.write_text('{"text":"bbbb"}\n', encoding="utf8")
            args = [
                "trainer", "--config", "fixture.yaml", "--tokenizer", "fixture.json",
                "--byte-table", "fixture.npz", "--train-data", str(train),
                "--heldout-data", str(val), "--eval-batch-tokens", "64", "--out", str(root / "out"),
                "--smoke", "--smoke-steps", "1", "--smoke-batch-size", "1",
                "--checkpoint-store", str(root / "store"), "--run-id", "nan-cause",
            ]

            def nan_score(model, *args, **kwargs):
                value = score(model, *args, **kwargs)
                return value * float("nan") if model.training else value

            with (
                patch.object(sys, "argv", args),
                patch.object(sys, "path", [str(team7), *sys.path]),
                patch.object(train_week2, "load_runtime", return_value=cfg),
                patch.object(train_week2, "Artifacts", return_value=artifacts),
                patch.object(train_week2, "scored_ntp_loss", nan_score),
                patch.dict(os.environ, {"V5_RUNS_DIR": str(root / "notes")}),
            ):
                from common.reasons import CAUSES, lookup
                with self.assertRaises(SystemExit) as failure:
                    train_week2.main()
            self.assertEqual(failure.exception.code, 78)
            notes = list((root / "notes").rglob("exit-*.json"))
            self.assertEqual(len(notes), 1)
            cause = json.loads(notes[0].read_text())["cause"]
            entry = lookup(cause)
            self.assertEqual(entry.get("alert"), "CK-07", f"cause {cause!r} gives {entry}")
            self.assertIs(entry, CAUSES["nonfinite"])


if __name__ == "__main__":
    unittest.main()
