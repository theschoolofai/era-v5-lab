"""A held-out NLL that is not finite stops the main trainer with a NaN hold, not a crash that Team 7's wrapper retries.

On main 0863fad3 (the line numbers here are from it), week2/evaluation.py raised a plain ValueError("Nonfinite heldout
NLL") when any held-out token's NLL was not finite (both batch paths). train_week2.py held only its checkpoint errors
(NonfiniteTrainingError and CheckpointError), so the ValueError escaped: the process exited 1 with no exit note
(train_week2.py:1652-1659). Team 7's wrapper takes any code other than 0, 75 and 78 as a crash and retries it from the
last commit, until 3 crashes in 30 minutes hold the job as crash_loop (`queue/job_queue.py`, `CRASHLOOP_N`,
`CRASHLOOP_WINDOW_S`). That hold has no NaN cause, no rollback instruction and no alert CK-07.

The trainer checks the parameters after every optimizer step (train_week2.py:1433), so here the weights are finite and
the non-finite value comes from the held-out pass itself. A retry restores the last commit and trains to the same step
on the same data, so it is likely to fail the same way.

The test runs main's trainer on Team 5's smoke fixture with an evaluation every 2 steps and makes the held-out NLL
non-finite in the evaluation at step 2 (the step 0 evaluation is left alone). The real check in week2/evaluation.py
raises. The run and its setup check (the step 2 evaluation was reached) are in setUpClass, so a broken setup is
reported as an error.

On main 0863fad3 the ValueError escaped the trainer, so the process exited 1 with no exit note (#1916), and a
NonfiniteTrainingError exit was noted as "NonfiniteTrainingError", which common/reasons.py does not list (#1864, comment
7646675041). Release's #1917 holds a non-finite held-out NLL with exit 78 and cause nonfinite, Team 5's #1931 writes the
cause as "nonfinite", and the test passes on main now.

  cd teams/05-architecture/tests && python -m pytest test_week2_heldout_nonfinite_exit.py -q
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

EVAL_EVERY, POISONED_EVAL = 2, 2   # evaluations: 1 at step 0, 2 at step 2


def heldout_nonfinite_run():
    """Run main's trainer with the held-out NLL made non-finite in the step 2 evaluation; return what escaped, the
    evaluations started, the exit notes and Team 7's cause table."""
    team7 = TEAM.parent / "07-infrastructure"
    evaluation = sys.modules[train_week2._evaluate_orig.__module__]
    with TemporaryDirectory() as temp:
        root = Path(temp)
        cfg, byte_rows, _ = fixture()
        cfg["model"]["ke_max_pos"] = byte_rows.shape[1]
        cfg["run"]["eval_every_steps"] = EVAL_EVERY
        artifacts = SimpleNamespace(
            bytes=byte_rows, lengths=np.ones(len(byte_rows), dtype=np.int16),
            pos_dim=byte_rows.shape[1], bos_id=0, pad_id=1,
            encode=lambda text: [ord(char) - ord("a") + 2 for char in text],
            identity=lambda: {}, normalize_input=False,
        )
        train, val = root / "train.jsonl", root / "val.jsonl"
        train.write_text('{"text":"aaaa"}\n{"text":"aaa"}\n', encoding="utf8")
        val.write_text('{"text":"bbbb"}\n', encoding="utf8")
        args = [
            "trainer", "--config", "fixture.yaml", "--tokenizer", "fixture.json",
            "--byte-table", "fixture.npz", "--train-data", str(train),
            "--heldout-data", str(val), "--eval-batch-tokens", "64", "--out", str(root / "out"),
            "--smoke", "--smoke-steps", "4", "--smoke-batch-size", "1",
            "--checkpoint-store", str(root / "store"), "--run-id", "heldout-nonfinite",
        ]
        evaluations = []
        run_evaluation, nll = train_week2.evaluate, evaluation.token_nll

        def counted_evaluation(*a, **k):
            evaluations.append(1)
            return run_evaluation(*a, **k)

        def token_nll(*a, **k):
            out = nll(*a, **k)
            return out + float("inf") if len(evaluations) == POISONED_EVAL else out

        with (
            patch.object(sys, "argv", args),
            patch.object(sys, "path", [str(team7), *sys.path]),
            patch.object(train_week2, "load_runtime", return_value=cfg),
            patch.object(train_week2, "Artifacts", return_value=artifacts),
            patch.object(train_week2, "evaluate", counted_evaluation),
            patch.object(evaluation, "token_nll", token_nll),
            patch.dict(os.environ, {"V5_RUNS_DIR": str(root / "notes")}),
        ):
            from common.reasons import CAUSES, lookup

            try:
                train_week2.main()
            except BaseException as error:  # noqa: BLE001 - the test reports what escaped
                raised = error
            else:
                raised = None
        notes = [json.loads(p.read_text()) for p in (root / "notes").rglob("exit-*.json")]
    return raised, len(evaluations), notes, SimpleNamespace(causes=CAUSES, lookup=lookup)


class HeldoutNonfiniteExitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raised, cls.evaluations, cls.notes, cls.team7 = heldout_nonfinite_run()
        if cls.evaluations < POISONED_EVAL:
            raise AssertionError(
                f"setup: the step {EVAL_EVERY} evaluation was not reached ({cls.evaluations} evaluations)")

    def test_a_nonfinite_heldout_nll_is_held_as_nan(self):
        raised = self.raised
        self.assertIsInstance(
            raised, SystemExit,
            f"{type(raised).__name__}({raised}) escaped the trainer: the process exits 1 with no exit note, "
            "and job_queue.py retries it as a crash",
        )
        self.assertEqual(raised.code, 78)                  # a hold: the same weights give the same NLL
        self.assertEqual(len(self.notes), 1)
        cause = self.notes[0]["cause"]
        entry = self.team7.lookup(cause)
        self.assertIs(entry, self.team7.causes["nonfinite"], f"cause {cause!r} gives {entry}")


if __name__ == "__main__":
    unittest.main()
