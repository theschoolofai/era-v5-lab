"""#1916: a held-out NLL that is not finite holds the run like a NaN (exit 78, cause `nonfinite`).

Before the fix, week2/evaluation.py raised a plain ValueError that the trainer did not catch. The process exited 1 with
no exit note, and Team 7's wrapper (queue/job_queue.py) retried it as a crash. The trainer test is adapted from Team 1's
(#1916, #1887). It runs the real trainer on the smoke fixture, with an evaluation every 2 steps, and makes the held-out
NLL non-finite in one evaluation. The real check in week2/evaluation.py raises.

  cd teams/05-architecture/tests && python -m pytest test_week2_heldout_nonfinite_hold.py -q
"""

from contextlib import nullcontext
import json
import os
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
from week2 import evaluation
from week2.data import DocumentWindows
from week2.model import LanguageModel

EVAL_EVERY = 2   # evaluations: 1 at step 0, 2 at step 2, 3 at step 4


def heldout_nonfinite_run(poisoned_eval, store=True):
    """Run the trainer with the held-out NLL made non-finite in evaluation number `poisoned_eval` (None: in none).
    Return what escaped, the evaluations started, the exit notes, the committed steps and Team 7's cause table."""
    team7 = TEAM.parent / "07-infrastructure"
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
        ]
        if store:
            args += ["--checkpoint-store", str(root / "store"), "--run-id", "heldout-nonfinite"]
        evaluations = []
        run_evaluation, nll = train_week2.evaluate, evaluation.token_nll

        def counted_evaluation(*a, **k):
            evaluations.append(1)
            return run_evaluation(*a, **k)

        def token_nll(*a, **k):
            out = nll(*a, **k)
            return out + float("inf") if len(evaluations) == poisoned_eval else out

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

            raised = None
            try:
                train_week2.main()
            except BaseException as error:  # noqa: BLE001 - the test reports what escaped
                raised = error
        notes = [json.loads(p.read_text()) for p in (root / "notes").rglob("exit-*.json")]
        committed = sorted(p.name for p in (root / "store").rglob("step*") if p.is_dir())
    return SimpleNamespace(raised=raised, evaluations=len(evaluations), notes=notes, committed=committed,
                           nonfinite=CAUSES["nonfinite"], lookup=lookup)


class HeldoutNonfiniteExitTests(unittest.TestCase):
    def assert_held(self, run, step):
        self.assertIsInstance(
            run.raised, SystemExit,
            f"{type(run.raised).__name__}({run.raised}) escaped the trainer: the process exits 1 with no exit note, "
            "and job_queue.py retries it as a crash",
        )
        self.assertEqual(run.raised.code, 78)
        self.assertEqual(len(run.notes), 1)
        note = run.notes[0]
        self.assertIs(run.lookup(note["cause"]), run.nonfinite, f"cause {note['cause']!r}")
        self.assertEqual((note["step"], note["detail"]), (step, "Nonfinite heldout NLL"))

    def test_a_nonfinite_heldout_nll_is_held_as_nan(self):
        run = heldout_nonfinite_run(poisoned_eval=2)
        self.assertEqual(run.evaluations, 2)
        self.assert_held(run, step=2)
        self.assertEqual(run.committed, [])              # the failed step is not saved

    def test_the_step_0_evaluation_is_held_too(self):
        run = heldout_nonfinite_run(poisoned_eval=1)
        self.assertEqual(run.evaluations, 1)
        self.assert_held(run, step=0)

    def test_a_finite_run_finishes_and_commits(self):
        run = heldout_nonfinite_run(poisoned_eval=None)
        self.assertIsNone(run.raised)
        self.assertEqual(run.evaluations, 3)
        self.assertNotEqual(run.committed, [])           # so the empty list above means "not saved"

    def test_without_a_checkpoint_store_the_error_still_escapes(self):
        run = heldout_nonfinite_run(poisoned_eval=2, store=False)
        self.assertIsInstance(run.raised, train_week2.NonfiniteTrainingError)
        self.assertEqual(run.notes, [])

    def test_both_batch_paths_raise_the_error(self):
        cfg, byte_rows, lengths = fixture()
        model = LanguageModel(cfg["model"], byte_rows, lengths)
        artifacts = SimpleNamespace(
            lengths=[1] * len(byte_rows), bos_id=0, pad_id=1, encode=lambda text: [2] * len(text),
        )
        with TemporaryDirectory() as temp:
            path = Path(temp) / "val.jsonl"
            path.write_text('{"text":"bbbb"}\n', encoding="utf8")
            data = DocumentWindows(path, artifacts, byte_rows.shape[1])
        nll = evaluation.token_nll
        for budget in (64, None):
            with self.subTest(max_batch_tokens=budget), patch.object(
                evaluation, "token_nll", lambda *a: nll(*a) + float("nan")
            ), self.assertRaisesRegex(evaluation.NonfiniteHeldoutError, "Nonfinite heldout NLL"):
                evaluation.evaluate(model, data, 1, torch.device("cpu"), nullcontext, max_batch_tokens=budget)


if __name__ == "__main__":
    unittest.main()
