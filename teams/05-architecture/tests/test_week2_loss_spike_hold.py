"""A finite loss spike holds the main trainer before it commits the diverged model.

Team 7's loss-spike guard (ADR 0001 section 6; `support/simulation/trainer/train.py:294-303`): a loss above 1.5 x the
median of the last 100 losses, once 50 are in the window, for 3 steps in a row, stops the run with no save, exit 78 and
cause `loss_spike` (`common/reasons.py`, alert H-24). USER_GUIDE.md section 3.2 tells the main trainer to copy that
structure. Team 5's dry run 1 found that the guard caught every injected loss spike and Team 8's 7-sigma rule none.

The spike here is in the loss value only (`value + 9 * value.detach()`): the gradient, and so the update, are unchanged,
so the model cannot reach NaN and the test sees only the finite-spike path.

The run and its setup check (the run reached 3 spike steps) are in setUpClass, so a broken setup is reported as an
error, not as the expected failure.

Expected to fail on main 3d7c3f8f: the main trainer has no spike guard, so the run is not held and step 60 is committed
(#1873). Remove @unittest.expectedFailure with the fix; until then a pass is an unexpected success.

  cd teams/05-architecture/tests && python -m pytest test_week2_loss_spike_hold.py -q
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

CLEAN_STEPS, STEPS = 55, 60


def spike_run():
    """Run main's trainer with the loss value x 10 after CLEAN_STEPS training calls; return what it raised, the
    training calls, the committed steps, the logged losses, the exit notes and Team 7's cause table."""
    team7 = TEAM.parent / "07-infrastructure"
    score = train_week2.scored_ntp_loss
    calls = []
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
        train.write_text('{"text":"aaaa"}\n{"text":"aaa"}\n', encoding="utf8")
        val.write_text('{"text":"bbbb"}\n', encoding="utf8")
        args = [
            "trainer", "--config", "fixture.yaml", "--tokenizer", "fixture.json",
            "--byte-table", "fixture.npz", "--train-data", str(train),
            "--heldout-data", str(val), "--eval-batch-tokens", "64", "--out", str(root / "out"),
            "--smoke", "--smoke-steps", str(STEPS), "--smoke-batch-size", "1",
            "--checkpoint-store", str(root / "store"), "--run-id", "loss-spike",
        ]

        def spiking_score(model, *args, **kwargs):
            value = score(model, *args, **kwargs)
            if not model.training:                     # the checkpoint probe and held-out loss stay clean
                return value
            calls.append(1)
            return value + 9 * value.detach() if len(calls) > CLEAN_STEPS else value

        with (
            patch.object(sys, "argv", args),
            patch.object(sys, "path", [str(team7), *sys.path]),
            patch.object(train_week2, "load_runtime", return_value=cfg),
            patch.object(train_week2, "Artifacts", return_value=artifacts),
            patch.object(train_week2, "scored_ntp_loss", spiking_score),
            patch.dict(os.environ, {"V5_RUNS_DIR": str(root / "notes")}),
        ):
            from common.reasons import CAUSES, lookup
            try:
                train_week2.main()
            except BaseException as error:  # noqa: BLE001 - the test reports what happened
                raised = error
            else:
                raised = None
        commits = [json.loads(line)["step"] for p in (root / "store").rglob("commits.jsonl")
                   for line in p.read_text().splitlines() if line.strip()]
        losses = [json.loads(line).get("loss") for line in (root / "out" / "metrics.jsonl").read_text().splitlines()
                  if line.strip()] if (root / "out" / "metrics.jsonl").exists() else []
        notes = [json.loads(p.read_text()) for p in (root / "notes").rglob("exit-*.json")]
    return raised, len(calls), commits, losses, notes, SimpleNamespace(causes=CAUSES, lookup=lookup)


class LossSpikeHoldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raised, cls.calls, cls.commits, cls.losses, cls.notes, cls.team7 = spike_run()
        if cls.calls < CLEAN_STEPS + 3:
            raise AssertionError(f"setup: the run did not reach 3 spike steps ({cls.calls} training calls)")

    @unittest.expectedFailure
    def test_a_finite_loss_spike_holds_the_run_without_committing_it(self):
        raised, commits = self.raised, self.commits
        self.assertIsInstance(
            raised, SystemExit,
            f"{self.calls - CLEAN_STEPS} steps at 10 x the loss after {CLEAN_STEPS} clean ones; the run was not held "
            f"(raised {raised!r}); committed steps {commits}; last logged losses {self.losses[-8:]}",
        )
        self.assertEqual(raised.code, 78)
        self.assertFalse([s for s in commits if s > CLEAN_STEPS], f"a step after the spike was committed: {commits}")
        self.assertEqual(len(self.notes), 1)
        cause = self.notes[0]["cause"]
        lookup = self.team7.lookup
        self.assertIs(lookup(cause), self.team7.causes["loss_spike"], f"cause {cause!r} gives {lookup(cause)}")
