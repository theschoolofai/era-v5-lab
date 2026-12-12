"""A loader error mid-run stops the main trainer with a hold, not a crash that Team 7's wrapper retries.

Team 6's MixtureLoader raises CapReached (a source past its pass cap) or ShareOutOfBounds (bounds.on_violation: error)
from `next()`. The same data gives the same error again, so a retry cannot help. Team 7's job wrapper reads only the
trainer's exit code and exit note: 0, 75 and 78 are taken as written; any other code is a crash, retried until 3 crashes
in 30 minutes (`queue/job_queue.py:419-425`, `CRASHLOOP_N`, `CRASHLOOP_WINDOW_S`).

The smoke harness reads batches through BatchStream; the main run reads them through mixture_source.MixtureStream, whose
`next()` calls the loader's `next()` with no handler. Both are called at the same place in the step loop, so the error
here is raised where the loader would raise it.

The run and its setup check (the step loop reached the second batch) are in setUpClass, so a broken setup is reported as
an error, not as the expected failure.

Expected to fail on main 3d7c3f8f: CapReached escapes the trainer, so the process exits 1 with no exit note (#1872).
Remove @unittest.expectedFailure with the fix; until then a pass is an unexpected success.

  cd teams/05-architecture/tests && python -m pytest test_week2_loader_error_exit.py -q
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


def loader_error_run():
    """Run main's trainer with CapReached raised at the second batch; return what escaped, the batches asked for, the
    exit notes and Team 7's cause table."""
    team6 = TEAM.parent / "06-performance"
    team7 = TEAM.parent / "07-infrastructure"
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
            "--smoke", "--smoke-steps", "4", "--smoke-batch-size", "1",
            "--checkpoint-store", str(root / "store"), "--run-id", "loader-error",
        ]
        next_batch = train_week2.BatchStream.next
        calls = []

        with (
            patch.object(sys, "argv", args),
            patch.object(sys, "path", [str(team7), str(team6), *sys.path]),
            patch.object(train_week2, "load_runtime", return_value=cfg),
            patch.object(train_week2, "Artifacts", return_value=artifacts),
            patch.dict(os.environ, {"V5_RUNS_DIR": str(root / "notes")}),
        ):
            from common.reasons import CAUSES, lookup
            from dataio.mixture.loader import CapReached

            def cap_at_step_two(stream, device):
                calls.append(1)
                if len(calls) == 2:
                    raise CapReached("source en-web: the next batch would read past its 3-pass cap")
                return next_batch(stream, device)

            with patch.object(train_week2.BatchStream, "next", cap_at_step_two):
                try:
                    train_week2.main()
                except BaseException as error:  # noqa: BLE001 - the test reports what escaped
                    raised = error
                else:
                    raised = None
        notes = [json.loads(p.read_text()) for p in (root / "notes").rglob("exit-*.json")]
    return raised, len(calls), notes, SimpleNamespace(causes=CAUSES, lookup=lookup)


class LoaderErrorExitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raised, cls.calls, cls.notes, cls.team7 = loader_error_run()
        if cls.calls < 2:
            raise AssertionError(f"setup: the step loop did not reach the second batch ({cls.calls} batches asked for)")

    @unittest.expectedFailure
    def test_a_loader_cap_error_mid_run_is_held_with_a_known_cause(self):
        raised = self.raised
        self.assertIsInstance(
            raised, SystemExit,
            f"the loader's {type(raised).__name__} escaped the trainer: the process exits 1 with no exit note, "
            "and job_queue.py retries it as a crash",
        )
        self.assertEqual(raised.code, 78)                  # a hold: the same data fails the same way
        self.assertEqual(len(self.notes), 1)
        cause = self.notes[0]["cause"]
        self.assertIn(cause, self.team7.causes, f"cause {cause!r} gives {self.team7.lookup(cause)}")
