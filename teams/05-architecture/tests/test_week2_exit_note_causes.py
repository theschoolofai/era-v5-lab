"""The exit note of a held run names the cause that Team 7's common/reasons.py explains to the operator.

Two stops did not. A NaN that only Team 7's save finds was noted as "NonFiniteError", which the table does not list. A
resume refused because a setting changed (here --lr) was noted as DataManifestError, "the shard list differs", which
sends the operator to the data. The NaN in the loss or a gradient is in test_week2_team7_checkpoints.py.

  cd teams/05-architecture/tests && python -m pytest test_week2_exit_note_causes.py -q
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
import torch

from test_week2_model import TEAM, fixture
import train_week2
from week2.team7_checkpoints import CheckpointProgress

TEAM7 = str(TEAM.parent / "07-infrastructure")


class ExitNoteCauseTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "train.jsonl").write_text('{"text":"aaaa"}\n{"text":"aaa"}\n', encoding="utf8")
        (self.root / "val.jsonl").write_text('{"text":"bbbb"}\n', encoding="utf8")
        for patcher in (patch.object(sys, "path", [TEAM7, *sys.path]),
                        patch.dict(os.environ, {"V5_RUNS_DIR": str(self.root / "notes")})):
            patcher.start()
            self.addCleanup(patcher.stop)

    def train(self, out, *extra, build=train_week2.build_optimizer):
        """One smoke run with a checkpoint store. Returns its exit code, 0 when it finished."""
        cfg, byte_rows, _ = fixture()
        cfg["model"]["ke_max_pos"] = byte_rows.shape[1]
        artifacts = SimpleNamespace(
            bytes=byte_rows, lengths=np.ones(len(byte_rows), dtype=np.int16), pos_dim=byte_rows.shape[1], bos_id=0,
            pad_id=1, encode=lambda text: [ord(c) - ord("a") + 2 for c in text], identity=lambda: {},
            normalize_input=False)
        args = ["trainer", "--config", "fixture.yaml", "--tokenizer", "fixture.json", "--byte-table", "fixture.npz",
                "--train-data", str(self.root / "train.jsonl"), "--heldout-data", str(self.root / "val.jsonl"),
                "--eval-batch-tokens", "64", "--smoke", "--smoke-steps", "4", "--smoke-batch-size", "1",
                "--checkpoint-store", str(self.root / "store"), "--run-id", "causes", "--out", str(self.root / out), *extra]
        with (patch.object(sys, "argv", args), patch.object(train_week2, "load_runtime", return_value=cfg),
              patch.object(train_week2, "Artifacts", return_value=artifacts),
              patch.object(train_week2, "build_optimizer", build)):
            try:
                train_week2.main()
            except SystemExit as stop:
                return stop.code
        return 0

    def committed(self):
        return [json.loads(row)["step"] for p in (self.root / "store").rglob("commits.jsonl")
                for row in p.read_text().splitlines() if row.strip()]

    def assert_held_as(self, cause, detail):
        from common.reasons import CAUSES
        notes = [json.loads(p.read_text()) for p in (self.root / "notes").rglob("exit-*.json")]
        self.assertEqual([(n["code"], n["cause"]) for n in notes], [(78, cause)])
        self.assertIn(cause, CAUSES)
        self.assertIn(detail, notes[0]["detail"])

    def test_a_nan_that_only_the_save_finds(self):
        def build(model, settings):
            optimizer = train_week2_build(model, settings)
            update = optimizer.step

            def step(*args, **kwargs):
                update(*args, **kwargs)
                model.register_buffer("late", torch.tensor([float("nan")]))   # the trainer's own checks do not read buffers

            optimizer.step = step
            return optimizer

        train_week2_build = train_week2.build_optimizer
        self.assertEqual(self.train("out", "--stop-after", "1", build=build), 78)
        self.assert_held_as("nonfinite", "NaN/Inf in the state at step 1; not saved")
        self.assertEqual(self.committed(), [])

    def test_a_resume_with_another_learning_rate(self):
        self.assertEqual(self.train("first", "--stop-after", "2"), 0)
        self.assertEqual(self.committed(), [2])
        self.assertEqual(self.train("second", "--resume-committed", "--lr", "0.0123"), 78)
        self.assert_held_as("EnvMismatchError", "command line of the checkpoint")
        self.assertEqual(self.committed(), [2])
        self.assertEqual(self.train("third", "--resume-committed"), 0)   # the same settings still resume

    def test_a_resume_with_another_training_file(self):
        # BatchStream accepts any saved position, so only the file's sha256 shows that the data changed.
        self.assertEqual(self.train("first", "--stop-after", "2"), 0)
        data = self.root / "train.jsonl"
        original = data.read_text(encoding="utf8")
        data.write_text('{"text":"aaaaa"}\n{"text":"aa"}\n', encoding="utf8")
        self.assertEqual(self.train("second", "--resume-committed"), 78)
        self.assert_held_as("DataManifestError", "the --train-data file is not the checkpoint's")
        self.assertEqual(self.committed(), [2])
        data.write_text(original, encoding="utf8")
        self.assertEqual(self.train("third", "--resume-committed"), 0)   # the run's own file still resumes

    def test_a_changed_shard_list_is_still_a_data_error(self):
        from ckpt.ckpt import DataManifestError, EnvMismatchError, load_loader_state

        class Stream:
            def __init__(self, shards):
                self.shards = shards

            def state_dict(self):
                return {"manifest": self.shards}

            def load_state_dict(self, state):
                if state["manifest"] != self.shards:
                    raise ValueError(f"state manifest {state['manifest']!r} is not this loader's shard list")

        saved = CheckpointProgress(Stream("shards-1"), "identity-1", "run").state_dict()
        with self.assertRaisesRegex(DataManifestError, "not this loader's shard list"):
            load_loader_state(CheckpointProgress(Stream("shards-2"), "identity-2", "run"), saved)
        with self.assertRaises(EnvMismatchError):
            load_loader_state(CheckpointProgress(Stream("shards-1"), "identity-2", "run"), saved)
        # A checkpoint from before the file check has no train_sha256: still held, as a changed environment.
        with self.assertRaises(EnvMismatchError):
            load_loader_state(CheckpointProgress(Stream("shards-1"), "identity-2", "run", train_sha256="b" * 64), saved)
        load_loader_state(CheckpointProgress(Stream("shards-1"), "identity-1", "run"), saved)

    def test_a_position_that_does_not_fit_the_changed_stream_is_held(self):
        # BatchStream raises a KeyError on the mixture loader's position and a RuntimeError on another generator's state.
        # Team 7's restore catches only ValueError, so without the hold the run would crash and be retried.
        from ckpt.ckpt import EnvMismatchError, load_loader_state

        class Stream:
            def __init__(self, error=None):
                self.error = error

            def state_dict(self):
                return {"offset": 1}

            def load_state_dict(self, state):
                if self.error:
                    raise self.error

        saved = CheckpointProgress(Stream(), "identity-1", "run").state_dict()
        for error in (KeyError("order"), RuntimeError("RNG state is wrong size")):
            with self.subTest(error=type(error).__name__), self.assertRaises(EnvMismatchError):
                load_loader_state(CheckpointProgress(Stream(error), "identity-2", "run"), saved)


if __name__ == "__main__":
    unittest.main()
