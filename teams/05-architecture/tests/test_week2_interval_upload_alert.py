"""Interval uploads that fail: Team 7's alerts see the main trainer's steps.

The main trainer keeps training when an interval upload fails (Team 7's checkpointer reports it as an event and the
trainer only checks the newest save at the end). The run is then guarded by Team 7's live alerts (metrics/watch.py):
CK-03 counts failed saves, CK-01 and CK-02 measure the time since the last committed checkpoint from `train.step`
events. This test runs main's trainer unchanged with every upload failing and computes the alerts from the events it
leaves, the same way watch.py does.

The test checks that CK-01 can measure the time at risk (above 0), not that CK-01 reaches its alert level (1.2
intervals, metrics/catalog.yaml): the events carry wall-clock times, and this run lasts seconds. CK-01 counts from the
run's `train.started` event, or the last commit or restore (metrics/evaluate.py:127-137), so the trainer needs
`train.started` as well as `train.step`.

The run and its setup checks (exit 75, both uploads failed, CK-03 sees them) are in setUpClass, so a broken setup is
reported as an error, not as the expected failure.

Expected to fail on main 3d7c3f8f: the run leaves no train.step events, so CK-01 is 0.0 (#1871). Remove
@unittest.expectedFailure with the fix; until then a pass is an unexpected success.

  cd teams/05-architecture/tests && python -m pytest test_week2_interval_upload_alert.py -q
"""

import itertools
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

RUN_ID, INTERVAL_S = "upload-alert", 600


def failing_upload_run():
    """Run main's trainer with every upload failing; return its exit code, its events and Team 7's alert metrics."""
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
        # mainrun.sbatch pins --checkpoint-interval-s 600; the clock moves 300 s per read, so step 2 starts an
        # interval save and step 4 the final save.
        args = [
            "trainer", "--config", "fixture.yaml", "--tokenizer", "fixture.json",
            "--byte-table", "fixture.npz", "--train-data", str(train),
            "--heldout-data", str(val), "--eval-batch-tokens", "64", "--out", str(root / "out"),
            "--smoke", "--smoke-steps", "4", "--smoke-batch-size", "1",
            "--checkpoint-store", str(root / "store"), "--run-id", RUN_ID,
            "--checkpoint-interval-s", str(INTERVAL_S),
        ]
        clock = itertools.count(0, 300)
        with (
            patch.object(sys, "argv", args),
            patch.object(sys, "path", [str(team7), *sys.path]),
            patch.object(train_week2, "load_runtime", return_value=cfg),
            patch.object(train_week2, "Artifacts", return_value=artifacts),
            patch.object(train_week2, "checkpoint_clock", side_effect=lambda: next(clock)),
            patch.dict(os.environ, {
                "V5_RUNS_DIR": str(root / "notes"),
                "V5_EVENTS_DIR": str(root / "events"),
                "RUN_ID": RUN_ID,              # mainrun.sbatch exports RUN_ID; every event carries it
            }),
        ):
            from ckpt.store import LocalStore
            from common.events import read_all
            from metrics.evaluate import Run, compute
            with patch.object(LocalStore, "put_file", side_effect=OSError("upload failed")):
                try:
                    train_week2.main()
                except SystemExit as stop:
                    code = stop.code
                else:
                    code = None
        events = read_all(str(root / "events"))
    metrics, _ = compute(Run(events, RUN_ID, INTERVAL_S), nodes=1, sim=False)
    return code, events, metrics


class IntervalUploadAlertTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.code, cls.events, cls.metrics = failing_upload_run()
        failed = [e for e in cls.events if e["event"] == "checkpoint.failed"]
        problems = []
        if cls.code != 75:
            problems.append(f"the run should exit 75 (the final save did not commit), not {cls.code}")
        if len(failed) < 2:
            problems.append(f"the interval and the final upload should both fail; {len(failed)} checkpoint.failed")
        if not cls.metrics["CK-03"] >= 2:
            problems.append(f"CK-03 (consecutive failed saves) should see them; it is {cls.metrics['CK-03']}")
        if problems:
            raise AssertionError("setup: " + "; ".join(problems))

    @unittest.expectedFailure
    def test_failed_interval_uploads_leave_steps_for_the_commit_age_alert(self):
        steps = sorted({e["step"] for e in self.events if e["event"] == "train.step"})
        # Four steps ran after the run started and nothing committed. CK-01 measures that time from train.step events.
        self.assertGreater(
            self.metrics["CK-01"], 0,
            f"CK-01 (time since last commit) is {self.metrics['CK-01']}: train.step events for this run: {steps}; "
            f"event names seen: {sorted({e['event'] for e in self.events})}",
        )
