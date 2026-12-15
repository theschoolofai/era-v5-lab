"""The main trainer sends train.started, train.step and train.nonfinite (#1871), so Team 7's alerts can see it.

train.step goes out on the first step of every start and then at most once per STEP_EVENT_S (60 s), so slow steps
still reach the alarms and fast steps do not flood them. The companion test_week2_interval_upload_alert.py checks CK-01
when every upload fails.

    python -m pytest teams/05-architecture/tests/test_week2_train_events.py -q
"""
import contextlib
from copy import deepcopy
import io
import itertools
import json
import os
from pathlib import Path
import signal
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from test_week2_model import TEAM, fixture
import train_week2

TEAM7 = TEAM.parent / "07-infrastructure"
RUN_ID = "train-events"


class TrainEventTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def run_trainer(self, name, *extra, steps=5, events=True, team7=True, nan_at=None, stop_at=None, step_time=30, after_step=None):
        """One smoke run in this process. Returns (exit code or None, its stderr, its metrics rows).

        step_time: how far the event clock moves per step. nan_at: the step whose gradient is NaN. stop_at: (step, signal).
        after_step: called with (step, model, optimizer) after each weight update."""
        root = self.root
        cfg, byte_rows, _ = fixture()
        cfg = deepcopy(cfg)
        cfg["model"]["ke_max_pos"] = byte_rows.shape[1]
        artifacts = SimpleNamespace(
            bytes=byte_rows, lengths=np.ones(len(byte_rows), dtype=np.int16),
            pos_dim=byte_rows.shape[1], bos_id=0, pad_id=1, normalize_input=False,
            encode=lambda text: [ord(char) - ord("a") + 2 for char in text], identity=lambda: {},
        )
        train, val = root / "train.jsonl", root / "val.jsonl"
        train.write_text('{"text":"aaaa"}\n{"text":"aaa"}\n', encoding="utf8")
        val.write_text('{"text":"bbbb"}\n', encoding="utf8")
        args = [
            "train_week2.py", "--config", "fixture.yaml", "--tokenizer", "fixture.json",
            "--byte-table", "fixture.npz", "--train-data", str(train), "--heldout-data", str(val),
            "--eval-batch-tokens", "64", "--out", str(root / name), "--smoke", "--smoke-steps", str(steps),
            "--smoke-batch-size", "1", *(extra or ("--no-checkpoint",)),
        ]
        env = {"V5_RUNS_DIR": str(root / "notes"), "RUN_ID": RUN_ID}
        if events:
            env["V5_EVENTS_DIR"] = str(root / "events")
        build = train_week2.build_optimizer
        calls = 0

        def build_with_nan(model, settings):
            def hook(gradient):
                nonlocal calls
                calls += 1
                if stop_at is not None and calls == stop_at[0]:
                    signal.raise_signal(stop_at[1])
                return gradient * float("nan") if calls == nan_at else gradient

            if nan_at is not None or stop_at is not None:
                model.embedding.projection.weight.register_hook(hook)
            optimizer = build(model, settings)
            if after_step is not None:
                update, count = optimizer.step, itertools.count(1)

                def step_then_change(*args, **kwargs):
                    update(*args, **kwargs)
                    after_step(next(count), model, optimizer)

                optimizer.step = step_then_change
            return optimizer

        path = [p for p in sys.path if Path(p or ".").resolve() != TEAM7.resolve()]
        code, err = None, io.StringIO()
        with (
            patch.object(sys, "argv", args),
            patch.object(sys, "path", [str(TEAM7), *path] if team7 else path),
            patch.object(train_week2, "load_runtime", return_value=cfg),
            patch.object(train_week2, "Artifacts", return_value=artifacts),
            patch.object(train_week2, "build_optimizer", side_effect=build_with_nan),
            patch.object(train_week2, "event_clock", side_effect=itertools.count(1000, step_time).__next__),
            patch.dict(os.environ, env),
            contextlib.redirect_stderr(err),
        ):
            for key in ("V5_HEARTBEAT_FILE", "WATCHDOG_S", *(() if events else ("V5_EVENTS_DIR",))):
                os.environ.pop(key, None)
            try:
                train_week2.main()
            except SystemExit as stopped:
                code = stopped.code
        rows = [json.loads(line) for line in (root / name / "metrics.jsonl").read_text(encoding="utf8").splitlines()]
        return code, err.getvalue(), rows

    def events(self, *names):
        with patch.object(sys, "path", [str(TEAM7), *sys.path]):
            from common.events import read_all
        return [e for e in read_all(str(self.root / "events")) if e["event"] in names]

    def compute(self):
        with patch.object(sys, "path", [str(TEAM7), *sys.path]):
            from common.events import read_all
            from metrics.evaluate import Run, compute
        return compute(Run(read_all(str(self.root / "events")), RUN_ID, 600), nodes=1, sim=False)[0]

    def store(self):
        return ("--checkpoint-store", str(self.root / "store"), "--run-id", RUN_ID, "--checkpoint-interval-s", "600")

    def test_started_then_the_first_step_and_one_step_per_minute(self):
        code, _, rows = self.run_trainer("out")           # 30 s steps
        self.assertIsNone(code)
        found = self.events("train.started", "train.step", "train.nonfinite")
        self.assertEqual([(e["event"], e["step"]) for e in found],
                         [("train.started", 0), ("train.step", 1), ("train.step", 3), ("train.step", 5)])
        steps = found[1:]
        self.assertEqual([e["first_after_start"] for e in steps], [True, False, False])
        self.assertEqual({e["run_id"] for e in found}, {RUN_ID})
        by_step = {row["step"]: row for row in rows}
        for e in steps:                                   # the same numbers as the step's row in metrics.jsonl
            self.assertEqual(e["loss"], by_step[e["step"]]["loss"])
            self.assertAlmostEqual(e["step_s"], by_step[e["step"]]["perf/step_ms"] / 1000, places=9)

    def test_steps_slower_than_a_minute_are_all_sent(self):
        # A large model can need minutes per step. With one event per 10 steps of 120 s, CK-01 would see a step only
        # every 20 minutes, and an upload that never returns would raise no alert.
        self.run_trainer("out", step_time=120)
        self.assertEqual([e["step"] for e in self.events("train.step")], [1, 2, 3, 4, 5])

    def test_fast_steps_do_not_flood_the_watcher(self):
        self.run_trainer("out", steps=40, step_time=2)    # 40 steps of 2 s: the first, and the one a minute later
        self.assertEqual([e["step"] for e in self.events("train.step")], [1, 31])

    def test_a_resumed_run_marks_its_own_first_step(self):
        self.assertIsNone(self.run_trainer("first", *self.store(), "--stop-after", "2")[0])
        before = len(self.events("train.started", "train.step"))
        self.assertIsNone(self.run_trainer("second", *self.store(), "--resume-committed")[0])
        found = self.events("train.started", "train.step")[before:]
        self.assertEqual([(e["event"], e["step"], e.get("first_after_start")) for e in found],
                         [("train.started", 2, None), ("train.step", 3, True), ("train.step", 5, False)])

    def test_a_stop_signal_saves_and_leaves_whole_event_lines(self):
        # Slurm sends SIGTERM (cancel) or SIGUSR1 (before the time cap); the upload thread writes to the same file.
        for name in ("SIGTERM", "SIGUSR1"):
            if not hasattr(signal, name):                 # Windows has no SIGUSR1
                continue
            with self.subTest(signal=name):
                (self.root / name).mkdir()
                whole, self.root = self.root, self.root / name
                try:
                    code, _, rows = self.run_trainer("out", *self.store(), stop_at=(2, getattr(signal, name)))
                    self.assertEqual(code, 75)
                    self.assertEqual(rows[-1]["step"], 2)
                    lines = [line for path in (self.root / "events").iterdir()
                             for line in path.read_text(encoding="utf8").splitlines()]
                    found = [json.loads(line) for line in lines]           # a broken line raises here
                    self.assertEqual([e["step"] for e in found if e["event"] == "train.step"], [1])
                    self.assertEqual([e["step"] for e in found if e["event"] == "checkpoint.committed"], [2])
                finally:
                    self.root = whole

    def test_a_nan_sends_one_nonfinite_event_and_ck07_counts_it(self):
        code, _, _ = self.run_trainer("out", *self.store(), nan_at=2)
        self.assertEqual(code, 78)
        self.assertEqual([e["step"] for e in self.events("train.nonfinite")], [2])
        self.assertEqual([e["step"] for e in self.events("train.step")], [1])
        self.assertEqual(self.compute()["CK-07"], 1)

    def test_a_nan_that_only_the_save_finds_counts_too(self):
        # The trainer checks the loss, the gradients and the weights. A NaN in the optimizer state or in a model buffer
        # shows first in Team 7's save, which checks all it writes and refuses it. Step 2 itself completed.
        def in_the_optimizer(step, model, optimizer):
            if step == 2:
                state = next(value for value in optimizer.state.values() if "exp_avg" in value)
                state["exp_avg"].view(-1)[0] = float("nan")

        def in_a_buffer(step, model, optimizer):
            if step == 2:
                model.register_buffer("test_bias", torch.tensor([float("nan")]))

        for name, fault in (("optimizer", in_the_optimizer), ("buffer", in_a_buffer)):
            with self.subTest(fault=name):
                (self.root / name).mkdir()
                whole, self.root = self.root, self.root / name
                try:
                    code, err, rows = self.run_trainer("out", *self.store(), "--stop-after", "2", after_step=fault)
                    self.assertEqual(code, 78)
                    self.assertIn("NaN/Inf in the state at step 2; not saved", err)
                    self.assertEqual(rows[-1]["step"], 2)
                    self.assertEqual([e["cause"] for e in self.events("checkpoint.failed")], ["nonfinite"])
                    self.assertEqual([e["step"] for e in self.events("train.nonfinite")], [2])
                    self.assertEqual(self.compute()["CK-07"], 1)
                finally:
                    self.root = whole

    def test_a_save_that_fails_for_another_reason_is_not_a_nan(self):
        with patch.object(sys, "path", [str(TEAM7), *sys.path]):
            from ckpt.ckpt import Checkpointer, FrozenChangedError
        with patch.object(Checkpointer, "save", side_effect=FrozenChangedError("frozen tensors changed")):
            code, _, _ = self.run_trainer("out", *self.store(), "--stop-after", "2")
        self.assertEqual(code, 78)
        self.assertEqual(self.events("train.nonfinite"), [])
        self.assertEqual(self.compute()["CK-07"], 0)

    def test_without_the_variable_nothing_is_written_and_the_losses_are_the_same(self):
        with_events = self.run_trainer("on")[2]
        for path in (self.root / "events").iterdir():
            path.unlink()
        _, err, without = self.run_trainer("off", events=False)
        self.assertEqual(list((self.root / "events").iterdir()), [])
        self.assertNotIn("V5_EVENTS_DIR", err)
        self.assertEqual([row.get("loss_total") for row in without], [row.get("loss_total") for row in with_events])

    def test_a_failed_write_warns_once_and_training_goes_on(self):
        with patch.object(sys, "path", [str(TEAM7), *sys.path]):
            import common.events
        with patch.object(common.events, "emit", side_effect=OSError(28, "No space left on device")) as emit:
            code, err, rows = self.run_trainer("out")
        self.assertIsNone(code)
        self.assertEqual(rows[-1]["step"], 5)
        self.assertEqual(emit.call_count, 5)              # it tries again every time, so events return with the disk
        self.assertEqual(err.count("Team 7 event not written"), 1)

    def test_an_events_folder_that_cannot_be_written_does_not_stop_training(self):
        (self.root / "events").write_text("")             # the path is a file
        code, err, rows = self.run_trainer("out")
        self.assertIsNone(code)
        self.assertEqual(rows[-1]["step"], 5)
        self.assertEqual(err.count("Team 7 event not written"), 1)

    @unittest.skipUnless(hasattr(os, "geteuid") and os.geteuid() != 0, "needs POSIX permissions and a user that is not root")
    def test_a_read_only_events_folder_does_not_stop_training(self):
        (self.root / "events").mkdir(mode=0o555)
        self.addCleanup((self.root / "events").chmod, 0o755)
        code, err, rows = self.run_trainer("out")
        self.assertIsNone(code)
        self.assertEqual(rows[-1]["step"], 5)
        self.assertEqual(err.count("Team 7 event not written"), 1)

    def test_variable_set_without_team7_warns_and_trains(self):
        hidden = {k: v for k, v in sys.modules.items() if k == "common" or k.startswith("common.")}
        for key in hidden:
            del sys.modules[key]
        self.addCleanup(sys.modules.update, hidden)
        code, err, rows = self.run_trainer("out", team7=False)
        self.assertIsNone(code)
        self.assertEqual(rows[-1]["step"], 5)
        self.assertIn("V5_EVENTS_DIR is set, but teams/07-infrastructure is not on PYTHONPATH", err)

    # train.exit (#1873, #1871): Team 7's H-24 counts the ones with cause loss_spike, and the goodput metrics need the
    # last one. Team 7's own trainer sends the same fields (support/simulation/trainer/train.py).
    def test_a_finished_run_ends_with_one_exit_event(self):
        code, _, _ = self.run_trainer("out")
        self.assertIsNone(code)
        exits = self.events("train.exit")
        self.assertEqual([(e["step"], e["code"]) for e in exits], [(5, 0)])
        self.assertNotIn("cause", exits[0])

    def test_a_loss_spike_hold_sends_its_cause_and_h24_counts_it(self):
        check = train_week2.LossSpikeGuard.check

        def spike_at_step_3(guard, step, loss, regime=None):
            if step == 3:
                raise train_week2.LossSpikeError(f"test spike at step {step}")
            return check(guard, step, loss, regime=regime)

        with patch.object(train_week2.LossSpikeGuard, "check", spike_at_step_3):
            code, _, _ = self.run_trainer("out", *self.store())
        self.assertEqual(code, 78)
        self.assertEqual([(e["step"], e["code"], e["cause"]) for e in self.events("train.exit")],
                         [(2, 78, "loss_spike")])
        self.assertEqual(self.compute()["H-24"], 1)

    def test_a_nan_hold_ends_with_the_nonfinite_cause_and_no_h24(self):
        code, _, _ = self.run_trainer("out", *self.store(), nan_at=2)
        self.assertEqual(code, 78)
        self.assertEqual([(e["code"], e["cause"]) for e in self.events("train.exit")], [(78, "nonfinite")])
        self.assertEqual(self.compute()["H-24"], 0)


if __name__ == "__main__":
    unittest.main()
