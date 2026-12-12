"""Team 7's loss-spike guard in the main trainer (#1873): train_week2.LossSpikeGuard.

Same rule as Team 7's simulation trainer (support/simulation/trainer/train.py): a loss above 1.5 x the median of the
last 100 normal losses, once 50 are in, for 3 steps in a row, holds the run. The end-to-end check (a finite spike holds
the run with exit 78 and no commit after it) is Team 1's test_week2_loss_spike_hold.py (#1887). SignalInASpikeTests runs
the trainer too: a stop signal in the middle of a spike commits nothing from the spike.

  cd teams/05-architecture/tests && python -m pytest test_week2_loss_spike_guard.py -q
"""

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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "harness"))
from test_week2_model import TEAM, fixture  # noqa: E402
import train_week2  # noqa: E402
from train_week2 import LossSpikeError, LossSpikeGuard  # noqa: E402


def armed(**kwargs):
    guard = LossSpikeGuard(**kwargs)
    for step in range(50):
        guard.check(step, 2.0)
    return guard


class LossSpikeGuardTests(unittest.TestCase):
    def test_three_spike_steps_in_a_row_hold_with_the_loss_spike_cause(self):
        guard = armed()
        guard.check(50, 3.5)
        guard.check(51, 3.5)
        with self.assertRaisesRegex(LossSpikeError, "for 3 steps at step 52"):
            guard.check(52, 3.5)
        self.assertEqual(LossSpikeError.cause, "loss_spike")

    def test_a_normal_step_ends_a_spike_and_spike_losses_stay_out_of_the_window(self):
        guard = armed()
        guard.check(50, 3.5)
        guard.check(51, 3.5)
        self.assertEqual((guard.run, len(guard.window)), (2, 50))
        guard.check(52, 2.0)
        self.assertEqual(guard.run, 0)
        guard.check(53, 3.5)
        guard.check(54, 3.5)  # two in a row again: no hold
        self.assertEqual(guard.run, 2)

    def test_a_loss_at_the_ratio_is_not_a_spike(self):
        guard = armed()
        for step in range(50, 60):
            guard.check(step, 3.0)  # 1.5 x the median of 2.0, not above it
        self.assertEqual(guard.run, 0)

    def test_it_is_not_armed_until_half_the_window_is_filled(self):
        guard = LossSpikeGuard()
        for step in range(49):
            guard.check(step, 2.0)
        guard.check(49, 100.0)  # the 50th loss: entered as a normal loss, the guard was not armed yet
        self.assertEqual((guard.run, len(guard.window)), (0, 50))

    def test_a_change_of_regime_empties_the_window(self):
        guard = LossSpikeGuard()
        for step in range(50):
            guard.check(step, 0.5, regime="tst")
        guard.check(50, 9.0, regime="tokens")  # the token loss after TST is on another scale: a new window
        self.assertEqual((guard.run, len(guard.window)), (0, 1))

    def test_ratio_zero_turns_it_off(self):
        guard = armed(ratio=0)
        for step in range(50, 60):
            guard.check(step, 1e6)
        self.assertEqual(guard.run, 0)


def stopped_run(spike, interval_after=None):
    """Run the trainer for 60 steps and send SIGTERM in step 57. With spike, the loss is x 10 from step 56. An interval
    save is due after step interval_after. Returns the exit code, the committed steps and the exit note."""
    score, calls = train_week2.scored_ntp_loss, []
    with TemporaryDirectory() as temp:
        root = Path(temp)
        cfg, byte_rows, _ = fixture()
        cfg["model"]["ke_max_pos"] = byte_rows.shape[1]
        artifacts = SimpleNamespace(
            bytes=byte_rows, lengths=np.ones(len(byte_rows), dtype=np.int16), pos_dim=byte_rows.shape[1], bos_id=0,
            pad_id=1, encode=lambda text: [ord(c) - ord("a") + 2 for c in text], identity=lambda: {},
            normalize_input=False)
        for name, text in (("train", '{"text":"aaaa"}\n{"text":"aaa"}\n'), ("val", '{"text":"bbbb"}\n')):
            (root / f"{name}.jsonl").write_text(text, encoding="utf8")
        args = ["trainer", "--config", "fixture.yaml", "--tokenizer", "fixture.json", "--byte-table", "fixture.npz",
                "--train-data", str(root / "train.jsonl"), "--heldout-data", str(root / "val.jsonl"),
                "--eval-batch-tokens", "64", "--out", str(root / "out"), "--smoke", "--smoke-steps", "60",
                "--smoke-batch-size", "1", "--checkpoint-store", str(root / "store"), "--run-id", "signal-in-spike"]

        def scored(model, *a, **k):
            value = score(model, *a, **k)
            if not model.training:                       # the checkpoint probe and the held-out loss stay as they are
                return value
            calls.append(1)
            if len(calls) == 57:
                signal.raise_signal(signal.SIGTERM)
            return value + 9 * value.detach() if spike and len(calls) > 55 else value

        def clock():                                     # the 600 s interval is over once step interval_after is scored
            return 1000.0 if interval_after and len(calls) == interval_after else 0.0

        with (patch.object(sys, "argv", args),
              patch.object(sys, "path", [str(TEAM.parent / "07-infrastructure"), *sys.path]),
              patch.object(train_week2, "load_runtime", return_value=cfg),
              patch.object(train_week2, "Artifacts", return_value=artifacts),
              patch.object(train_week2, "scored_ntp_loss", scored),
              patch.object(train_week2, "checkpoint_clock", clock),
              patch.dict(os.environ, {"V5_RUNS_DIR": str(root / "notes")})):
            try:
                train_week2.main()
                code = 0
            except SystemExit as stop:
                code = stop.code
        commits = [json.loads(row)["step"] for p in (root / "store").rglob("commits.jsonl")
                   for row in p.read_text().splitlines() if row.strip()]
        notes = [json.loads(p.read_text()) for p in (root / "notes").rglob("exit-*.json")]
    return code, commits, notes


class SignalInASpikeTests(unittest.TestCase):
    def test_a_stop_signal_in_a_spike_commits_nothing_from_the_spike(self):
        code, commits, notes = stopped_run(spike=True, interval_after=54)
        self.assertEqual((code, commits), (75, [54]))
        self.assertEqual(notes[0]["cause"], "saved_and_stopped")
        self.assertIn("not saved; last committed step: 54", json.dumps(notes[0]))

    def test_without_a_spike_a_stop_signal_still_saves(self):
        code, commits, notes = stopped_run(spike=False)
        self.assertEqual((code, commits), (75, [57]))
        self.assertNotIn("not saved", json.dumps(notes[0]))


if __name__ == "__main__":
    unittest.main()
