"""Team 7's loss-spike guard in the main trainer (#1873): train_week2.LossSpikeGuard.

Same rule as Team 7's simulation trainer (support/simulation/trainer/train.py): a loss above 1.5 x the median of the
last 100 normal losses, once 50 are in, for 3 steps in a row, holds the run. The end-to-end check (a finite spike holds
the run with exit 78 and no commit after it) is Team 1's test_week2_loss_spike_hold.py (#1887).

  cd teams/05-architecture/tests && python -m pytest test_week2_loss_spike_guard.py -q
"""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "harness"))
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


if __name__ == "__main__":
    unittest.main()
