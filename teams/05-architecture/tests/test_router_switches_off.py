"""T3 (#892), TSAI's review (30 Nov): with every new switch off, this branch trains exactly as main does.

tests/data/switches_off_main.json holds main's exact losses and final-weight hash for a few smoke steps of the small
test MoE (lab5/router_balance/switches_off_check.py, run on main's harness). This branch, switches at their defaults,
must reproduce them bit for bit; one switch turned on must not, so the check can see a change.
"""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

TEAM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TEAM / "lab5" / "router_balance"))
import switches_off_check  # noqa: E402

MAIN = json.loads((TEAM / "tests" / "data" / "switches_off_main.json").read_text(encoding="utf8"))


class SwitchesOffTests(unittest.TestCase):
    def test_switches_off_match_main_bit_for_bit(self):
        got = switches_off_check.run(TEAM / "harness")
        self.assertEqual(got["losses_hex"], MAIN["losses_hex"])
        self.assertEqual(got["weights_sha256"], MAIN["weights_sha256"])

    def test_a_switch_on_changes_the_result(self):
        cfg_fn = switches_off_check.fixture_cfg

        def with_window(*args):
            c = cfg_fn(*args)
            c["model"]["moe"]["route_sample_steps"] = 2
            return c

        with patch.object(switches_off_check, "fixture_cfg", with_window):
            got = switches_off_check.run(TEAM / "harness")
        self.assertNotEqual(got["weights_sha256"], MAIN["weights_sha256"])


if __name__ == "__main__":
    unittest.main()
