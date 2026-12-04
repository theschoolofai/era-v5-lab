"""T3 (#892, TSAI's review): with every new switch off, the branch must train exactly as main did before #892.

main's values are made on the machine the test runs on, from REF's harness and configs, by the same script in a fresh
interpreter, so the check is bit for bit on any OS, CPU and PyTorch version. The stored entries are used only without
git history. If a later PR changes the default training path on purpose, this test fails and REF moves to the main
commit with that change.

The script is lab5/router_balance/switches_off_check.py: a few smoke steps of the small test MoE, printing the exact
losses (as float hex) and a sha256 of every final weight. It runs once on REF's harness and once on this tree's, each in
a fresh interpreter (a second in-process run would reuse the first harness, because run() imports train_week2 by name).

Without git history (a zip download, a shallow clone) or without REF, the stored entry of tests/data/switches_off_main.json
for the environment the test runs in is used; with neither, the test is skipped and says that the check did not run.
One switch turned on must change the result, so the check can see a change.
"""
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

TEAM = Path(__file__).resolve().parents[1]
REPO = TEAM.parents[1]
sys.path.insert(0, str(TEAM / "lab5" / "router_balance"))
import switches_off_check  # noqa: E402

SCRIPT = TEAM / "lab5" / "router_balance" / "switches_off_check.py"
# main after #919 (9fc2fb0d), just before #892 (0250c4f0)
REF = "6bb1e52334b96bbff54b3caf465d47d4f184fd9e"
PATHS = ("teams/05-architecture/harness", "teams/05-architecture/configs", "teams/05-architecture/experiments/plan_v1.md")
MAIN = json.loads((TEAM / "tests" / "data" / "switches_off_main.json").read_text(encoding="utf8"))


def check(team):
    """The script on team's harness and configs, in a fresh interpreter."""
    out = subprocess.run([sys.executable, "-B", str(SCRIPT), str(team / "harness"), str(team / "configs")],
                         check=True, capture_output=True, text=True).stdout
    return json.loads(out[out.rindex('{\n "environment"'):])


def ref_tree(temp):
    """REF's harness, configs and plan_v1.md under temp, or None without git or without REF."""
    try:
        tar = subprocess.run(["git", "-C", str(REPO), "archive", REF, *PATHS], check=True, capture_output=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    with tarfile.open(fileobj=io.BytesIO(tar)) as t:
        t.extractall(temp, filter="data")
    return Path(temp) / "teams" / "05-architecture"


class SwitchesOffTests(unittest.TestCase):
    def test_switches_off_match_main_bit_for_bit(self):
        got = check(TEAM)
        with tempfile.TemporaryDirectory() as temp:
            ref = ref_tree(temp)
            want = check(ref) if ref is not None else None
        if want is None:
            stored = [r for r in MAIN["references"] if r["environment"] == got["environment"]]
            if not stored:
                self.skipTest(f"no git history for {REF[:8]} and no stored entry for {got['environment']}: "
                              "the switches-off check did not run")
            want = stored[0]
        self.assertEqual(got["losses_hex"], want["losses_hex"])
        self.assertEqual(got["weights_sha256"], want["weights_sha256"])

    def test_a_switch_on_changes_the_result(self):
        off = switches_off_check.run(TEAM / "harness")
        cfg_fn = switches_off_check.fixture_cfg

        def with_window(*args):
            c = cfg_fn(*args)
            c["model"]["moe"]["route_sample_steps"] = 2
            return c

        with patch.object(switches_off_check, "fixture_cfg", with_window):
            got = switches_off_check.run(TEAM / "harness")
        # Against a switches-off run in the same environment, so this holds wherever the test runs.
        self.assertNotEqual(got["weights_sha256"], off["weights_sha256"])


if __name__ == "__main__":
    unittest.main()
