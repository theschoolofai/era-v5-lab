"""V7-PA-001: the canary runs real PyArrow fixtures through the shared read policy and keeps every row (Linux only: it samples /proc)."""
import json
import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent


@unittest.skipUnless(sys.platform.startswith("linux"), "samples /proc")
class Canary(unittest.TestCase):
    def test_all_four_fixtures_keep_their_rows_inside_a_generous_limit(self):
        out = HERE / "_canary_test_out.json"
        try:
            r = subprocess.run([sys.executable, str(HERE / "memory_canary.py"), "--limit-mb", "3000", "--scale", "0.05", "--out", str(out)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            doc = json.loads(out.read_text())
            self.assertEqual([f["fixture"] for f in doc["fixtures"]], ["size_jump", "dictionary", "nested", "oversized"])
            for f in doc["fixtures"]:
                self.assertEqual(f["rows"], f["expected_rows"])
                self.assertGreater(f["peak_tree_rss_mb"], 0)
        finally:
            out.unlink(missing_ok=True)

    def test_a_limit_below_the_measured_peak_fails_the_canary(self):
        r = subprocess.run([sys.executable, str(HERE / "memory_canary.py"), "--limit-mb", "1", "--scale", "0.05"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 1)


if __name__ == "__main__":
    unittest.main()
