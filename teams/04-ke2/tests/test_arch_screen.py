"""Pure functions of the design task 4 arm screen (teams/04-ke2/src/arch/screen_arch.py) on fake metrics."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
from arch.screen_arch import arm_summary, exit_code, kill_decision, report_table  # noqa: E402

pytestmark = pytest.mark.no_kronecker


def write_metrics(run_dir, evals, steps=30, tps=1000.0, peak=3.5):
    run_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for step in range(1, steps + 1):
        rows.append({"step": step, "tokens_per_second": tps + step, "gpu_peak_gb": peak})
        if step in evals:
            rows.append({"step": step, "val/bpb": evals[step]})
    (run_dir / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")


class ScreenFunctionTests(unittest.TestCase):
    def test_summary_reads_bpb_points_speed_and_memory(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "base"
            write_metrics(d, {10: 1.50, 20: 1.40, 30: 1.35})
            s = arm_summary(d, steps=30)
        self.assertEqual(s["bpb"], {10: 1.50, 20: 1.40, 30: 1.35})
        # median over the rows with step > 0.1 x 30, i.e. steps 4..30 with tokens/s 1004..1030: 1017
        self.assertAlmostEqual(s["tokens_per_second"], 1000.0 + 17, places=3)
        self.assertEqual(s["peak_gb"], 3.5)
        self.assertEqual(s["last_step"], 30)
        self.assertEqual(s["steps"], 30)

    def test_summary_of_a_missing_run_is_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = arm_summary(Path(tmp) / "none", steps=30)
        self.assertEqual(s["bpb"], {})
        self.assertIsNone(s["tokens_per_second"])
        self.assertIsNone(s["peak_gb"])
        self.assertEqual(s["last_step"], 0)

    def test_kill_rule_compares_each_arm_with_base_at_the_second_point(self):
        base = {"bpb": {10: 1.50, 20: 1.40}}
        self.assertEqual(kill_decision(base, {"bpb": {10: 1.49, 20: 1.41}}, point=20, margin=0.004), "kill")
        self.assertEqual(kill_decision(base, {"bpb": {10: 1.49, 20: 1.403}}, point=20, margin=0.004), "continue")
        self.assertEqual(kill_decision(base, {"bpb": {10: 1.49}}, point=20, margin=0.004), "wait")
        self.assertEqual(kill_decision({"bpb": {10: 1.50}}, {"bpb": {10: 1.49, 20: 1.41}}, point=20, margin=0.004), "wait")

    def test_report_has_one_row_per_arm_with_ascii_only(self):
        rows = {
            "base": {"bpb": {10: 1.5, 20: 1.4, 30: 1.35}, "tokens_per_second": 2900.0, "peak_gb": 4.0,
                     "last_step": 30, "killed": False},
            "dwa": {"bpb": {10: 1.5, 20: 1.41}, "tokens_per_second": 2800.0, "peak_gb": 4.1,
                    "last_step": 20, "killed": True},
            "ngram2": {"bpb": {10: 1.5}, "tokens_per_second": 2700.0, "peak_gb": None,
                       "last_step": 12, "killed": False},
        }
        text = report_table(rows, points=(10, 20, 30), base="base")
        self.assertIn("| dwa |", text)
        self.assertIn("+0.0100", text)  # dwa minus base at 20
        self.assertIn("killed at the kill point", text)
        self.assertIn("stopped early", text)
        self.assertIn("complete", text)
        self.assertEqual(len([ln for ln in text.splitlines() if ln.startswith("| ")]), 4)  # header + 3 arms
        self.assertTrue(text.isascii(), text)

    def test_exit_code_ignores_killed_arms_and_fails_on_a_crashed_one(self):
        ok = {"base": {"killed": False, "exit_code": 0}, "dwa": {"killed": True, "exit_code": -15},
              "ngram2": {"killed": True, "exit_code": -9}, "drop0": {"killed": False, "exit_code": None}}
        self.assertEqual(exit_code(ok), 0)
        crashed = dict(ok, mtp_shared={"killed": False, "exit_code": 1})
        self.assertEqual(exit_code(crashed), 1)
        self.assertEqual(exit_code({"base": {"killed": False, "exit_code": 0}}), 0)
        self.assertEqual(exit_code({"base": {"killed": False, "exit_code": -9}}), 1)  # OOM-killed base, not by the screen


if __name__ == "__main__":
    unittest.main()
