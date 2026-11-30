"""Tests for gate_record.py, check_request.py and the gates in run_report.py (TSAI's review of #893, 30 Nov)."""

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check_gates as G  # noqa: E402
import check_request as R  # noqa: E402
import gate_record  # noqa: E402

TEAM = HERE.parents[1]
DRYRUN2 = TEAM / "results/dryrun2-1234"


def request(follows=None, override=None):
    lines = ["# Next stage", "", "```text", "Team:            05-architecture"]
    if follows:
        lines.append(f"Follows:         {follows}")
    if override:
        lines.append(f"Gate override:   {override}")
    return "\n".join(lines + ["```", ""])


class GatesRecord(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.run = self.tmp / "dryrun2-copy"
        shutil.copytree(DRYRUN2, self.run)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_record_matches_the_checker_and_binds_its_inputs(self):
        record = gate_record.write_gates(self.run)
        on_disk = json.loads((self.run / "gates.json").read_text(encoding="utf-8"))
        self.assertEqual(record, on_disk)
        expected = G.run_gates(type("A", (), dict(run=str(self.run), restart=None, eval=None, eval_model=None, fit=None,
                                                  team9=None, token_budget=None, wall_hours=None))(),
                               __import__("yaml").safe_load((HERE / "gates_v1.yaml").read_text(encoding="utf-8")))
        self.assertEqual([(g["gate"], g["status"], g["detail"]) for g in record["gates"]], expected)
        self.assertEqual(record["verdict"], "NO-GO")
        self.assertEqual(record["worst"], G.FAIL)                         # dry run 2's router collapse
        self.assertEqual(record["metrics_sha256"], R.sha256(self.run / "metrics.jsonl"))
        self.assertEqual(record["gates_sheet_sha256"], R.sha256(HERE / "gates_v1.yaml"))
        self.assertIn("Router evenness | FAIL", gate_record.render(record))

    def test_run_report_writes_the_gates_by_default(self):
        out = subprocess.run([sys.executable, str(TEAM / "harness/run_report.py"), str(self.run / "metrics.jsonl")],
                             capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr[-800:])
        self.assertIn("## Gates (gates.json): **NO-GO**", out.stdout)
        self.assertTrue((self.run / "gates.json").exists())
        (self.run / "gates.json").unlink()
        out = subprocess.run([sys.executable, str(TEAM / "harness/run_report.py"), str(self.run / "metrics.jsonl"),
                              "--no-gates"], capture_output=True, text=True)
        self.assertNotIn("## Gates", out.stdout)
        self.assertFalse((self.run / "gates.json").exists())


class Request(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.run = self.tmp / "results" / "run1"
        shutil.copytree(DRYRUN2, self.run)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def passing(self):
        """A gates.json in which every gate passes (the checker itself is tested in test_check_gates.py)."""
        record = gate_record.write_gates(self.run)
        for g in record["gates"]:
            g["status"] = G.PASS
        (self.run / "gates.json").write_text(json.dumps(record), encoding="utf-8")

    def test_no_run_named_is_not_checked(self):
        self.assertEqual(R.check(request(), self.tmp)[0], 2)

    def test_no_gates_record_is_refused(self):
        code, msg = R.check(request("results/run1"), self.tmp)
        self.assertEqual(code, 1)
        self.assertIn("no gates.json", msg)

    def test_fail_or_pending_blocks_and_all_pass_goes(self):
        gate_record.write_gates(self.run)                                 # dry run 2: one FAIL, five PENDING
        code, msg = R.check(request("results/run1"), self.tmp)
        self.assertEqual(code, 1)
        self.assertIn("Router evenness: FAIL", msg)
        self.assertIn("PENDING", msg)
        self.passing()
        self.assertEqual(R.check(request("results/run1"), self.tmp)[0], 0)

    def test_changed_metrics_make_the_record_stale(self):
        self.passing()
        with open(self.run / "metrics.jsonl", "a", encoding="utf-8") as f:
            f.write('{"step": 9999, "loss": 1.0}\n')
        code, msg = R.check(request("results/run1"), self.tmp)
        self.assertEqual(code, 1)
        self.assertIn("does not match", msg)

    def test_override_needs_both_the_lead_and_tsai(self):
        gate_record.write_gates(self.run)
        for line, code in (("lead shivman; TSAI 05 Architecture, 2 Dec", 0),
                           ("lead shivman", 1), ("TSAI 05 Architecture", 1), ("lead; TSAI", 1)):
            self.assertEqual(R.check(request("results/run1", line), self.tmp)[0], code, line)

    def test_command_line(self):
        self.passing()
        req = self.tmp / "request.md"
        req.write_text(request("results/run1"), encoding="utf-8")
        out = subprocess.run([sys.executable, str(HERE / "check_request.py"), str(req), "--root", str(self.tmp)],
                             capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn("every gate passes", out.stdout)


if __name__ == "__main__":
    unittest.main()
