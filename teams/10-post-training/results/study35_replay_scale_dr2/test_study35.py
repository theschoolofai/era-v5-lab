import importlib.util
import json
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "audit35", Path(__file__).with_name("verify.py")
)
v = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v)


class TestAudit(unittest.TestCase):
    def test_saved(self):
        self.assertEqual(v.audit(json.loads(v.REPORT.read_bytes())), (False, False))

    def test_hide_slice(self):
        data = json.loads(v.REPORT.read_bytes())
        data["metrics"]["mixed_4242"]["breaches"] = 0
        with self.assertRaisesRegex(ValueError, "slices"):
            v.audit(data)

    def test_reverse_decision(self):
        data = json.loads(v.REPORT.read_bytes())
        data["advance"] = True
        with self.assertRaisesRegex(ValueError, "verdict"):
            v.audit(data)

    def test_tampered_interval_cannot_pass_even_with_same_verdict(self):
        data = json.loads(v.REPORT.read_bytes())
        data["comparisons"]["mixed_4242-plain"]["ci"][1] += 0.0001
        with self.assertRaisesRegex(ValueError, "paired interval"):
            v.audit(data)

    def test_lengths_must_match_the_held_out_denominator(self):
        totals = v.documents()
        totals["bytes"][0] += 1
        with self.assertRaisesRegex(ValueError, "byte totals"):
            v.validate_documents(totals, json.loads(v.REPORT.read_bytes())["metrics"])

    def test_pairing_changes_even_when_marginal_means_do_not(self):
        totals = v.documents()
        values = totals["nats"]["mixed_4242"]
        values[0], values[1] = values[1], values[0]
        with self.assertRaisesRegex(ValueError, "paired interval"):
            v.audit(json.loads(v.REPORT.read_bytes()), totals)
