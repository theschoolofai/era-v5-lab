"""Check receipt integrity and the preregistered prefix decision."""

import shutil
import tempfile
import unittest
from pathlib import Path

from analyze import OUT, REPLAY, advance, compare, load


class TestStudy34(unittest.TestCase):
    def test_original_contrasts(self):
        results = compare(load(OUT))
        self.assertEqual(len(results), 15)
        dev, probes = results["corrected", "old"]
        bos, (low, high), lower = probes["BOS"]
        self.assertAlmostEqual(dev, -0.002686, places=6)
        self.assertAlmostEqual(bos, -0.000603, places=6)
        self.assertAlmostEqual(low, -0.005671, places=6)
        self.assertAlmostEqual(high, 0.004496, places=6)
        self.assertEqual(lower, 17)
        self.assertGreater(probes["36"][0], 0)
        self.assertLess(probes["EOS"][0], 0)
        for (arm, reference), (dev, probes) in results.items():
            bos, ci, _ = probes["BOS"]
            if arm in REPLAY and reference in REPLAY:
                self.assertFalse(advance(dev, bos, ci))
        dev, probes = results["corrected", "plain"]
        self.assertAlmostEqual(dev, -0.015662, places=6)
        self.assertAlmostEqual(probes["BOS"][0], -0.037140, places=6)
        self.assertEqual(probes["BOS"][2], 30)

    def test_switch_boundaries(self):
        self.assertTrue(advance(0.015, -0.01, (-0.02, -0.001)))
        self.assertFalse(advance(0.01501, -0.01, (-0.02, -0.001)))
        self.assertFalse(advance(0.015, -0.00999, (-0.02, -0.001)))
        self.assertFalse(advance(0.015, -0.01, (-0.02, 0)))

    def test_reject_changed_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            copied = shutil.copytree(OUT, Path(tmp) / "out")
            altered = copied / "corrected.json"
            altered.write_bytes(altered.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "corrected.json: SHA-256 mismatch"):
                load(copied)

    def test_reject_changed_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            copied = shutil.copytree(OUT, Path(tmp) / "out")
            path = copied / "SHA256SUMS"
            path.write_bytes(path.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "differs from the original"):
                load(copied)

    def test_training_listing_matches_recorded_runner(self):
        import hashlib

        folder = Path(__file__).resolve().parent
        code = (
            (folder / "historical_runner.md")
            .read_text()
            .split("```python\n")[1]
            .split("```")[0]
        )
        expected = dict(
            line.split()[::-1]
            for line in (folder / "SOURCES.sha256").read_text().splitlines()
        )
        self.assertEqual(
            hashlib.sha256(code.encode()).hexdigest(), expected["study34.py"]
        )
        compile(code, "study34.py", "exec")
