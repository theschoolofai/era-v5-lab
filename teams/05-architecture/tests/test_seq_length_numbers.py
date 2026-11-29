"""T2 (#891): every number the sequence-length note quotes comes out of the committed #825 length table."""
from pathlib import Path
import sys
import unittest

TEAM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TEAM / "lab5" / "sequence_length"))
import seq_numbers as t2_numbers  # noqa: E402


class NumbersTests(unittest.TestCase):
    def test_the_quoted_numbers(self):
        n = t2_numbers.numbers(t2_numbers.load())
        self.assertAlmostEqual(n["4,096 against 2,048, positions"], 1.81, places=2)
        self.assertAlmostEqual(n["4,096 against 2,048, dense attention pairs (positions x window)"], 3.62, places=2)
        self.assertAlmostEqual(n["fill today, 2,048 (content / padded positions)"], 0.3522, places=4)
        self.assertEqual(n["packed positions per pass (content + one EOS per document)"], 1_009_387_985)
        self.assertAlmostEqual(n["share of content tokens past the first 2,048 of their document"], 0.2840, places=4)
        self.assertAlmostEqual(n["share past 4,096"], 0.1680, places=4)
        self.assertAlmostEqual(n["science, share past 2,048"], 0.8083, places=4)
        self.assertAlmostEqual(n["science, share past 4,096"], 0.7111, places=4)


class CostTests(unittest.TestCase):
    def test_the_estimates_the_note_quotes(self):
        lo, hi = t2_numbers.slowdown(*t2_numbers.MODELS["design A1 (#906)"][:3])
        self.assertAlmostEqual(lo, 0.073, places=3)
        self.assertAlmostEqual(hi, 0.136, places=3)
        lo, hi = t2_numbers.slowdown(*t2_numbers.MODELS["dry run 2's model (176.4M)"][:3])
        self.assertAlmostEqual(lo, 0.160, places=3)
        self.assertAlmostEqual(hi, 0.275, places=3)

    def test_the_weights_cost_does_not_depend_on_the_length(self):
        self.assertEqual(t2_numbers.cost(1e9, 1, 1, 0), 6e9)


if __name__ == "__main__":
    unittest.main()
