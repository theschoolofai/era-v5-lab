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


if __name__ == "__main__":
    unittest.main()
