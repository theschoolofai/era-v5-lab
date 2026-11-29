#!/usr/bin/env python3
"""test_cap_shards.py - tests of cap_shards.py: labels, the cap, the byte map and the segment tokens.

Standard library unittest (cap_shards.py itself needs numpy and pyarrow). Run from this folder:
    python3 test_cap_shards.py
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cap_shards  # noqa: E402

TH = {"codemix_min_share": 0.10, "codemix_min_latin_words": 5, "english_heavy_min_share": 0.5,
      "english_min_function_share": 0.05, "function_words": {"and", "of", "with", "that", "was", "from"}}
NATIVE = "यह एक छोटा वाक्य है और इसमें कुछ शब्द हैं। "  # 10 words in Devanagari


def label(text):
    return cap_shards.classify(text, TH)[0]


class Labels(unittest.TestCase):
    def test_native(self):
        self.assertEqual(label(NATIVE * 5 + "Delhi"), "native")  # 1 Latin word of 51
        self.assertEqual(label(""), "native")

    def test_code_mixed(self):
        self.assertEqual(label(NATIVE * 3 + "Indian Railways Special Train Monthly Ticket"), "code_mixed")  # 6 of 36

    def test_few_latin_words_stay_native(self):
        self.assertEqual(label(NATIVE + "Indian Railways"), "native")  # 2 of 12: share above 10%, fewer than 5 words

    def test_english_heavy(self):
        text = NATIVE + "The minister said that the meeting was useful and that talks with them go on from Monday"
        self.assertEqual(label(text), "english_heavy")  # 17 of 27 Latin, 6 function words of 17

    def test_latin_other(self):
        text = NATIVE + "lorem ipsum dolor sit amet consectetur adipiscing elit sed eiusmod tempor incididunt labore"
        self.assertEqual(label(text), "latin_other")  # 13 of 23 Latin, no English function word

    def test_romanised(self):
        self.assertEqual(label("aap kaise ho? sab theek hai. kya haal hai bhai?"), "romanised")


class Cap(unittest.TestCase):
    DOCS = [("a", "p", 10), ("b", "p", 5), ("c", "q", 5)]

    def test_under_cap_drops_nothing(self):
        self.assertEqual(cap_shards.apply_cap(self.DOCS, 3000, 0.01, 0), [])  # 20 of 3000 = 0.67%

    def test_over_cap_drops_until_at_or_below(self):
        drop = cap_shards.apply_cap(self.DOCS, 1000, 0.01, 0)  # 20 of 1000 = 2%
        r, t = 20 - sum(d[2] for d in drop), 1000 - sum(d[2] for d in drop)
        self.assertLessEqual(r, 0.01 * t)
        last = drop[-1][2]
        self.assertGreater(r + last, 0.01 * (t + last))  # one document fewer would not do
        self.assertEqual(drop, cap_shards.apply_cap(list(reversed(self.DOCS)), 1000, 0.01, 0))  # order of input


class Decoding(unittest.TestCase):
    def test_byte_map(self):
        m = cap_shards.byte_map()
        self.assertEqual(sorted(m.values()), list(range(256)))
        self.assertEqual(m["Ġ"], 32)  # the space, shown as U+0120 in byte-level vocabularies
        self.assertEqual(m["a"], 97)

    def test_segment_tokens(self):
        import numpy as np
        text = "यह वाक्य है। aap kaise ho sab theek hai"
        lens = np.array([len(c.encode("utf-8")) for c in text])  # one token per character
        self.assertEqual(cap_shards.segment_tokens(text, lens), (len("aap kaise ho sab theek hai"), 1))


if __name__ == "__main__":
    unittest.main(verbosity=2)
