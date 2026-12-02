#!/usr/bin/env python3
"""Unit tests of the second language-ID model in lang_id.judge (Lab 5 task 0), on made-up text with stub models. No
model file is needed. Run: python -m unittest test_lid2 (from teams/02-data-b/audit)."""
import unittest

import lang_id
from test_lang_label_check import CFG, HI, SA, stub


class SecondModelTest(unittest.TestCase):
    def test_second_vote_is_reported(self):
        r = lang_id.judge(HI, "hi", stub({}), CFG, stub({"मुझे": "mar_Deva"}))
        self.assertEqual((r["lid2_lang"], r["lid2_label"]), ("mr", "mar_Deva"))
        self.assertGreater(r["lid2_share"], 0)

    def test_second_vote_does_not_change_the_verdict(self):
        for text, lang in ((HI, "hi"), (SA, "hi")):
            one = lang_id.judge(text, lang, stub({}), CFG)
            two = lang_id.judge(text, lang, stub({}), CFG, stub({"": "san_Deva"}))
            self.assertEqual({k: v for k, v in two.items() if not k.startswith("lid2_")},
                             {k: v for k, v in one.items() if not k.startswith("lid2_")})

    def test_second_model_uses_its_own_label_map(self):
        r = lang_id.judge(HI, "hi", stub({}), CFG, stub({"": "npi_Deva"}))
        self.assertEqual(r["lid2_lang"], "ne")
        r = lang_id.judge(HI, "hi", stub({}), CFG, stub({"": "mai_Deva"}))
        self.assertEqual(r["lid2_lang"], "other:mai_Deva")  # Maithili is not folded into Hindi for GlotLID

    def test_empty_without_a_second_model(self):
        r = lang_id.judge(HI, "hi", stub({}), CFG)
        self.assertEqual((r["lid2_lang"], r["lid2_label"], r["lid2_share"]), ("", "", ""))

    def test_short_documents_are_not_sent_to_the_second_model(self):
        def boom(texts):
            raise AssertionError("called")
        self.assertEqual(lang_id.judge("राम", "hi", stub({}), CFG, boom)["verdict"], "short")


if __name__ == "__main__":
    unittest.main()
