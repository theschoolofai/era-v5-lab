#!/usr/bin/env python3
"""Unit tests of bn_marker_build.py, on made-up text only (no network, no packs).
Run: python -m unittest test_bn_marker_build (from teams/02-data-b/audit)."""
import unittest
from unittest import mock

import bn_marker_build as b


class Words(unittest.TestCase):
    def test_nfc_split_and_bengali_block_only(self):
        # lang_id.WORD splits on spaces, punctuation and the danda; a token with a Latin letter is not a Bengali word
        self.assertEqual(b.words("আমি ভাত খাই। Rice খাইx, করে—থেকে"), {"আমি", "ভাত", "খাই", "করে", "থেকে"})
        # precomposed য় (U+09DF) and য + nukta are the same word after NFC
        self.assertEqual(b.words("\u09b9\u09df"), b.words("\u09b9\u09af\u09bc"))

    def test_doc_shares_count_documents_not_tokens(self):
        share, n = b.doc_shares(["করে করে করে", "করে থেকে", "থেকে", None])
        self.assertEqual(n, 4)
        self.assertEqual(share["করে"], 0.5)
        self.assertEqual(share["থেকে"], 0.5)


class Decide(unittest.TestCase):
    def test_each_rule(self):
        self.assertEqual(b.decide("থেকে", 0.71, 0.63, 0.0003), "kept")
        self.assertTrue(b.decide("থেকে", 0.18, 0.63, 0.0).startswith("dropped: bn share"))
        self.assertTrue(b.decide("এই", 0.60, 0.62, 0.74).startswith("dropped: Assamese share"))
        self.assertEqual(b.decide("যা", 0.196, 0.192, 0.0095), "kept")                 # just under MAX_AS_DF
        self.assertTrue(b.decide("জানান", 0.267, 0.199, 0.0).startswith("dropped: the two bn packs differ"))
        self.assertTrue(b.decide("ও", 0.77, 0.69, 0.0).startswith("dropped: under"))
        self.assertEqual(b.decide("বছর", 0.22, 0.21, 0.0001), "dropped: noun 'year'")


class Candidates(unittest.TestCase):
    def test_eligibility_rank_and_current_list(self):
        a = {"করে": 0.8, "থেকে": 0.7, "ধৰ্ম্ম": 0.9, "অনেকগুলোকে": 0.9, "২০২৪": 0.9, "আমরা": 0.1}
        c = {"করে": 0.7, "থেকে": 0.6, "ধৰ্ম্ম": 0.9, "অনেকগুলোকে": 0.9, "২০২৪": 0.9, "আমরা": 0.1}
        with mock.patch.object(b, "TOP_N", 2), mock.patch.object(b, "CURRENT", ["আমরা"]):
            got = b.candidates((a, c))
        # ৰ word, the long word (> MAX_CP code points) and the digits are not eligible; the current list is added
        self.assertEqual(got, ["করে", "থেকে", "আমরা"])


class MarkerVotes(unittest.TestCase):
    BN = ("আমি আজ স্কুলে যাব এবং তারপর বাড়ি ফিরব। তিনি কিন্তু সেখান থেকে আমাদের জন্য এসেছিলেন। "
          "আমরা সবাই কাল আবার দেখা করব এবং একসঙ্গে খাওয়া দাওয়া করব।")      # as in test_lang_label_check.py
    AS = ("মই আজি বিদ্যালয়লৈ যাম আৰু তাৰ পিছত ঘৰলৈ উভতি আহিম। তেওঁ আৰু তেওঁৰ বাবে কৰা কাম। "
          "আমি সকলোৱে কালি পুনৰ লগ পাম আৰু একেলগে খাম।")

    def test_votes_follow_the_check(self):
        cfg = b.lang_id.load_config()
        self.assertEqual(b.marker_votes([self.BN, self.AS, "ক", None], cfg),
                         {"as": 1, "bn": 1, "not judged": 2})

    def test_a_longer_list_turns_unknown_into_bn(self):
        text = "সে আরও কাছে গেছে। আমরা দিতে পারে।"   # one of today's 13 words (আমরা), seven of the file's
        cfgs = b.configs(["সে", "আরও", "কাছে", "গেছে", "দিতে", "পারে"])
        self.assertEqual(b.marker_votes([text], cfgs["today_13"]), {"unknown": 1})
        self.assertEqual(b.marker_votes([text], cfgs["today_13_plus_file"]), {"bn": 1})
        self.assertNotIn("তিনি", cfgs["file_only"]["markers"]["bn"]["words"])
        self.assertIn("তিনি", cfgs["today_13_plus_file"]["markers"]["bn"]["words"])


class Build(unittest.TestCase):
    def test_rows_and_decisions(self):
        bn1 = ["থেকে করে এবং"] * 9 + ["কথা"]
        bn2 = ["থেকে করে এবং"] * 8 + ["কথা", "কথা"]
        assamese = ["থেকে"] * 1 + ["আৰু এই"] * 9
        with mock.patch.object(b, "TOP_N", 5), mock.patch.object(b, "CURRENT", ["এবং"]), \
                mock.patch.object(b, "MIN_BN_DF", 0.5):
            rows, stats = b.build([bn1, bn2], assamese)
        d = {r["word"]: r["decision"] for r in rows}
        self.assertEqual(d["করে"], "kept")
        self.assertTrue(d["থেকে"].startswith("dropped: Assamese share"))          # 1 of 10 Assamese docs
        self.assertTrue(d["কথা"].startswith("dropped: bn share"))
        self.assertEqual(stats["docs"], {"ind-bn-fw2": 10, "ind-bn-sangraha-v": 10, "assamese": 10})
        self.assertEqual([r["in_current_list"] for r in rows if r["word"] == "এবং"], ["yes"])


if __name__ == "__main__":
    unittest.main()
