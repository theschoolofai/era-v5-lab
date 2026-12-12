#!/usr/bin/env python3
"""Unit tests of lang_id.py and lang_label_check.py, on made-up text only. No IndicLID model is needed: a stub
labels each paragraph. Run: python -m unittest test_lang_label_check (from teams/02-data-b/audit)."""
import csv
import json
import tempfile
import unittest
import unicodedata
from pathlib import Path

import lang_id
import lang_label_check as llc

CFG = lang_id.load_config()
HI = ("मुझे आज स्कूल जाना है और फिर मैं घर आऊँगा। यह बहुत अच्छा था और वह भी साथ में गया। "
      "उसने कहा कि वह कल फिर आएगा और हम सब साथ में खाना खाएँगे।")
MR = ("मला आज शाळेत जायचे आहे आणि नंतर मी घरी येईन. हे खूप चांगले आहे आणि त्यांनी मध्ये काम केले. "
      "आम्ही सगळे उद्या पुन्हा भेटणार आहोत आणि तसेच जेवण करणार आहोत.")
SA = ("अहं विद्यालयं गच्छामि। रामः वनं गच्छति। सः अपि तत्र अस्ति इति। "
      "तस्य पुत्रः अपि तत्र एव गच्छति च। अत्र किम् अस्ति इति सः पृच्छति।")
BN = ("আমি আজ স্কুলে যাব এবং তারপর বাড়ি ফিরব। তিনি কিন্তু সেখান থেকে আমাদের জন্য এসেছিলেন। "
      "আমরা সবাই কাল আবার দেখা করব এবং একসঙ্গে খাওয়া দাওয়া করব।")
AS = ("মই আজি বিদ্যালয়লৈ যাম আৰু তাৰ পিছত ঘৰলৈ উভতি আহিম। তেওঁ আৰু তেওঁৰ বাবে কৰা কাম। "
      "আমি সকলোৱে কালি পুনৰ লগ পাম আৰু একেলগে খাম।")
SA_BENG = ("তুষ্টোঽস্মি ভক্ত্যা তে ইতি উবাচ। গতিং মে দেহি দেবেশ যত্র তে চ সন্তি। "
           "সঃ অপি তত্র এব অস্তি ইতি চ। অহম্ তু তৎ কৃত্বা ভবতি। নমঃ তে দেবেশ মম গতিং দেহি ইতি উবাচ।")


def stub(labels):
    """A predict function: the label of a paragraph is the first key of `labels` found in it, else hin_Deva."""
    def predict(texts):
        return [next((lab for key, lab in labels.items() if key in t), "hin_Deva") for t in texts]
    return predict


class MarkerTest(unittest.TestCase):
    def vote(self, text, langs):
        return lang_id.marker_vote(lang_id.markers(text, langs, CFG), CFG)

    def test_hindi_marathi_sanskrit(self):
        langs = ["hi", "mr", "sa", "ne", "kok"]
        self.assertEqual(self.vote(HI, langs), "hi")
        self.assertEqual(self.vote(MR, langs), "mr")
        self.assertEqual(self.vote(SA, langs), "sa")

    def test_bengali_assamese(self):
        self.assertEqual(self.vote(BN, ["bn", "as"]), "bn")
        self.assertEqual(self.vote(AS, ["bn", "as"]), "as")

    def test_too_few_markers_is_unknown(self):
        self.assertEqual(self.vote("राम आज घर", ["hi", "mr"]), "unknown")


class JudgeTest(unittest.TestCase):
    def test_agree(self):
        r = lang_id.judge(HI, "hi", stub({}), CFG)
        self.assertEqual((r["verdict"], r["lid_lang"]), ("agree", "hi"))

    def test_maithili_label_counts_as_hindi(self):
        self.assertEqual(lang_id.judge(HI, "hi", stub({"मुझे": "mai_Deva"}), CFG)["verdict"], "agree")

    def test_mislabelled_needs_both_signals(self):
        r = lang_id.judge(MR, "hi", stub({"मला": "mar_Deva"}), CFG)
        self.assertEqual((r["verdict"], r["lid_lang"], r["marker_lang"]), ("mislabelled", "mr", "mr"))
        # IndicLID says Marathi, the marker words say Hindi: not confirmed
        self.assertEqual(lang_id.judge(HI, "hi", stub({"मुझे": "mar_Deva"}), CFG)["verdict"], "uncertain")

    def test_split_vote_is_uncertain(self):
        text = MR + "\n" + HI  # in a Sanskrit pack: half Marathi, half Hindi, neither reaches the vote share
        r = lang_id.judge(text, "sa", stub({"मला": "mar_Deva"}), CFG)
        self.assertIn(r["lid_lang"], ("hi", "mr"))
        self.assertLess(r["vote_share"], CFG["min_vote_share"])
        self.assertEqual(r["verdict"], "uncertain")

    def test_vote_is_weighted_by_letters(self):
        text = MR + "\n" + "हे आहे."  # a long Marathi paragraph and a short one the stub calls Hindi
        r = lang_id.judge(text, "mr", stub({"मला": "mar_Deva", "हे आहे": "hin_Deva"}), CFG)
        self.assertEqual(r["lid_lang"], "mr")

    def test_unknown_label_is_never_mislabelled(self):
        r = lang_id.judge(MR, "hi", stub({"मला": "doi_Deva"}), CFG)
        self.assertEqual((r["lid_lang"], r["verdict"]), ("other:doi_Deva", "uncertain"))

    def test_short_and_other_script(self):
        self.assertEqual(lang_id.judge("आहे", "mr", stub({}), CFG)["verdict"], "short")
        # under min_letters_to_flag (100): judged, but a disagreement is too short to trust
        self.assertEqual(lang_id.judge(MR[:60], "mr", stub({}), CFG)["verdict"], "short_disagree")
        self.assertEqual(lang_id.judge(MR[:60], "mr", stub({"मला": "mar_Deva"}), CFG)["verdict"], "agree")
        english = "This page is mostly English text with a short Hindi line. " * 12 + HI
        self.assertEqual(lang_id.judge(english, "hi", stub({}), CFG)["verdict"], "other_script")

    def test_other_scripts_are_not_sent_to_the_model(self):
        seen = []

        def predict(texts):
            seen.extend(texts)
            return ["hin_Deva"] * len(texts)
        lang_id.judge(HI + " Breaking News today", "hi", predict, CFG)
        self.assertTrue(seen and not any("Breaking" in t for t in seen))

    def test_nfc_only_and_text_not_returned(self):
        nfd = unicodedata.normalize("NFD", "क़िला " + HI)
        r = lang_id.judge(nfd, "hi", stub({}), CFG)
        self.assertFalse(any(isinstance(v, str) and len(v) > 40 for v in r.values()))
        src = (Path(lang_id.__file__)).read_text(encoding="utf-8")
        self.assertNotIn('"NFKC"', src)
        self.assertNotIn('"NFKD"', src)


    def test_repeated_paragraphs_count_once(self):
        text = "\n".join([MR] + ["शैली पृष्ठभूमि सफेद रंग नौ क्रमांक एक दो तीन चार"] * 6)
        r = lang_id.judge(text, "mr", stub({"मला": "mar_Deva", "शैली": "hin_Deva"}), CFG)
        self.assertEqual(r["lid_lang"], "mr")

    def test_hindi_with_visarga_words_is_not_sanskrit(self):
        text = HI + " उपायः शुभ रंगः हरा, शुभ अंकः तीन। अतः प्रातः काल।"
        self.assertNotEqual(lang_id.marker_vote(lang_id.markers(text, ["hi", "sa"], CFG), CFG), "sa")

    def test_outside_label_with_pack_markers_agrees(self):
        r = lang_id.judge(HI, "hi", stub({"मुझे": "brx_Deva"}), CFG)
        self.assertEqual((r["lid_lang"], r["verdict"], r["found_lang"]), ("other:brx_Deva", "agree", "hi"))

    def test_sanskrit_in_bengali_script(self):
        r = lang_id.judge(SA_BENG, "bn", stub({"তুষ্টো": "asm_Beng"}), CFG)
        self.assertEqual((r["verdict"], r["found_lang"]), ("mislabelled", "sa_Beng"))
        # IndicLID says Bengali: the pack's language, so agree (both signals are needed to flag)
        self.assertEqual(lang_id.judge(SA_BENG, "bn", stub({"তুষ্টো": "ben_Beng"}), CFG)["verdict"], "agree")


    def test_marker_group_is_compared_as_one(self):
        # Sanskrit in Bengali script also hits the Assamese letter ra: the group beats Bengali, Sanskrit is named
        hits = {"bn": 2, "as": 24, "sa_Beng": 40}
        from collections import Counter
        self.assertEqual(lang_id.marker_vote(Counter(hits), CFG), "sa_Beng")
        self.assertEqual(lang_id.marker_vote(Counter({"bn": 20, "as": 24, "sa_Beng": 16}), CFG), "as")  # stronger member
        self.assertEqual(lang_id.marker_vote(Counter({"bn": 30, "as": 24, "sa_Beng": 16}), CFG), "unknown")  # 40 < 2 x 30


    def test_sign_letters_are_counted_not_judged(self):
        r = lang_id.judge(BN + " রৰৰ", "bn", stub({"আমি": "ben_Beng"}), CFG)
        self.assertIn("as(ৰ):2", r["sign_letters"])
        self.assertIn("bn(র):", r["sign_letters"])
        self.assertEqual(r["verdict"], "agree")  # the letters are evidence for readers, not a verdict
        self.assertIn("mr(ळ):2", lang_id.judge(MR, "mr", stub({"मला": "mar_Deva"}), CFG)["sign_letters"])


class FlagTest(unittest.TestCase):
    def test_threshold_is_strictly_over(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            rates = d / "rates.csv"
            with open(rates, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["pack", "filter", "docs_in", "docs_dropped", "note"])
                w.writerows([["ind-mr-fw2", "a", 100, 20, "x"], ["ind-mr-fw2", "b", 100, 21, "x"],
                             ["ind-hi-fw2", "c", 0, 0, "x"]])
            ids = d / "ids.csv"
            with open(ids, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerows([["pack", "filter", "doc_id"], ["ind-mr-fw2", "b", "x1"], ["ind-mr-fw2", "b", "x2"]])
            work = d / "work"
            work.mkdir()
            with open(work / "ind-mr-fw2_lang.csv", "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerows([["doc_id", "verdict"], ["x1", "mislabelled"]])
            out = llc.flag(CFG, d, rates, 0.20, ids, work)
            self.assertEqual([r["over_threshold"] for r in out], [0, 1, 0])
            self.assertEqual((out[1]["mislabelled"], out[1]["not_checked"]), (1, 1))

    def test_threshold_is_configurable(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            rates = d / "rates.csv"
            rates.write_text("pack,filter,docs_in,docs_dropped,note\nind-sa-fw2,a,100,15,x\n", encoding="utf-8")
            self.assertEqual(llc.flag(CFG, d, rates, 0.10)[0]["over_threshold"], 1)
            self.assertEqual(llc.flag(CFG, d, rates, 0.20)[0]["over_threshold"], 0)

    def test_reads_the_shard_audit_format(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            rates = d / "audit_v1.csv"
            rates.write_text("pack_id,lang,shards,docs_raw,docs_kept,docs_dropped,drop_rate\n"
                             "ind-hi-fw2,hi,1,100,79,21,21.00%\n"
                             "ind-hi-hplt,hi,1,100,90,10,10.00%\n"
                             "ind-ml-fw2,ml,0,50,0,50,no shard\n", encoding="utf-8")
            out = llc.flag(CFG, d, rates, 0.20)
            self.assertEqual([r["over_threshold"] for r in out], [1, 0, 0])
            self.assertEqual(out[2]["status"], "no shard (not cleaned)")
            self.assertEqual(out[0]["filter"], llc.WHOLE_PIPELINE)


class HiddenTest(unittest.TestCase):
    """#674: agree, but the marker words name another language."""
    COLS = ["pack", "doc_id", "reader", "d1", "same_script_d1", "in_gold", "lid_label", "vote_share", "marker_lang",
            "verdict", "sign_letters"]

    def row(self, pack, doc, marker, verdict="agree", d1="0", same="", gold="0", reader="r1"):
        return {"pack": pack, "doc_id": doc, "reader": reader, "d1": d1, "same_script_d1": same, "in_gold": gold,
                "lid_label": "x", "vote_share": "1.0", "marker_lang": marker, "verdict": verdict, "sign_letters": ""}

    def test_the_rule(self):
        self.assertTrue(llc.hidden_disagreement({"verdict": "agree", "marker_lang": "hi"}, "sa", CFG))
        self.assertTrue(llc.hidden_disagreement({"verdict": "agree", "marker_lang": "as"}, "bn", CFG))
        for r in ({"verdict": "agree", "marker_lang": "sa"}, {"verdict": "agree", "marker_lang": "unknown"},
                  {"verdict": "agree", "marker_lang": ""}, {"verdict": "uncertain", "marker_lang": "hi"}):
            self.assertFalse(llc.hidden_disagreement(r, "sa", CFG), r)
        # Assamese and Sanskrit in Bengali script share a marker group: no disagreement between them
        self.assertFalse(llc.hidden_disagreement({"verdict": "agree", "marker_lang": "sa_Beng"}, "as", CFG))

    def test_one_row_per_document_with_reader_counts(self):
        rows = [self.row("ind-sa-fw2", "a", "hi", d1="1", same="1"), self.row("ind-sa-fw2", "a", "hi", reader="r2"),
                self.row("ind-sa-fw2", "b", "sa"), self.row("ind-bn-sangraha-v", "c", "as", gold="1"),
                self.row("ind-hi-fw2", "d", "mr", verdict="uncertain")]
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            llc.write_csv(out / "lang_label_labelled.csv", rows, self.COLS)
            found, summary = llc.hidden(CFG, out)
            self.assertEqual(sorted((r["pack"], r["doc_id"]) for r in found),
                             [("ind-bn-sangraha-v", "c"), ("ind-sa-fw2", "a")])
            by = {s["pack"]: s for s in summary}
            sa = by["ind-sa-fw2"]
            self.assertEqual((sa["labelled_docs"], sa["labelled_hidden"], sa["labelled_hidden_d1"],
                              sa["labelled_hidden_same_script_d1"]), (2, 1, 1, 1))
            self.assertEqual(by["ind-bn-sangraha-v"]["labelled_hidden_gold"], 1)
            self.assertEqual(by["ind-hi-fw2"]["labelled_hidden"], 0)
            self.assertEqual(by["ind-hi-fw2"]["run_hidden"], "")
            ids = llc.read_csv(out / "lang_label_hidden_ids.csv")
            self.assertEqual(list(ids[0]), llc.HIDDEN_COLS)  # IDs and labels only, no text column

    def test_run_results_from_the_work_dir(self):
        with tempfile.TemporaryDirectory() as d:
            out, work = Path(d), Path(d) / "work"
            work.mkdir()
            llc.write_csv(out / "lang_label_labelled.csv", [self.row("ind-sa-fw2", "a", "sa")], self.COLS)
            llc.write_csv(work / "ind-sa-fw2_lang.csv", [{"doc_id": "x", "verdict": "agree", "marker_lang": "mr"},
                                                         {"doc_id": "y", "verdict": "agree", "marker_lang": "sa"}],
                          ["doc_id", "verdict", "marker_lang"])
            _, summary = llc.hidden(CFG, out, work)
            by = {s["pack"]: s for s in summary}
            self.assertEqual((by["ind-sa-fw2"]["labelled_hidden"], by["ind-sa-fw2"]["run_hidden"],
                              by["ind-sa-fw2"]["labelled_marker_says"], by["ind-sa-fw2"]["run_marker_says"]),
                             (0, 1, "", "mr:1"))
            self.assertEqual(by["ind-hi-fw2"]["run_hidden"], 0)

    def test_run_rows_keep_their_part_and_the_labelled_file_may_be_missing(self):
        with tempfile.TemporaryDirectory() as d:
            out, work = Path(d), Path(d) / "work"
            work.mkdir()
            llc.write_csv(work / "ind-sa-fw2_lang.csv",
                          [{"doc_id": "x", "part": "Heldout", "verdict": "agree", "marker_lang": "mr"}],
                          ["doc_id", "part", "verdict", "marker_lang"])
            found, summary = llc.hidden(CFG, out, work)
            self.assertEqual([(r["doc_id"], r["part"]) for r in found], [("x", "Heldout")])
            self.assertEqual(llc.read_csv(out / "lang_label_hidden_ids.csv")[0]["part"], "Heldout")
            self.assertEqual({s["pack"]: s["labelled_docs"] for s in summary}["ind-sa-fw2"], 0)
            with self.assertRaises(FileNotFoundError):
                llc.hidden(CFG, Path(d) / "empty")


class ConfigTest(unittest.TestCase):
    def test_every_pack_language_has_a_script_and_markers(self):
        """Markers are needed where the script is shared with another language of the check (Lab 5: gu, kn, ml, or,
        ta and te have no such neighbour yet, so no markers are required for them)."""
        for pack, lang in CFG["packs"].items():
            script = CFG["lang_script"][lang]
            self.assertIn(script, lang_id.SCRIPT_RANGES, pack)
            if sum(sc == script for sc in CFG["lang_script"].values()) > 1:
                self.assertIn(lang, CFG["markers"], pack)

    def test_mapped_labels_are_known_languages(self):
        for key in ("lid_label_to_lang", "lid2_label_to_lang"):
            for lab, lang in CFG[key].items():
                self.assertIn(lang, CFG["lang_script"], f"{key}: {lab}")


class SanskritWordsFileTest(unittest.TestCase):
    """v3 (#675): the Sanskrit markers from grammar tables, read from markers.sa.words_file."""

    def test_words_file_is_loaded_next_to_the_inline_words(self):
        raw = json.loads((Path(lang_id.HERE) / "lang_label_config.json").read_text(encoding="utf-8"))
        words = set(CFG["markers"]["sa"]["words"])
        self.assertTrue(set(raw["markers"]["sa"]["words"]) <= words)
        self.assertIn("आसीत्", words)
        self.assertGreater(len(words), 1000)

    def test_every_form_is_one_word_in_nfc(self):
        for w in CFG["markers"]["sa"]["words"]:
            self.assertEqual(lang_id.WORD.findall(w), [w], w)
            self.assertEqual(unicodedata.normalize("NFC", w), w, w)

    def test_file_matches_the_tables_and_the_filter(self):
        import sa_marker_build as smb  # noqa: PLC0415
        rows = list(csv.DictReader(open(Path(lang_id.HERE) / "sa_marker_words.csv", encoding="utf-8")))
        self.assertEqual([r["form"] for r in rows], [unicodedata.normalize("NFC", f) for f, _, _ in smb.build()])
        for r in rows:
            self.assertEqual(r["decision"], smb.decide(r["form"], int(r["docs_hi_mr"])), r["form"])
        kept = [r["form"] for r in rows if r["decision"].startswith("kept")]
        lines = (Path(lang_id.HERE) / "sa_marker_words.txt").read_text(encoding="utf-8").splitlines()
        self.assertEqual([w for w in lines if not w.startswith("#")], kept)

    def test_sandhi_variants_by_rule(self):
        import sa_paradigms  # noqa: PLC0415
        forms = {f for f, _, _ in sa_paradigms.build()}
        for pausa, sandhi in (("ततः", "ततो"), ("कः", "को"), ("तत्", "तद्"), ("आसीत्", "आसीद्"), ("सः", "स")):
            self.assertIn(pausa, forms)
            self.assertIn(sandhi, forms)
        self.assertNotIn("ताो", forms)  # -āḥ (ताः) has no -o form
        for pausa, sandhi, wrong in (("पुनः", "पुनर्", "पुनो"), ("अन्तः", "अन्तर्", "अन्तो")):  # r-stems (#855)
            self.assertIn(sandhi, forms)
            self.assertNotIn(wrong, forms)

    def test_hand_kept_forms_are_in_the_words(self):
        import sa_marker_build as smb  # noqa: PLC0415
        words = set(CFG["markers"]["sa"]["words"])
        for form in smb.KEEP:
            self.assertIn(form, words)
            self.assertTrue(smb.decide(form, 99).startswith("kept"))

    def test_grammar_words_give_verse_a_sanskrit_vote(self):
        verse = "तदा सः राजा उवाच। मया दृष्ट्वा गत्वा आसीत्।"  # prose markers: only सः
        langs = ["sa", "hi", "mr", "ne", "kok"]
        self.assertEqual(lang_id.marker_vote(lang_id.markers(verse, langs, CFG), CFG), "sa")


if __name__ == "__main__":
    unittest.main()
