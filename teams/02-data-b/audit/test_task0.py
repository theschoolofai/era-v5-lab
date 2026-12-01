#!/usr/bin/env python3
"""Unit tests of the Lab 5 task 0 additions to lang_id.py and lang_label_check.py: every Indic script, the Latin share,
the part of each document and the reading sheets. Made-up text and stub models only.
Run: python -m unittest test_task0 (from teams/02-data-b/audit)."""
import csv
import tempfile
from collections import Counter
import unittest
from pathlib import Path

import lang_id
import lang_label_check as llc
import marker_candidates as mc
import reading_sheets as rs
from test_lang_label_check import CFG, HI, stub

TA = ("நான் இன்று பள்ளிக்குச் செல்கிறேன், பிறகு வீட்டுக்கு வருவேன். அவர் நேற்று இங்கே வந்தார் என்று சொன்னார். "
      "நாங்கள் அனைவரும் நாளை மீண்டும் சந்தித்து ஒன்றாகச் சாப்பிடுவோம்.")
KN = ("ನಾನು ಇಂದು ಶಾಲೆಗೆ ಹೋಗುತ್ತೇನೆ ಮತ್ತು ನಂತರ ಮನೆಗೆ ಬರುತ್ತೇನೆ. ಅವರು ನಿನ್ನೆ ಇಲ್ಲಿಗೆ ಬಂದಿದ್ದರು ಎಂದು ಹೇಳಿದರು. "
      "ನಾವೆಲ್ಲರೂ ನಾಳೆ ಮತ್ತೆ ಭೇಟಿಯಾಗಿ ಒಟ್ಟಿಗೆ ಊಟ ಮಾಡುತ್ತೇವೆ.")


class ScriptsTest(unittest.TestCase):
    def test_every_indic_pack_is_in_the_check(self):
        for lang in ("hi", "mr", "sa", "bn", "gu", "kn", "ml", "or", "ta", "te"):
            self.assertIn(lang, CFG["packs"].values(), lang)

    def test_tamil_and_kannada_are_judged_in_their_own_script(self):
        r = lang_id.judge(TA, "ta", stub({"": "tam_Tamil"}), CFG, stub({"": "tam_Taml"}))
        self.assertEqual((r["verdict"], r["lid_lang"], r["lid2_lang"]), ("agree", "ta", "ta"))
        self.assertEqual(r["script_share"], 1.0)
        r = lang_id.judge(KN, "kn", stub({"": "kan_Knda"}), CFG, stub({"": "tcy_Knda"}))
        self.assertEqual((r["verdict"], r["lid2_lang"]), ("agree", "other:tcy_Knda"))  # Tulu is its own row

    def test_a_hindi_page_in_a_tamil_pack_is_other_script(self):
        r = lang_id.judge(HI + " " + TA[:60], "ta", stub({}), CFG)  # enough Tamil letters to judge, mostly Hindi
        self.assertEqual(r["verdict"], "other_script")

    def test_indic_digits_are_not_words(self):
        self.assertEqual(lang_id.WORD.findall("௧௨௩ ೧೨ ൧൨ ౧౨ ૧૨ ୧୨ ੧੨"), [])


class LatinShareTest(unittest.TestCase):
    def test_latin_share(self):
        self.assertEqual(lang_id.latin_share("abcd ಕನ್ನಡ"), round(4 / 9, 4))  # ಕ ನ ್ ನ ಡ: letters and signs, as D1
        self.assertEqual(lang_id.latin_share("ṛṣṭi"), 1.0)  # IAST letters are Latin
        for text in (KN, "Kannada ಕನ್ನಡ ಭಾಷೆ", "mixed हिन्दी text"):
            script = "Kannada" if "ಕ" in text else "Devanagari"
            own, total = lang_id.letter_counts(text, script)
            self.assertLessEqual(own / total + lang_id.latin_share(text), 1.0)
        self.assertEqual(lang_id.latin_share(KN), 0.0)
        self.assertEqual(lang_id.latin_share("only English here"), 1.0)
        self.assertEqual(lang_id.latin_share(""), 0.0)

    def test_latin_share_is_in_the_result_even_when_short(self):
        r = lang_id.judge("Hello world, this is English with ನ", "kn", stub({}), CFG)
        self.assertEqual(r["verdict"], "short")
        self.assertGreater(r["latin_share"], 0.9)


class RunPartTest(unittest.TestCase):
    def test_part_is_written_per_document(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            for part, ids in (("Part_1", ["a", "b"]), ("Heldout", ["c"])):
                (d / "cap1" / "ind-kn-fw2" / part).mkdir(parents=True)
                pq.write_table(pa.table({"doc_id": ids, "text": [KN] * len(ids)}),
                               d / "cap1" / "ind-kn-fw2" / part / "part-00000.parquet")
            llc.run(CFG, stub({"": "kan_Knda"}), d, d / "cap1", d / "work", only_packs=["ind-kn-fw2"])
            with open(d / "work" / "ind-kn-fw2_lang.csv", encoding="utf-8") as f:
                rows = {r["doc_id"]: r for r in csv.DictReader(f)}
            self.assertEqual({k: r["part"] for k, r in rows.items()}, {"a": "Part_1", "b": "Part_1", "c": "Heldout"})
            self.assertEqual({r["verdict"] for r in rows.values()}, {"agree"})


def row(doc, pack="ind-hi-fw2", **kw):
    base = {"doc_id": doc, "part": "Part_1", "pack": pack, "pack_lang": "hi", "verdict": "agree", "lid_lang": "hi",
            "lid2_lang": "hi", "marker_lang": "hi", "vote_share": "1.0", "lid2_share": "1.0", "script_share": "1.0",
            "latin_share": "0.0", "letters": "500"}
    return dict(base, **kw)


class SheetTest(unittest.TestCase):
    def test_reasons_follow_the_rules(self):
        self.assertEqual(rs.reasons(row("a"), CFG), [])
        self.assertEqual(rs.reasons(row("a", lid2_lang="other:mai_Deva"), CFG), ["glotlid_other"])
        self.assertEqual(rs.reasons(row("a", lid_lang="sa", marker_lang="sa"), CFG), ["indiclid_other", "markers_other"])
        self.assertEqual(rs.reasons(row("a", lid2_share="0.5"), CFG), ["split_vote"])
        self.assertEqual(rs.reasons(row("a", latin_share="0.5"), CFG), ["latin_heavy"])
        self.assertEqual(rs.reasons(row("a", verdict="other_script", lid_lang="", lid2_lang="", marker_lang="",
                                        script_share="0.3"), CFG), ["other_script"])
        self.assertEqual(rs.reasons(row("a", marker_lang="unknown"), CFG), [])

    def test_pick_is_fixed_random_then_flagged_without_repeats(self):
        rows = [row(f"r{i}") for i in range(300)] + [row(f"f{i}", lid2_lang="sa") for i in range(40)] + \
               [row(f"s{i}", verdict="short") for i in range(50)]
        a = rs.pick(rows, CFG, n_random=50, n_flagged=50, seed=7)
        b = rs.pick(rows, CFG, n_random=50, n_flagged=50, seed=7)
        self.assertEqual([r["doc_id"] for r in a], [r["doc_id"] for r in b])
        ids = [r["doc_id"] for r in a]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertFalse(any(i.startswith("s") for i in ids))  # short documents are never read
        flagged = [r for r in a if r["sample"] == "flagged"]
        self.assertTrue(all(r["reasons"] for r in flagged))
        self.assertEqual(len([r for r in a if r["sample"] == "random"]), 50)
        self.assertGreaterEqual(len(flagged), 40 - sum(r["doc_id"].startswith("f") for r in a if r["sample"] == "random"))

    def test_flagged_must_still_be_flagged_on_the_excerpt(self):
        rows = [row(f"r{i}") for i in range(100)] + [row(f"f{i}", lid2_lang="sa") for i in range(20)]
        out = rs.pick(rows, CFG, n_random=0, n_flagged=10, seed=1, still_flagged=lambda r: r["doc_id"] in ("f3", "f7"))
        self.assertEqual(sorted(r["doc_id"] for r in out), ["f3", "f7"])

    def test_round_robin_over_reasons_and_packs(self):
        rows = ([row(f"a{i}", pack="ind-hi-fw2", lid2_lang="sa") for i in range(30)]
                + [row(f"b{i}", pack="ind-hi-hplt", lid2_lang="sa") for i in range(30)]
                + [row(f"c{i}", pack="ind-hi-fw2", latin_share="0.9") for i in range(30)])
        out = rs.pick(rows, CFG, n_random=0, n_flagged=8, seed=3)
        first = Counter(r["reasons"].split(";")[0] for r in out)
        self.assertEqual(first, Counter({"glotlid_other": 4, "latin_heavy": 4}))
        packs = Counter(r["pack"] for r in out if r["reasons"].startswith("glotlid"))
        self.assertEqual(packs, Counter({"ind-hi-fw2": 2, "ind-hi-hplt": 2}))

    def test_cells_are_never_formulas(self):
        self.assertEqual(rs.as_text("- item"), " - item")
        self.assertEqual(rs.as_text("=SUM(A1)"), " =SUM(A1)")
        self.assertEqual(rs.as_text("plain"), "plain")
        self.assertEqual(rs.as_text(5), 5)
        self.assertEqual(rs.as_text(""), "")  # empty label cells stay empty

    def test_excerpt_cuts_on_a_line_and_adds_nothing(self):
        text = "\n".join(["line " + str(i) * 50 for i in range(100)])
        out = rs.excerpt(text, 300)
        self.assertLessEqual(len(out), 300)
        self.assertTrue(text.startswith(out))  # a prefix of the document, nothing added
        self.assertTrue(text[len(out)] == "\n")  # cut at a line end
        self.assertEqual(rs.excerpt("short text", 300), "short text")

    def test_key_records_what_the_reader_saw(self):
        self.assertIn("shown_sha256", rs.KEY_COLS)
        self.assertIn("cut", rs.KEY_COLS)

    def test_reader_sheet_has_no_model_columns(self):
        for col in rs.READER_COLS:
            self.assertNotIn("lid", col)
            self.assertNotIn("reason", col)
            self.assertNotIn("pack", col)


class MarkerCandidatesTest(unittest.TestCase):
    def test_words_are_whole_script_words_in_nfc(self):
        self.assertEqual(mc.doc_words("இந்த ஒரு test ௧௨ இந்த-ஒரு", "Tamil"), {"இந்த", "ஒரு"})

    def test_rules(self):
        self.assertEqual(mc.rule("இந்த", [0.6, 0.5, 0.5]), "rule_ok")
        self.assertTrue(mc.rule("ஒரு", [0.5, 0.84, 0.45]) == "rule_ok")  # no pack-ratio rule
        self.assertTrue(mc.rule("பி", [0.5, 0.5, 0.5]) == "rule_ok")  # 2 code points: allowed
        self.assertTrue(mc.rule("ஓ", [0.5, 0.5, 0.5]).startswith("1"))
        self.assertTrue(mc.rule("இந்த", [0.5, 0.05, 0.5]).startswith("2"))

    def test_words_keeps_only_reader_yes_on_rule_ok(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            rows = [{"word": "இந்த", "rule": "rule_ok", "keep": "Yes"}, {"word": "ஒரு", "rule": "rule_ok", "keep": "no"},
                    {"word": "டி", "rule": "2: share under 0.1 in a pack", "keep": "yes"}]
            llc.write_csv(d / "r.csv", rows, ["word", "rule", "keep"])
            self.assertEqual(mc.words("ta", d / "r.csv", d), ["இந்த"])
            lines = (d / "ta_marker_words.txt").read_text(encoding="utf-8").splitlines()
            self.assertEqual([x for x in lines if not x.startswith("#")], ["இந்த"])


class PurityTest(unittest.TestCase):
    @staticmethod
    def doc(i, part, verdict, lid, lid2, latin="0.0", found=""):
        return {"doc_id": f"d{i}", "part": part, "verdict": verdict, "lid_lang": lid, "lid2_lang": lid2,
                "latin_share": latin, "found_lang": found}

    def test_classes_add_up_and_clean_drops_latin_heavy(self):
        rows = [self.doc(1, "Part_1", "short", "", ""), self.doc(2, "Part_1", "other_script", "", ""),
                self.doc(3, "Part_1", "agree", "ta", "ta"), self.doc(4, "Part_1", "agree", "ta", "ta", "0.25"),
                self.doc(5, "Heldout", "mislabelled", "sa", "sa", found="sa"),
                self.doc(6, "Heldout", "uncertain", "ta", "other:tcy_Knda"),
                self.doc(7, "Heldout", "uncertain", "other:mai", "other:mai")]
        r = llc.purity_row(rows, "ta", 0.25)
        self.assertEqual(sum(r[k] for k in llc.PURITY_CLASSES), r["docs"])
        self.assertEqual((r["short"], r["other_script"], r["both_say_pack"], r["both_say_other"], r["models_split"]),
                         (1, 1, 2, 2, 1))
        self.assertEqual((r["judged"], r["latin_heavy"], r["clean"], r["mislabelled_full_rule"]), (5, 1, 1, 1))
        self.assertEqual(r["clean_pct"], "14.29")

    def test_needs_the_second_model(self):
        with self.assertRaises(ValueError):
            llc.purity_class(self.doc(1, "Part_1", "agree", "ta", ""), "ta")

    def test_rows_per_part_pack_and_language(self):
        cfg = {"packs": {"ind-ta-a": "ta", "ind-ta-b": "ta"}, "sheets": {"latin_heavy_share": 0.25}}
        cols = ["doc_id", "part"] + llc.RESULT_COLS
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            llc.write_csv(d / "ind-ta-a_lang.csv", [self.doc(1, "Part_1", "agree", "ta", "ta"),
                                                     self.doc(2, "Heldout", "agree", "ta", "ta")], cols)
            llc.write_csv(d / "ind-ta-b_lang.csv", [self.doc(3, "Part_1", "short", "", "")], cols)
            out = llc.purity(cfg, d, d)
            keys = [(r["level"], r["pack"], r["part"], r["docs"]) for r in out]
            self.assertEqual(keys, [("pack", "ind-ta-a", "Heldout", 1), ("pack", "ind-ta-a", "Part_1", 1),
                                    ("pack", "ind-ta-a", "all", 2), ("pack", "ind-ta-b", "Part_1", 1),
                                    ("pack", "ind-ta-b", "all", 1), ("lang", "", "Heldout", 1),
                                    ("lang", "", "Part_1", 2), ("lang", "", "all", 3)])
            self.assertTrue((d / "lang_label_purity.csv").exists())
            self.assertEqual(llc.read_csv(d / "lang_label_both_say_other_ids.csv"), [])

    def test_both_say_other_ids(self):
        cfg = {"packs": {"ind-hi-a": "hi"}, "sheets": {"latin_heavy_share": 0.25}}
        rows = [dict(self.doc(1, "Part_1", "mislabelled", "sa", "sa", found="sa"), lid_label="san_Deva",
                     lid2_label="san_Deva", vote_share="0.9", lid2_share="0.8", marker_lang="sa"),
                self.doc(2, "Heldout", "agree", "hi", "hi")]
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            llc.write_csv(d / "ind-hi-a_lang.csv", rows, ["doc_id", "part"] + llc.RESULT_COLS)
            llc.purity(cfg, d, d)
            out = llc.read_csv(d / "lang_label_both_say_other_ids.csv")
            self.assertEqual(list(out[0]), llc.OTHER_COLS)
            self.assertEqual([(r["pack"], r["doc_id"], r["lid2_label"], r["marker_lang"]) for r in out],
                             [("ind-hi-a", "d1", "san_Deva", "sa")])


class HeldoutTest(unittest.TestCase):
    def test_only_indic_fw2_slices_are_checked(self):
        import heldout_check as hc
        docs = [("fw2-ta-test-000001", TA), ("fw2-kn-test-000002", KN), ("c4-val-000003", "English text"),
                ("vault-py-test-000004", "def f(): pass"), ("fw2-xx-test-000005", TA)]
        rows, skipped = hc.check(CFG, docs, stub({"": "tam_Tamil"}), stub({"": "tam_Taml"}))
        self.assertEqual([(r["doc_id"], r["slice_lang"]) for r in rows],
                         [("fw2-ta-test-000001", "ta"), ("fw2-kn-test-000002", "kn")])
        self.assertEqual(skipped, {"c4-val": 1, "vault-py-test": 1, "fw2-xx-test": 1})
        self.assertEqual(rows[0]["purity_class"], "both_say_pack")
        self.assertEqual(rows[1]["purity_class"], "both_say_other")  # both stubs say Tamil on a Kannada page
        s = hc.summary(CFG, rows)
        self.assertEqual([r["slice_lang"] for r in s], ["kn", "ta", "all"])
        self.assertEqual((s[-1]["docs"], s[-1]["both_say_pack"], s[-1]["clean_pct"]), (2, 1, "50.00"))


class RuleTest(unittest.TestCase):
    CFG = {"rule": {"latin_heavy_share": 0.5}}

    def act(self, **kw):
        r = {"verdict": "agree", "lid_lang": "hi", "lid2_lang": "hi", "latin_share": "0.1"}
        r.update(kw)
        return llc.rule_action(r, "hi", self.CFG)

    def test_actions(self):
        self.assertEqual(self.act(), ("keep", "hi"))
        self.assertEqual(self.act(lid_lang="sa", lid2_lang="sa", verdict="uncertain"), ("relabel", "sa"))
        self.assertEqual(self.act(lid_lang="sa", lid2_lang="hi"), ("keep", "hi"))  # the models split
        self.assertEqual(self.act(lid_lang="other:doi_Deva", lid2_lang="other:doi_Deva"), ("keep", "hi"))
        self.assertEqual(self.act(verdict="short", lid_lang="", lid2_lang=""), ("keep", "hi"))
        self.assertEqual(self.act(latin_share="0.5"), ("keep_latin_heavy", "hi"))
        self.assertEqual(self.act(verdict="other_script", lid_lang="", lid2_lang="", latin_share="0.2"),
                         ("keep", "hi"))  # never dropped on language alone


class ReaderTablesTest(unittest.TestCase):
    def setUp(self):
        import reader_tables as rt
        self.rt = rt
        self.key = {"1": {"doc_id": "a1"}, "2": {"doc_id": "b2"}}

    def test_clean_rows(self):
        c = lambda r: self.rt.clean(r, self.key, {"hi", "sa", "en", "other", "cant_tell"})  # noqa: E731
        row, why = c({"row": "1.0", "doc_id": "a1", "language": "HI", "mixed_with": "no, en ,hi",
                      "mostly_english": "No", "romanised": "-"})
        self.assertIsNone(why)
        self.assertEqual((row["row"], row["language"], row["mixed_with"], row["mostly_english"], row["romanised"]),
                         (1, "hi", "en", "no", ""))
        self.assertEqual(c({"row": "1", "doc_id": "b2", "language": "hi"})[1], "row and doc_id do not match the key")
        self.assertEqual(c({"row": "2", "doc_id": "b2", "language": "both"})[1], "language not one code")
        self.assertEqual(c({"row": "2", "doc_id": "b2", "language": ""})[1], "language empty")

    def test_wilson(self):
        lo, hi = self.rt.wilson(50, 50)
        self.assertEqual(hi, "100.0")
        self.assertTrue(90 < float(lo) < 95)
        self.assertEqual(self.rt.wilson(0, 0), ("", ""))

    def test_agreement_and_english_line(self):
        base = {"lang": "hi", "method": "human", "sample": "random", "mixed_with": "", "romanised": "no"}
        labels = [dict(base, reader="a", row=1, language="hi", mostly_english="no", ex_latin_share="0.1"),
                  dict(base, reader="a", row=2, language="en", mostly_english="yes", ex_latin_share="0.7"),
                  dict(base, reader="b", row=1, language="hi", mostly_english="no", ex_latin_share="0.1"),
                  dict(base, reader="b", row=2, language="hi", mostly_english="no", ex_latin_share="0.7")]
        agr = self.rt.agreement(labels)
        self.assertEqual((agr[0]["rows_in_common"], agr[0]["language_agree"]), (2, 1))
        rows, best = self.rt.english_line(labels, lines=(0.5,))
        self.assertEqual((rows[0]["true_pos"], rows[0]["false_pos"], rows[0]["false_neg"]), (1, 1, 0))


class Task0ReportTest(unittest.TestCase):
    CFG = {"rule": {"latin_heavy_share": 0.5, "mixed_latin_share": 0.02, "train_validation_p": 0.01},
           "packs": {"ind-hi-a": "hi"}}

    def cls(self, **kw):
        r = {"verdict": "agree", "lid_lang": "hi", "lid2_lang": "hi", "latin_share": "0.0"}
        r.update(kw)
        return llc.report_class(r, "hi", self.CFG)

    def test_classes_follow_the_rule(self):
        self.assertEqual(self.cls(), "claimed")
        self.assertEqual(self.cls(latin_share="0.02"), "mixed_en")
        self.assertEqual(self.cls(latin_share="0.6"), "english_heavy")
        self.assertEqual(self.cls(lid_lang="sa", lid2_lang="sa"), "another_language")
        self.assertEqual(self.cls(lid2_lang="mr"), "models_split")
        self.assertEqual(self.cls(verdict="short", lid_lang="", lid2_lang=""), "short")
        self.assertEqual(self.cls(verdict="other_script", lid_lang="", lid2_lang="", latin_share="0.3"),
                         "other_script")

    def test_two_proportion_p(self):
        self.assertEqual(llc.two_prop_p(0, 100, 0, 10), 1.0)
        self.assertGreater(llc.two_prop_p(10, 100, 1, 10), 0.5)
        self.assertLess(llc.two_prop_p(1, 1000, 30, 100), 0.001)

    def test_report_train_validation_and_heldout_labels(self):
        rows = [{"doc_id": f"d{i}", "part": "Part_1" if i < 8 else "Heldout", "verdict": "agree", "lid_lang": "hi",
                 "lid2_lang": "hi", "latin_share": "0.0", "marker_lang": "hi"} for i in range(10)]
        rows[9].update(lid_lang="sa", lid2_lang="sa", verdict="uncertain")
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            llc.write_csv(d / "ind-hi-a_lang.csv", rows, ["doc_id", "part"] + llc.RESULT_COLS)
            rep, tv, held = llc.task0_report(self.CFG, d, d)
        self.assertEqual((rep[0]["docs"], rep[0]["claimed"], rep[0]["relabel"], rep[0]["reader_sheets"]),
                         (10, 9, 1, "not reader-checked"))
        self.assertEqual(len(tv), len(llc.REPORT_CLASSES))
        self.assertEqual([(h["doc_id"], h["action"], h["label"]) for h in held],
                         [("d8", "keep", "hi"), ("d9", "relabel", "sa")])

    def test_threshold_file_matches_the_config(self):
        import json
        cfg = lang_id.load_config()
        with open(Path(llc.HERE) / "task0_thresholds.json", encoding="utf-8") as f:
            saved = json.load(f)
        for t in saved["thresholds"]:
            self.assertEqual(t["value"], llc.cfg_get(cfg, t["key"]), t["key"])
        self.assertEqual({t["key"] for t in saved["thresholds"]}, {k for k, _, _ in llc.THRESHOLDS})


if __name__ == "__main__":
    unittest.main()
