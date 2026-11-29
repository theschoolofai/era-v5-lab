#!/usr/bin/env python3
"""Tests of ke2_misspell_bn.py: the committed ke2_misspell_bn_v1.csv against its committed marks file.
No network, no packs needed. Run: python -m unittest test_ke2_misspell_bn (from teams/02-data-b/mix)."""
import csv
import hashlib
import io
import random
import tempfile
import unicodedata
import unittest
from pathlib import Path

import ke2_misspell_bn as m

HERE = Path(__file__).resolve().parent
MARKS = HERE / "ke2_misspell_bn_marks_v1.csv"
OUT = HERE / "ke2_misspell_bn_v1.csv"
NOTE = HERE / "ke2_misspell_bn_v1.md"

# The reader's group rulings of 29 Nov 2026 (ids in the marks file).
OLD_SPELLINGS = "p000 p004 p016 p021 p024 p040 p005 p013 p038 p105 p191 p234 p330 p202 p220 p224 p249".split()
ISLAMIC = "p076 p091 p244 p246 p247".split()
NAME_TYPOS = "p008 p063 p072 p165".split()
NAME_VARIANTS = "p120 p331".split()
POLIS = "p108 p138".split()
# Re-marked `drop` after an independent recheck (names, foreign forms, a backwards pair); the md lists the reasons.
RECHECK_DROPS = "p329 p347 p213 p262 p204 p037 p248 p206 p348 p101 p018".split()
# Dropped on 30 Nov 2026 after the reader's ruling (p102 was one of the 30 he read: reader ruled drop after the recheck).
READER_DROPS = "p328 p290 p344 p102 p200".split()


def rows(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def mk(i, wrong, right, pattern="vowel_length", kind="misspelling", count="1", conf="high"):
    return {"id": f"p{i:03d}", "wrong": wrong, "right": right, "proposed": "good", "category": "x",
            "confidence": conf, "pattern": pattern, "ke2_kind": kind, "count_wrong": str(count), "count_right": "1000"}


class Rebuild(unittest.TestCase):
    def test_build_reproduces_the_committed_csv_byte_for_byte(self):
        out, _ = m.build(m.read_marks(MARKS))
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "out.csv"
            m.write(out, p)
            self.assertEqual(p.read_bytes(), OUT.read_bytes())

    def test_command_line_prints_the_hash_of_the_committed_file(self):
        import contextlib
        import json
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()) as buf:
            m.main(["--marks", str(MARKS), "--out", str(Path(d) / "o.csv")])
        self.assertEqual(json.loads(buf.getvalue())["sha256"], hashlib.sha256(OUT.read_bytes()).hexdigest())

    def test_the_marks_file_has_the_350_candidates_in_order(self):
        marks = rows(MARKS)
        self.assertEqual([r["id"] for r in marks], [f"p{i:03d}" for i in range(350)])


class Caps(unittest.TestCase):
    def test_caps_hold_over_both_kinds_together_and_are_in_use(self):
        out = rows(OUT)
        right, pattern = {}, {}
        for r in out:
            right[r["right"]] = right.get(r["right"], 0) + 1
            pattern[r["pattern"]] = pattern.get(r["pattern"], 0) + 1
        self.assertLessEqual(max(right.values()), 2)
        self.assertLessEqual(max(pattern.values()), 36)
        self.assertEqual(sorted(pattern.values()), [28, 36, 36, 36, 36, 36])   # the cap cuts five of the six patterns
        self.assertEqual(pattern["chandrabindu"], 28)                          # the one pattern under the cap
        kinds = [r["kind"] for r in out]
        self.assertEqual((len(out), kinds.count("misspelling"), kinds.count("real_word_confusion")), (208, 173, 35))

    def test_constants_are_those_of_1013(self):
        self.assertEqual((m.MAX_PER_RIGHT, m.MAX_PER_PATTERN), (2, 36))

    def test_per_right_cap_on_made_up_rows(self):
        r = [mk(i, f"w{i}", "R", count=10 - i) for i in range(5)]
        self.assertEqual([x["id"] for x in m.apply_caps(r)], ["p000", "p001"])   # the two most frequent

    def test_caps_count_both_kinds_together_on_made_up_rows(self):
        r = [mk(i, f"w{i}", "R", kind="misspelling" if i % 2 else "real_word_confusion", count=10 - i) for i in range(4)]
        self.assertEqual(len(m.apply_caps(r)), 2)                       # 2 per right word over both kinds
        r = [mk(i, f"w{i}", f"R{i}", kind="misspelling" if i < 20 else "real_word_confusion") for i in range(40)]
        out, _ = m.build(r)
        self.assertEqual(len(out), 36)                                  # 36 per pattern over both kinds

    def test_a_misspelling_wins_a_cap_over_a_real_word_confusion(self):
        r = [mk(0, "a", "R", kind="real_word_confusion", count=900), mk(1, "b", "R", count=1),
             mk(2, "c", "R", count=2)]
        self.assertEqual(sorted(x["id"] for x in m.apply_caps(r)), ["p001", "p002"])   # not the frequent real word
        r = [mk(i, f"w{i}", f"R{i}", kind="real_word_confusion", count=900) for i in range(36)] + \
            [mk(100 + i, f"v{i}", f"S{i}", count=1) for i in range(3)]
        kept = m.apply_caps(r)
        self.assertEqual(len(kept), 36)
        self.assertEqual(sum(x["ke2_kind"] == "misspelling" for x in kept), 3)           # all 3 misspellings kept

    def test_per_pattern_cap_on_made_up_rows(self):
        r = [mk(i, f"w{i}", f"R{i}") for i in range(40)]
        self.assertEqual(len(m.apply_caps(r)), 36)

    def test_a_read_row_survives_a_cap_and_a_small_pattern_is_kept_first(self):
        old = m.READER_IDS
        m.READER_IDS = frozenset({"p000"})
        try:
            r = [mk(0, "a", "R", count=1), mk(1, "b", "R", count=50), mk(2, "c", "R", count=60)]
            self.assertEqual(sorted(x["id"] for x in m.apply_caps(r)), ["p000", "p002"])   # read row first, then count
        finally:
            m.READER_IDS = old
        r = [mk(0, "a", "R", pattern="big"), mk(1, "b", "R", pattern="big"), mk(2, "c", "R", pattern="small"),
             mk(3, "d", "S", pattern="big")]
        self.assertIn("p002", [x["id"] for x in m.apply_caps(r)])    # R keeps its small-pattern row


class Kinds(unittest.TestCase):
    def test_only_accepted_kinds_and_none_left_out_comes_back(self):
        marks = {r["id"]: r for r in rows(MARKS)}
        out = rows(OUT)
        self.assertEqual({r["kind"] for r in out}, set(m.KINDS))
        left_out = {(r["wrong"], r["right"]) for r in marks.values() if r["ke2_kind"] not in m.KINDS}
        self.assertEqual(len(left_out), 53)                           # 12 needs_reader + 41 drop
        self.assertFalse(left_out & {(r["wrong"], r["right"]) for r in out})

    def test_every_output_row_is_a_marked_pair_of_its_kind(self):
        marks = {(r["wrong"], r["right"]): r for r in rows(MARKS)}
        for r in rows(OUT):
            k = marks[(r["wrong"], r["right"])]
            self.assertEqual(k["ke2_kind"], r["kind"])
            self.assertEqual(k["pattern"], r["pattern"])
            self.assertEqual((k["count_wrong"], k["count_right"]), (r["wrong_count"], r["right_count"]))

    def test_group_rulings(self):
        marks = {r["id"]: r for r in rows(MARKS)}
        kind = lambda ids: {marks[i]["ke2_kind"] for i in ids}
        self.assertEqual(kind(OLD_SPELLINGS), {"misspelling"})        # ruling 1: old spellings count
        self.assertEqual(len(OLD_SPELLINGS), 17)
        self.assertEqual(kind(ISLAMIC), {"needs_reader"})             # ruling 2: left out
        self.assertEqual(kind(NAME_TYPOS), {"misspelling"})           # ruling 3: clear name typos stay
        self.assertEqual(kind(NAME_VARIANTS), {"drop"})               # ruling 3: established spellings are not slips
        self.assertEqual(kind(POLIS), {"needs_reader"})               # ruling 4: left out
        out = {(r["wrong"], r["right"]) for r in rows(OUT)}
        for i in ISLAMIC + NAME_VARIANTS + POLIS:
            self.assertNotIn((marks[i]["wrong"], marks[i]["right"]), out, i)

    def test_rows_dropped_after_the_recheck(self):
        marks = {r["id"]: r for r in rows(MARKS)}
        self.assertEqual(len(RECHECK_DROPS), 11)
        self.assertEqual({marks[i]["ke2_kind"] for i in RECHECK_DROPS}, {"drop"})
        out = {(r["wrong"], r["right"]) for r in rows(OUT)}
        for i in RECHECK_DROPS:
            self.assertNotIn((marks[i]["wrong"], marks[i]["right"]), out, i)
        self.assertEqual({marks[i]["ke2_kind"] for i in READER_DROPS}, {"drop"})
        for i in READER_DROPS:
            self.assertNotIn((marks[i]["wrong"], marks[i]["right"]), out, i)

    def test_unsure_and_drop_marks_on_made_up_rows(self):
        marks = [mk(0, "a", "A"), mk(1, "b", "B", kind="needs_reader"), mk(2, "c", "C", kind="drop"),
                 mk(3, "d", "D", kind="real_word_confusion")]
        out, st = m.build(marks)
        self.assertEqual([(r["wrong"], r["kind"]) for r in out], [("a", "misspelling"), ("d", "real_word_confusion")])
        self.assertEqual(st["excluded_by_mark"], {"needs_reader": 1, "drop": 1})


class Layout(unittest.TestCase):
    def test_columns_and_constant_fields(self):
        with open(OUT, encoding="utf-8", newline="") as f:
            self.assertEqual(next(csv.reader(f)), ["wrong", "right", "lang", "kind", "pattern", "wrong_count",
                                                   "right_count", "source", "licence", "spot_checked"])
        for r in rows(OUT):
            self.assertEqual((r["lang"], r["source"], r["licence"]), ("bn", m.SOURCE, m.LICENCE))
            self.assertIn(r["pattern"], {"vowel_length", "sibilant", "na_nna", "ja_ya", "ra_rra", "chandrabindu"})
            self.assertIn(r["spot_checked"], {"y", ""})
            self.assertTrue(r["wrong_count"].isdigit() and r["right_count"].isdigit())
            self.assertNotEqual(r["wrong"], r["right"])
            self.assertGreaterEqual(int(r["wrong_count"]), 1)

    def test_no_duplicate_pair_and_misspellings_come_first(self):
        out = rows(OUT)
        self.assertEqual(len({(r["wrong"], r["right"]) for r in out}), len(out))
        kinds = [r["kind"] for r in out]
        self.assertEqual(kinds, sorted(kinds, key=m.KINDS.index))

    def test_licence_names_both_packs_in_spdx_style(self):
        self.assertEqual(m.LICENCE, "ODC-By-1.0 AND CC-BY-4.0")


class Unicode(unittest.TestCase):
    def test_every_cell_is_nfc(self):
        for path in (OUT, MARKS):
            for r in rows(path):
                for v in r.values():
                    self.assertTrue(unicodedata.is_normalized("NFC", v), (path.name, v))

    def test_read_marks_puts_text_in_nfc(self):
        decomposed = "\u0997\u09be\u09a1\u09bc\u09bf"   # ড + nukta stays two code points in NFC
        composed = "\u0997\u09be\u09dc\u09bf"      # U+09DC: a composition exclusion, NFC splits it
        self.assertEqual(unicodedata.normalize("NFC", composed), decomposed)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "m.csv"
            with open(p, "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(mk(0, "a", "b")))
                w.writeheader()
                w.writerow(mk(0, composed, "e\u0301"))
            got = m.read_marks(p)[0]
        self.assertEqual(got["wrong"], decomposed)
        self.assertEqual(got["right"], "\u00e9")

    def test_code_never_uses_nfkc(self):
        text = (HERE / "ke2_misspell_bn.py").read_text(encoding="utf-8").replace("never NFKC", "")
        self.assertNotIn("NFKC", text)
        self.assertIn('"NFC"', text)


class ReaderCheck(unittest.TestCase):
    def test_thirty_ids_13_low_and_17_random(self):
        marks = rows(MARKS)
        self.assertEqual((len(m.READER_LOW), len(m.READER_RANDOM), len(m.READER_IDS)), (13, 17, 30))
        low = [r["id"] for r in marks if r["confidence"] == "low"]
        self.assertEqual(sorted(m.READER_LOW), sorted(low))
        rest = [r["id"] for r in marks if r["confidence"] != "low"]
        self.assertEqual(sorted(random.Random(m.SEED).sample(rest, 17)), sorted(m.READER_RANDOM))

    def test_reader_checked_flag_is_exactly_the_reader_ids_that_are_included(self):
        marks = {r["id"]: r for r in rows(MARKS)}
        flagged = {(r["wrong"], r["right"]) for r in rows(OUT) if r["spot_checked"] == "y"}
        expect = {(marks[i]["wrong"], marks[i]["right"]) for i in m.READER_IDS if marks[i]["ke2_kind"] in m.KINDS}
        self.assertEqual(flagged, expect)
        self.assertEqual(len(flagged), 15)

    def test_the_other_15_reader_rows_are_left_out_by_their_marks(self):
        marks = {r["id"]: r for r in rows(MARKS)}
        left = sorted(i for i in m.READER_IDS if marks[i]["ke2_kind"] not in m.KINDS)
        self.assertEqual(len(left), 15)
        self.assertEqual({marks[i]["ke2_kind"] for i in left}, {"needs_reader", "drop"})
        self.assertEqual(sum(marks[i]["ke2_kind"] == "needs_reader" for i in left), 12)
        _, st = m.build(rows(MARKS))
        self.assertEqual(st["reader_ids_not_included"], left)
        self.assertEqual(st["reader_checked_included"], 15)


class Note(unittest.TestCase):
    def test_note_holds_the_hash_and_the_counts_of_the_csv(self):
        text = NOTE.read_text(encoding="utf-8")
        self.assertIn(hashlib.sha256(OUT.read_bytes()).hexdigest(), text)
        self.assertIn(hashlib.sha256(MARKS.read_bytes()).hexdigest(), text)
        out = rows(OUT)
        self.assertIn(f"{len(out)} rows", text)
        self.assertEqual(len(out), 208)
        self.assertIn("python ke2_misspell_bn.py --marks ke2_misspell_bn_marks_v1.csv --out ke2_misspell_bn_v1.csv", text)


if __name__ == "__main__":
    unittest.main()
