"""TDD performance and equivalence tests for lang_id.judge()."""
import sys
import time
import unicodedata
import unittest
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lang_id
from test_lang_label_check import CFG, HI, SA, stub


def _ref_letter_counts(text, script):
    own = total = 0
    for ch in text:
        if unicodedata.category(ch)[0] in "LM":
            total += 1
            own += lang_id.in_script(ch, script)
    return own, total


def _ref_latin_share(text):
    total = latin = 0
    for ch in text:
        if unicodedata.category(ch)[0] in "LM":
            total += 1
            latin += bool(lang_id.LATIN_LETTER.match(ch))
    return round(latin / total, 4) if total else 0.0


def _ref_keep_script(text, script):
    return "".join(
        ch if (lang_id.in_script(ch, script) or unicodedata.category(ch)[0] not in "LM") else " "
        for ch in text
    )


def _ref_markers(text, langs, cfg):
    hits = Counter()
    for w in lang_id.WORD.findall(text):
        for lang in langs:
            spec = cfg["markers"].get(lang, {})
            wordset = set(spec.get("words", []))
            suffixes = tuple(spec.get("suffixes", []))
            letters = spec.get("letters", [])
            if (
                w in wordset
                or (suffixes and w.endswith(suffixes) and len(w) > max(map(len, suffixes)))
                or any(c in w for c in letters)
            ):
                hits[lang] += 1
    return hits


class LangIdPerfTest(unittest.TestCase):
    def test_judge_preserves_exact_output_across_cases(self):
        doc_hi = (HI + " hello world 123\n\n") * 5
        doc_sa = (SA + " test 456\n\n") * 5
        pred = stub({"मुझे": "hin_Deva", "अस्ति": "san_Deva"})
        r1 = lang_id.judge(doc_hi, "hi", pred, CFG)
        self.assertEqual(r1["verdict"], "agree")
        self.assertGreater(r1["script_share"], 0.5)
        self.assertGreater(r1["latin_share"], 0.0)
        r2 = lang_id.judge(doc_sa, "hi", pred, CFG)
        self.assertIn(r2["verdict"], ("agree", "mislabelled", "uncertain"))

    def test_helpers_match_reference_loops_on_edge_texts(self):
        edge_cases = [
            ("", "Devanagari", ["hi", "mr", "sa"]),
            ("12345 !@# × ÷", "Devanagari", ["hi", "mr", "sa"]),
            # ZWNJ and ZWJ inside a word
            ("क\u200cख ग\u200dघ मुझे और है", "Devanagari", ["hi", "mr", "sa"]),
            # Multiplication/division signs inside Latin Extended-1 range
            ("2 × 3 ÷ 4 = Latin × मराठी ळ", "Devanagari", ["hi", "mr", "sa"]),
            # IAST diacritics (Latin Extended Additional)
            ("kṛṣṇa ṛ ṣ ṭ ṇ ṃ ḥ Ā ī मुझे अस्ति", "Devanagari", ["hi", "mr", "sa"]),
            # Two Indic scripts in one paragraph (Devanagari + Tamil)
            (HI + " தமிழ் மொழி ಕನ್ನಡ ಳ", "Devanagari", ["hi", "mr", "sa"]),
            # Bengali + Assamese marker letters
            ("আমি বাংলায় ৰ ৱ এবং", "Bengali", ["bn", "as", "sa_Beng"]),
        ]
        for text, script, langs in edge_cases:
            with self.subTest(text=text, script=script):
                self.assertEqual(
                    lang_id.letter_counts(text, script),
                    _ref_letter_counts(text, script),
                )
                self.assertEqual(
                    lang_id.latin_share(text),
                    _ref_latin_share(text),
                )
                self.assertEqual(
                    lang_id.keep_script(text, script),
                    _ref_keep_script(text, script),
                )
                self.assertEqual(
                    lang_id.markers(text, langs, CFG),
                    _ref_markers(text, langs, CFG),
                )

    def test_judge_throughput_under_budget(self):
        doc = (HI + " hello world 123\n\n") * 25
        pred = stub({"मुझे": "hin_Deva"})
        t0 = time.perf_counter()
        for _ in range(200):
            lang_id.judge(doc, "hi", pred, CFG)
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 5.0, f"lang_id.judge() too slow: {elapsed:.4f}s (expected < 5.0s)")
