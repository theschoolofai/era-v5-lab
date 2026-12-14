"""The pinned cleaner must not raise on a valid Telugu document of short words.

The clean job fails the whole part when clean() raises (clean_job.py:529-539: it writes failure.json with the part and
the doc_id, then stops; by design, nothing passes uncleaned), and every retry meets the same document. DB-D4-012 (Data
B's repetition rule for ind-te-fw2 and ind-te-sangraha-s, clean.py:9681-9690) computes
max(words.count(w) for w in set(words) if len(w) > 2) once a document has 200 or more words and no run of 8 equal
words. When no word is longer than 2 characters, max() gets nothing and raises ValueError. A page of two-digit numbers
(lottery results, a score table) or a list of the Telugu letters is such a document.

The test runs clean() on both packs with two such documents: 300 two-digit numbers, and the Telugu alphabet (43
letters, 7 times, in one paragraph; laid out 6 to a line, an earlier rule drops it first). The controls go through on main: the same documents with one Telugu word of 6
characters added (the rule then has a word to count), and the first 199 numbers (the rule stops before max()). The
runs and the setup checks (each document has 200 or more words, none longer than 2 characters, no run of 8 equal
words; the control word is longer than 2; the cleaner is the pinned one) are in setUpClass, so a broken setup is reported as an error, not as the
expected failure.

Expected to fail on main 0863fad3 (clean.json pins spec_v1_5/clean.py, caabce25...): clean() raises ValueError in
DB-D4-012 for all four. Remove @unittest.expectedFailure when clean.json pins a cleaner with the fix (for example
max(..., default=0), so such a document is kept); until then a pass is an unexpected success.

  cd teams/01-data-a/pipeline/tests && python -m pytest test_pinned_cleaner_no_raise.py -q
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import unittest

REPO = Path(__file__).resolve().parents[4]
PIN = json.loads((REPO / "teams/01-data-a/pipeline/clean.json").read_text(encoding="utf8"))
CLEAN = REPO / PIN["clean"]                              # the cleaner the pipeline runs (clean.json)
PACKS = ("ind-te-fw2", "ind-te-sangraha-s")
LETTERS = "అ ఆ ఇ ఈ ఉ ఊ ఎ ఏ ఐ ఒ ఓ ఔ క ఖ గ ఘ చ ఛ జ ఝ ట ఠ డ ఢ ణ త థ ద ధ న ప ఫ బ భ మ య ర ల వ శ ష స హ".split()
WORD = "తెలుగు"                                         # 6 characters: a word the rule can count
NUMBERS = [str(10 + i % 90) for i in range(300)]        # 10 to 99: no word over 2 characters, no two equal in a row
DOCS = {
    "numbers": " ".join(NUMBERS),
    "letters": " ".join(LETTERS * 7),
}
CONTROLS = {
    "numbers_and_a_word": " ".join(NUMBERS) + " " + WORD,
    "letters_and_a_word": " ".join(LETTERS * 7) + " " + WORD,
    "199_numbers": " ".join(NUMBERS[:199]),
}


def run_clean(clean, pack, text):
    """The action, or 'raised <type>: <message>'."""
    try:
        return clean.clean({"doc_id": "x", "pack_id": pack, "lang_label": "tel_Telu", "url": "", "text": text})[0]
    except Exception as e:
        return f"raised {type(e).__name__}: {e}"


def longest_run(words):
    best = run = 1
    for a, b in zip(words, words[1:]):
        run = run + 1 if a == b else 1
        best = max(best, run)
    return best


class TeluguShortWordsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if hashlib.sha256(CLEAN.read_bytes()).hexdigest() != PIN["clean_sha256"]:
            raise AssertionError(f"setup: {PIN['clean']} is not the pinned cleaner ({PIN['clean_sha256'][:12]}...)")
        spec = importlib.util.spec_from_file_location("pinned_clean_no_raise", CLEAN)
        clean = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(clean)
        for name, text in DOCS.items():
            words = text.split()
            if len(words) < 200 or max(map(len, words)) > 2 or longest_run(words) >= 8:
                raise AssertionError(f"setup: {name} has {len(words)} words, the longest {max(map(len, words))} characters, "
                                     f"a run of {longest_run(words)}; it must have 200 or more, none over 2, no run of 8")
        if len(WORD) <= 2 or len(NUMBERS[:199]) != 199:
            raise AssertionError("setup: the control word must be longer than 2 characters, and the short control 199 words")
        cls.hits = {(p, n): run_clean(clean, p, t) for p in PACKS for n, t in DOCS.items()}
        cls.controls = {(p, n): run_clean(clean, p, t) for p in PACKS for n, t in CONTROLS.items()}

    def test_control_with_a_longer_word_or_fewer_words_clean_goes_through(self):
        raised = {k: v for k, v in self.controls.items() if v.startswith("raised")}
        self.assertEqual(raised, {})

    @unittest.expectedFailure
    def test_a_document_of_200_or_more_short_words_does_not_raise(self):
        raised = {f"{p} {n}": v for (p, n), v in self.hits.items() if v.startswith("raised")}
        self.assertEqual(raised, {}, f"clean() raised on {len(raised)} of {len(self.hits)} documents of 200 or more words, none over "
                                     "2 characters (DB-D4-012's max() over an empty list); the clean job fails the whole part")


if __name__ == "__main__":
    unittest.main()
