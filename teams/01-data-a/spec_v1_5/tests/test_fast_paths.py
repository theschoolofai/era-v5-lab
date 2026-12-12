"""Two fast paths in cleaner v1.5 (Team 1, 12 Dec 2026) change speed only: each rule gives the same result as its code before.

- DA-D3-003 (English packs): a line with no more non-ASCII characters than ASCII letters is never mostly non-Latin, so the
  per-letter loop is skipped for it.
- DB-A6-019 (Hindi packs): a text with no CYRILLIC character has no word that mixes Latin and Cyrillic, so the per-word,
  per-character loop is skipped for it.

The references below are the two rules as they were at cleaner pin caabce25. The pinned cleaner must agree with them on hand-made
edge cases and on random text mixed from several scripts. All text is made up here."""
import json
import pathlib
import random
import re
import sys
import unicodedata

import pytest

TEAM = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TEAM / "pipeline"))
sys.dont_write_bytecode = True
import clean_job as job  # noqa: E402  (a plain import: if it breaks, the file fails instead of skipping)


def reference_d3(t):
    """DA-D3-003's d3() before the fast path (pin caabce25), unchanged."""
    def latin(c):
        return unicodedata.name(c, "").split(" ")[0] == "LATIN"

    def foreign(l):
        if l.isascii():
            return False
        letters = [c for c in l if c.isalpha()]
        return len(letters) >= 3 and sum(not latin(c) for c in letters) / len(letters) > 0.5
    return "\n".join(l for l in t.split("\n") if not foreign(l))


_WORDS = re.compile(r"[^\W\d_]+", re.UNICODE)
_YIDDISH = re.compile(r"\(यिद्दीश[ः:][ \t]*[Ѐ-ӿ]")


def reference_a6(text):
    """DB-A6-019's medicine_a6() before the fast path (pin caabce25), unchanged."""
    if _YIDDISH.search(text):
        return True
    for match in _WORDS.finditer(text):
        scripts = {unicodedata.name(char, "").split(" ", 1)[0] for char in match.group()}
        if "LATIN" in scripts and "CYRILLIC" in scripts:
            return True
    return False


@pytest.fixture(scope="module")
def clean():
    pin = json.loads((TEAM / "pipeline" / "clean.json").read_text())["clean_sha256"]
    return job.load_clean(TEAM / "spec_v1_5" / "clean.py", pin)   # the pinned bytes, loaded the way the run loads them


@pytest.fixture(scope="module")
def d3(clean):
    rule = clean._english_d3_003()

    def run(text):
        action, out = rule({"doc_id": "d", "pack_id": "en-dclm", "lang_label": "en", "text": text})
        return text if action == "keep" else (None if action == "drop" else out)
    return run


@pytest.fixture(scope="module")
def a6(clean):
    rule = clean._indic_db_a6_019()
    return lambda text: rule({"doc_id": "d", "pack_id": "ind-hi-fw2", "lang_label": "hin_Deva", "text": text})[0] == "drop"


def expected_d3(text):
    out = reference_d3(text)
    return None if not out.strip() else out


def expected_a6(text):
    return reference_a6(text)   # True is a drop; False is a keep (_std keeps on False before it looks at the text)


D3_EDGE = [
    "", "plain ascii line", "“quoted” — dashed", "café au lait", "naïve résumé déjà vu",
    "Привет мир", "abc Привет", "ab Привет", "abcdef Привет", "abcdefg Привет",   # around N == A
    "日本語のテキスト", "a日本", "ab日本語", "abc日本語", "abcd日本語漢字",
    "é́́́ abc", "̀̀̀̀ Ж", "1234 ٤٥٦ ж", "ΑΒΓ", "ΑΒΓ abc", "ΑΒ abc",
    "\ud800\ud800\ud800 абв", "\ud800 a", "ǅǈǋ ж", "ﬁﬂ абв", "ⅫⅪ абв", "x" * 3 + "ж" * 3, "x" * 3 + "ж" * 4,
    "line one\nПривет мир\nline three", "ж\nжж\nжжж\nabc", "  \t ж ж ж  ", "中　文　字",
]

A6_EDGE = [
    "", "हिन्दी पाठ", "हिन्दी text in English", "Москва है", "Mоscow",   # the last: Latin M, s, c, w with a Cyrillic о
    "Moscow Москва", "abc҃def", "abᲀcd", "xꙁy", "z\U0001e030q", "ⷠab", "Ѐa", "aӿ", "ꙮ ab",
    "(यिद्दीश: Шалом)", "(यिद्दीशः ж)", "(यिद्दीश:ab)", "\ud800 Ж a", "Ж1a", "Ж_a", "Жa", "а́b",
]

SCRIPTS = ["abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ", "0123456789 .,;:!?-()[]_", "éèêëàâîïôöùûüçñßøåæœ",
           "абвгдежзийклмнопрстуфхцчшщъыьэюяЀӿᲀꙁⷠ", "αβγδεζηθικλμνξοπρστυφχψω", "日本語中文字漢字のテキスト",
           "हिन्दीमराठीनेपाली", "“”‘’—–…•\n", "̀́̂҃​‍﻿"]


def random_texts(n, seed, longest=40):
    rng = random.Random(seed)
    for _ in range(n):
        weights = [rng.random() ** 3 for _ in SCRIPTS]
        yield "".join(rng.choice(rng.choices(SCRIPTS, weights)[0]) for _ in range(rng.randint(0, longest)))


@pytest.mark.parametrize("text", D3_EDGE)
def test_d3_edge_cases_give_the_same_result(d3, text):
    assert d3(text) == expected_d3(text)


def test_d3_random_lines_give_the_same_result(d3):
    lines = [t.replace("\n", " ") for t in random_texts(30000, seed=20261212)]
    assert [l for l in lines if d3(l) != expected_d3(l)] == []
    assert sum(1 for l in lines if expected_d3(l) != l) > 1000   # the sample does hit foreign lines


def test_d3_a_whole_document_gives_the_same_text(d3):
    text = "\n".join(t.replace("\n", " ") for t in random_texts(5000, seed=7))
    assert d3(text) == expected_d3(text)


@pytest.mark.parametrize("text", A6_EDGE)
def test_a6_edge_cases_give_the_same_result(a6, text):
    assert a6(text) == expected_a6(text)


def test_a6_random_texts_give_the_same_result(a6):
    texts = list(random_texts(30000, seed=11, longest=12))
    assert [t for t in texts if a6(t) != expected_a6(t)] == []
    assert sum(map(reference_a6, texts)) > 300   # the sample does hit words that mix Latin and Cyrillic


def test_a6_agrees_on_every_cyrillic_character(a6):
    cyrillic = [chr(cp) for cp in range(0x110000) if unicodedata.name(chr(cp), "").split(" ", 1)[0] == "CYRILLIC"]
    assert len(cyrillic) > 400
    for c in cyrillic:   # each joined to a Latin letter, alone, and after a space: the same verdict as the reference
        for text in ("a" + c, c, "a " + c):
            assert a6(text) == expected_a6(text), (hex(ord(c)), text)
