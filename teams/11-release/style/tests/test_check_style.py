"""Tests of check_style.py.

    python -m pytest teams/11-release/style/tests -q
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import check_style as cs  # noqa: E402

# 15 words before the abbreviation and 15 after: one sentence of 31 words, or two short ones if split at it
HEAD = "We ran the small model on the full test set last week and it passed every check"
TAIL = "the one we trained in week two with the same data and the same settings as before"


def long_sentences(text):
    return [e for e in cs.check_text(text) if "long-sentence" in e[3]]


def test_the_fixtures():
    with open(os.path.join(HERE, "four_errors.md")) as h:
        assert len([e for e in cs.check_text(h.read()) if e[2] == "error"]) == 4


def test_an_abbreviation_does_not_end_a_sentence():
    for abbr in ("e.g.", "i.e.", "vs.", "cf."):
        assert len(long_sentences(f"{HEAD}, {abbr} {TAIL}.")) == 1, abbr


def test_two_short_sentences_are_not_one_long_one():
    assert list(cs.sentences("We ran it. It passed. See the log (e.g. run 3).")) == [
        "We ran it.", "It passed.", "See the log (e.g. run 3)."]
