"""Edge-case tests for the G10 math verifier (Ranjani, week 4)."""
from __future__ import annotations

import sys
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from math_verifier import parse_number, prepare, score  # noqa: E402

F = Fraction


def test_plain_fraction():
    assert parse_number("5/6") == F(5, 6)


def test_frac_latex():
    assert parse_number(r"\frac{5}{6}") == F(5, 6)


def test_dfrac_short():
    assert parse_number(r"\dfrac56") == F(5, 6)


def test_nested_frac():
    assert parse_number(r"\frac{1}{\frac{2}{3}}") == F(3, 2)


def test_double_nested_frac():
    assert parse_number(r"\frac{\frac{1}{2}}{3}") == F(1, 6)


def test_negative_denominator():
    assert parse_number(r"\frac{1}{-2}") == F(-1, 2)


def test_negative_numerator():
    assert parse_number(r"-\frac{1}{2}") == F(-1, 2)


def test_unicode_half():
    assert parse_number("½") == F(1, 2)


def test_unicode_three_quarters():
    assert parse_number("¾") == F(3, 4)


def test_mixed_number_fails_closed():
    assert parse_number(r"1\frac{1}{2}") is None


def test_decimal():
    assert parse_number("0.5") == F(1, 2)


def test_negative_decimal():
    assert parse_number("-3.0") == F(-3)


def test_boxed():
    assert parse_number(r"\boxed{5}") == F(5)


def test_unicode_minus():
    assert parse_number("\u22125") == F(-5)


def test_empty_is_none():
    assert parse_number("") is None


def test_garbage_is_none():
    assert parse_number("hello") is None


def _task():
    return prepare({"answer_type": "number"}, ["-3"], ["-2"])


def test_single_correct_answer_scores_one():
    assert score(_task(), "<answer>-3</answer>")["reward"] == 1
    assert score(_task(), "<answer>-3</answer> and again <answer>-3.0</answer>")["reward"] == 1   # same number twice


def test_unparseable_extra_answer_is_a_hedge():
    """A correct answer plus an extra tag that is not a number scores 0, like two different numbers."""
    for completion in ("<answer>-3</answer><answer>three</answer>",
                       "<answer>-3</answer><answer>-2 or -3</answer>",
                       "<answer>-2 or -3</answer><answer>-3</answer>",
                       "<answer></answer><answer>-3</answer>"):                       # an empty tag is not a number either
        r = score(_task(), completion)
        assert r["reward"] == 0 and r["reason"] == "an answer tag does not hold a number", (completion, r)
    assert score(_task(), "<answer>-3</answer><answer>-2</answer>")["reason"] == "more than one distinct answer"
    assert score(_task(), "<answer>three</answer>")["reason"] == "no parseable number in the answer"


def test_multidigit_fraction_chained_division_and_commas():
    assert parse_number("12/3") == F(4, 1)
    assert parse_number("100/4") == F(25, 1)
    assert parse_number("1/2/2") is None
    assert parse_number("1/2/3") is None
    assert parse_number("(1/2)/3") == F(1, 6)
    assert parse_number("1/(2/3)") == F(3, 2)
    assert parse_number("1/(2/2)") == F(1, 1)
    assert parse_number(r"\frac{1}{\frac{2}{3}}") == F(3, 2)
    assert parse_number("1 2/3") is None
    assert parse_number("1(2/3)") is None
    assert parse_number("1,234") == F(1234, 1)
    assert parse_number("1,234,567") == F(1234567, 1)
    assert parse_number("1,234.5") == F(2469, 2)
    assert parse_number("1,00,000") == F(100000, 1)
    assert parse_number("10,00,000") == F(1000000, 1)
    assert parse_number("1,23,456") == F(123456, 1)
    assert parse_number("1,00,000.5") == F(200001, 2)
    assert parse_number("1,2") is None
    assert parse_number("12,34") is None
    assert parse_number("12,34,56") is None
    assert parse_number("0.1,234") is None
    assert parse_number("1.5,000") is None
    assert parse_number("0.1,00,000") is None
    assert score(prepare({"answer_type": "number"}, ["4"], []), "<answer>12/3</answer>")["reward"] == 1
    assert score(prepare({"answer_type": "number"}, ["1"], []), "<answer>1/2/2</answer>")["reward"] == 0
    assert score(prepare({"answer_type": "number"}, ["1/4"], []), "<answer>1/2/2</answer>")["reward"] == 0
    assert score(prepare({"answer_type": "number"}, ["12"], []), "<answer>1,2</answer>")["reward"] == 0

