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


# --- integer over integer is a fraction, not a mixed number (only "2 1/2" with a space is mixed) ---

def test_integer_over_integer_is_a_fraction():
    assert parse_number("12/4") == F(3)
    assert parse_number("10/2") == F(5)
    assert parse_number("12 / 4") == F(3)


def test_correct_answer_written_as_integer_fraction_scores_one():
    task = prepare({"answer_type": "number"}, ["3"], ["4"])
    assert score(task, "<answer>12/4</answer>")["reward"] == 1


def test_mixed_number_with_space_fails_closed():
    assert parse_number("2 1/2") is None
    assert parse_number("-2 1/2") is None
    assert parse_number("2 (1/2)") is None


# --- chained division is ambiguous, so it is refused (1/2/3 is not 1/(2/3)) ---

def test_chained_division_is_refused():
    for text in ("1/2/3", "6/2/3", "1/2/3/4", "-1/2/3"):
        assert parse_number(text) is None, text


def test_chained_division_answer_scores_zero():
    task = prepare({"answer_type": "number"}, ["3/2"], ["1/6"])
    r = score(task, "<answer>1/2/3</answer>")
    assert r == {"reward": 0, "reason": "no parseable number in the answer"}, r


def test_explicit_parentheses_still_allowed():
    assert parse_number("1/(2/3)") == F(3, 2)
    assert parse_number("(1/2)/3") == F(1, 6)
    assert parse_number(r"\frac{1}{\frac{2}{3}}") == F(3, 2)


# --- a comma is a thousands separator only; "1,2" is not 12 ---

def test_comma_pair_is_not_a_number():
    assert parse_number("1,2") is None
    assert parse_number("2,5") is None
    assert parse_number("0,5") is None


def test_hedge_with_comma_scores_zero():
    task = prepare({"answer_type": "number"}, ["12"], ["1", "2"])
    assert score(task, "<answer>1,2</answer>")["reward"] == 0
    assert score(task, "<answer>2,5</answer>")["reward"] == 0


def test_thousands_separator_is_accepted():
    assert parse_number("1,000") == F(1000)
    assert parse_number("12,345") == F(12345)
    assert parse_number("-1,234,567.5") == F(-2469135, 2)
    assert parse_number(r"\boxed{1,000}") == F(1000)


def test_indian_digit_grouping_is_accepted_like_the_western_one():
    """Lakh and crore grouping (1,00,000) is how Hindi, Marathi, Bengali and the other Indic tasks write large numbers; the
    same two styles are read by rl/indic/indic_verifier.py."""
    assert parse_number("1,00,000") == F(100000)
    assert parse_number("10,00,000") == F(1000000)
    assert parse_number("12,34,567") == F(1234567)
    assert parse_number("1,23,45,678") == F(12345678)
    assert parse_number("-1,00,000.5") == F(-200001, 2)
    assert parse_number(r"\boxed{1,00,000}") == F(100000)
    assert parse_number("1,00,000/4") == F(25000)
    assert parse_number(r"\frac{1,00,000}{3}") == F(100000, 3)
    assert parse_number("12,345") == F(12345) and parse_number("1,234,567") == F(1234567)   # still both styles at once


def test_a_comma_that_is_in_neither_grouping_style_is_still_refused():
    for text in ("1,2", "12,34", "1,00,00", "1,0,000", "1,00,0000", "111,11,111", "0,5", "1,00,000,", ",1,00,000", "0.1,00,000", "1.5,00,000"):
        assert parse_number(text) is None, text


def test_an_indian_grouped_answer_scores_and_a_comma_hedge_still_does_not():
    task = prepare({"answer_type": "number"}, ["100000"], ["99999"])
    assert score(task, "<answer>1,00,000</answer>")["reward"] == 1
    assert score(task, "<answer>1,2</answer>")["reward"] == 0


def test_a_thousands_separator_inside_a_fraction_is_kept():
    assert parse_number(r"\frac{1,000}{3}") == F(1000, 3)
    assert parse_number("1,000/4") == F(250)
    assert parse_number(r"\frac{1,2}{3}") is None      # a comma that is not a thousands separator
    assert parse_number("1,000,00") is None
    assert parse_number("0.1,234") is None             # a comma after a decimal point is not a separator
    assert parse_number("1.5,000") is None
    assert parse_number("1,234.5") == F(2469, 2)

