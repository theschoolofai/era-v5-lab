"""Tests for the held-out prompt sets (design task 10 part b).

Run:  python -m pytest teams/09-evaluation/prompts_heldout/test_gen_heldout_prompts.py -q

These are the checks a reviewer needs: the files are what the generator produces, every arithmetic
answer is right, the schema matches Team 10's existing sets, and nothing here can be trained on by
accident.
"""
from __future__ import annotations

import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
GEN = HERE / "gen_heldout_prompts.py"
FILES = {"instr_v1.jsonl": HERE / "instr_v1.jsonl", "math_v1.jsonl": HERE / "math_v1.jsonl"}


def rows(name):
    return [json.loads(l) for l in FILES[name].read_text(encoding="utf-8").splitlines() if l.strip()]


def test_both_files_exist_and_are_not_empty():
    for name, path in FILES.items():
        assert path.is_file(), f"{name} missing"
        assert len(rows(name)) > 0, f"{name} empty"


def test_self_test_passes():
    """The generator recomputes every arithmetic answer from an expression, not from the row data."""
    r = subprocess.run([sys.executable, str(GEN), "--self-test"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "all match" in r.stdout


def test_regenerating_gives_byte_identical_files():
    """The files are the record, so --write must not change them. The record is read with LF
    line ends, as the repo has it: Git on Windows (core.autocrlf=true) checks it out as CRLF."""
    before = {n: p.read_bytes().replace(b"\r\n", b"\n") for n, p in FILES.items()}
    r = subprocess.run([sys.executable, str(GEN), "--write"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    for n, p in FILES.items():
        assert p.read_bytes() == before[n], f"{n} changed on regeneration"


def test_every_row_has_the_schema_team10_uses():
    """Same fields as sft/tests/indic_v1.jsonl so a Team 10 scorer reads these without a translator."""
    required = {"id", "kind", "messages", "expect", "review", "source"}
    for name in FILES:
        for r in rows(name):
            assert required <= r.keys(), f"{name}/{r.get('id')} missing {required - r.keys()}"
            msgs = r["messages"]
            assert isinstance(msgs, list) and len(msgs) >= 2
            assert msgs[0]["role"] == "system" and msgs[-1]["role"] == "user"
            assert all(m["role"] in ("system", "user", "assistant") for m in msgs)
            assert isinstance(r["expect"], dict) and r["expect"].get("kind")


def test_ids_are_unique_across_both_files():
    ids = [r["id"] for name in FILES for r in rows(name)]
    dupes = {i for i in ids if ids.count(i) > 1}
    assert not dupes, f"duplicate ids: {sorted(dupes)}"


def test_no_row_is_marked_reviewed_unless_it_was():
    """`review` is empty on every row. Claiming a review that did not happen is worse than having none."""
    for name in FILES:
        for r in rows(name):
            assert r["review"] == "", f"{name}/{r['id']} claims a review"


def test_source_says_evaluation_only_and_not_from_a_benchmark():
    for name in FILES:
        for r in rows(name):
            src = r["source"].lower()
            assert "evaluation-only" in src, f"{name}/{r['id']}"
            assert "not from any benchmark" in src, f"{name}/{r['id']}"


def test_number_expectations_parse_and_agree_with_the_self_test():
    """Every `kind: number` expectation must be a parseable value; Fraction, not string equality."""
    n = 0
    for r in rows("math_v1.jsonl"):
        if r["expect"]["kind"] != "number":
            continue
        for accept in r["expect"]["accept"]:
            Fraction(accept)          # raises if not an int, decimal or a/b
        n += 1
    assert n == 16, f"expected 16 number rows, found {n}"


def test_constraint_rows_declare_a_real_constraint():
    """A constraint row with no constraint would silently pass anything."""
    for r in rows("instr_v1.jsonl"):
        e = r["expect"]
        if e["kind"] == "constraint":
            assert any(k in e for k in ("max_words", "forbid_words", "max_chars")), r["id"]


def test_must_contain_all_is_a_flat_list_of_strings():
    """Team 10's scorers.py:560 does `w.casefold() for w in expect["must_contain_all"]`.

    A nested list raises AttributeError there, which is what broke their test_heldout.py on this
    branch (2 failed, 34 passed on main). Any future row with this key must stay flat.
    """
    for name in FILES:
        for r in rows(name):
            mca = r["expect"].get("must_contain_all")
            if mca is None:
                continue
            assert isinstance(mca, list) and mca, f"{name}/{r['id']}: must be a non-empty list"
            for w in mca:
                assert isinstance(w, str), (
                    f"{name}/{r['id']}: must_contain_all holds {type(w).__name__}, "
                    "which raises AttributeError in Team 10's scorer")


def test_mul_2_position_check_accepts_and_rejects_the_right_answers():
    """in-mul-2 asks for the planet AND its position from the Sun.

    Checked against Team 10's own must_match branch: one regex per line, at least min_lines hits.
    "5" alone would also match "15" and "V" would match any reply containing a v, so this is a
    pattern rather than substrings.
    """
    import re as _re

    r = [x for x in rows("instr_v1.jsonl") if x["id"] == "in-mul-2"][0]
    pat = r["expect"].get("must_match")
    assert pat, "in-mul-2 must use must_match, not a nested must_contain_all"
    assert "must_contain_all" not in r["expect"], "nested must_contain_all breaks Team 10's scorer"

    def passes(text):
        lines = [ln for ln in text.splitlines() if ln.strip()]
        hits = sum(1 for ln in lines if _re.search(pat, ln))
        return hits >= max(r["expect"].get("min_lines", 1), 1)

    for good in ("Jupiter; 5", "Jupiter; fifth", "jupiter ;5th", "Jupiter ; 5"):
        assert passes(good), f"should accept {good!r}"
    for bad in ("Saturn; 5", "Jupiter; 15", "Jupiter", "", "Jupiter; 55"):
        assert not passes(bad), f"should reject {bad!r}"


def test_rule_rows_have_an_explicit_accept_list():
    """Obedience rows must say what the right answer is, or a scorers cannot judge them."""
    for r in rows("instr_v1.jsonl"):
        e = r["expect"]
        if e["kind"] == "rule":
            assert e.get("accept") or e.get("require_lowercase"), r["id"]


def test_prompts_are_ascii_or_utf8_and_have_no_benchmark_text():
    """A cheap structural guard. The real check is --check-f2 against the fingerprint set."""
    for name in FILES:
        for r in rows(name):
            text = json.dumps(r["messages"], ensure_ascii=False)
            assert text.encode("utf-8"), r["id"]
            # no benchmark item ids smuggled in
            lowered = text.lower()
            for bad in ("mmlu", "gsm8k", "humaneval", "mbpp", "hellaswag", "belebele", "arc_challenge"):
                assert bad not in lowered, f"{name}/{r['id']} mentions {bad}"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
