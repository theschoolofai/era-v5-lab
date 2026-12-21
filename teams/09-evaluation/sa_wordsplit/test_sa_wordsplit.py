"""Tests for the Sanskrit word-splitting eval (sa_wordsplit v0).

Run:  python -m pytest teams/09-evaluation/sa_wordsplit -q
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import build_sa_wordsplit as build  # noqa: E402
import score_sa_wordsplit as sc  # noqa: E402

ROWS = sc.load()


def test_file_is_what_the_builder_writes():
    r = subprocess.run([sys.executable, str(HERE / "build_sa_wordsplit.py"), "--check"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_counts():
    assert len(ROWS) == 105
    assert sum(r["role"] == "shot" for r in ROWS) == 2
    assert {r["anuvaka"] for r in ROWS} == {f"4.5.{n}" for n in range(3, 12)}  # 4.5.1-2 are in DCS
    assert len({r["id"] for r in ROWS}) == len(ROWS)


def test_input_has_same_text_as_gold_up_to_the_join_rules():
    """The input is the gold words re-joined; nothing else changes."""
    for r in ROWS:
        assert build.render(r["gold_words"]) == r["input"]
        assert unicodedata.normalize("NFC", r["input"]) == r["input"]


def test_render_rules():
    assert build.render(["नमस्", "ते"]) == "नमस्ते"
    assert build.render(["नमो", "ऽसिमद्भ्यो"]) == "नमोऽसिमद्भ्यो"
    assert build.render(["शम्", "असद्", "द्विपदे"]) == "शमसद्द्विपदे"
    assert build.render(["विश्वम्", "पुष्टम्", "ग्रामे"]) == "विश्वं पुष्टं ग्रामे"
    assert build.render(["अस्मिन्", "अनातुरम्"]) == "अस्मिन्ननातुरम्"
    assert build.render(["मनुर्", "आयजे"]) == "मनुरायजे"
    assert build.render(["नमो", "रुद्रेभ्यो"]) == "नमो रुद्रेभ्यो"


def test_normalise_accepts_edition_and_pause_forms():
    assert sc.normalise("नमस्") == sc.normalise("नमः")
    assert sc.normalise("वधीर्") == sc.normalise("वधीः")
    assert sc.normalise("पतिम्") == sc.normalise("पतिं")
    assert sc.normalise("तद्") == sc.normalise("तत्")
    assert sc.normalise("ऽसिमद्भ्यो") == sc.normalise("असिमद्भ्यो")
    assert sc.normalise("नमो") != sc.normalise("नमः")  # visible forms are not merged


def test_gold_scores_perfectly_and_copy_scores_zero_on_hidden_words():
    gold = {r["id"]: " ".join(r["gold_words"]) for r in ROWS}
    s, _ = sc.score(ROWS, gold)
    assert s["word_f1"] == 1.0 and s["exact_match"] == 1.0 and s["hidden_word_recall"] == 1.0
    copy = {r["id"]: r["input"] for r in ROWS}
    s, _ = sc.score(ROWS, copy)
    assert s["hidden_word_recall"] == 0.0
    assert s["hidden_words"] > 0


def test_over_splitting_is_penalised():
    """Cutting every word in half must lower precision (over-splitting is the common model error)."""
    cut = {}
    for r in ROWS:
        out = []
        for w in r["gold_words"]:
            k = len(w) // 2
            out += [w[:k], w[k:]] if len(w) > 3 else [w]
        cut[r["id"]] = " ".join(out)
    s, _ = sc.score(ROWS, cut)
    assert s["word_precision"] < 0.5


def test_o_before_avagraha_scores_the_same_in_pause_form():
    """-ो before a word in ऽ/अ is -अः joined on: writing it -ः must not lose points (Keshava, Team 2)."""
    pause, changed = {}, 0
    for r in ROWS:
        g = list(r["gold_words"])
        for i in range(len(g) - 1):
            if g[i].endswith("ो") and g[i + 1].startswith("ऽ"):
                g[i] = g[i][:-1] + "ः"
                changed += r["role"] == "test"
        pause[r["id"]] = " ".join(g)
    assert changed == 5
    s, _ = sc.score(ROWS, pause)
    assert s["word_f1"] == 1.0 and s["exact_match"] == 1.0 and s["hidden_word_recall"] == 1.0
    assert sc.words("नमो ऽस्यद्भ्यो") == sc.words("नमः अस्यद्भ्यो")
    assert sc.words("नमो नमः") != sc.words("नमः नमः")  # before a consonant -ो stays -ो


def test_regex_baseline_and_bad_prediction_line(tmp_path):
    s, _ = sc.score(ROWS, {r["id"]: sc.regex_split(r["input"]) for r in ROWS})
    assert (s["hidden_word_recall"], s["word_f1"], s["exact_match"]) == (0.4167, 0.5023, 0.0)
    bad = tmp_path / "p.jsonl"
    bad.write_text('{"output": "x"}\n', encoding="utf-8")
    r = subprocess.run([sys.executable, str(HERE / "score_sa_wordsplit.py"), "score", str(bad)],
                       capture_output=True, text=True)
    assert r.returncode != 0 and "p.jsonl:1" in r.stderr and "Traceback" not in r.stderr


def test_only_the_first_output_line_is_scored():
    """A base model writes the next "Text:"/"Words:" lines after its answer; only the first line counts."""
    run_on = {}
    for i, r in enumerate(ROWS):
        nxt = ROWS[(i + 1) % len(ROWS)]
        run_on[r["id"]] = ("\n" + " ".join(r["gold_words"]) + "\n\nText: " + nxt["input"]
                           + "\nWords: " + " ".join(nxt["gold_words"]))
    s, _ = sc.score(ROWS, run_on)
    assert s["word_f1"] == 1.0 and s["exact_match"] == 1.0
    assert sc.first_line("Words: नमस् ते\nText: x") == "नमस् ते"
    assert sc.first_line("\n  \n") == ""


def test_prompts_command_writes_utf8():
    r = subprocess.run([sys.executable, str(HERE / "score_sa_wordsplit.py"), "prompts"],
                       capture_output=True, env={**os.environ, "PYTHONIOENCODING": "ascii"})
    assert r.returncode == 0, r.stderr.decode("utf-8", "replace")
    first = json.loads(r.stdout.decode("utf-8").splitlines()[0])
    assert first["prompt"].rstrip().endswith("Words:")


def test_missing_prediction_counts_as_empty():
    s, _ = sc.score(ROWS, {})
    assert s["missing_predictions"] == s["items"] and s["word_recall"] == 0.0


def test_shots_are_not_scored_and_appear_in_prompts():
    shots = [r for r in ROWS if r["role"] == "shot"]
    test = next(r for r in ROWS if r["role"] == "test")
    p = sc.prompt_for(test, shots)
    assert all(s["input"] in p for s in shots)
    assert p.rstrip().endswith("Words:")
    s, _ = sc.score(ROWS, {})
    assert s["items"] == len(ROWS) - len(shots)


def test_every_row_cites_its_source():
    for r in ROWS:
        assert "rev 398350" in r["source"] and "CC BY-SA 4.0" in r["source"] and r["anuvaka"] in r["source"]
