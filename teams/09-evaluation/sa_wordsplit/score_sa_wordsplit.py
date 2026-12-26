#!/usr/bin/env python3
"""Prompts and scoring for the Sanskrit word-splitting eval (sa_wordsplit v0).

  python score_sa_wordsplit.py prompts > prompts.jsonl        # one few-shot prompt per test item
  python score_sa_wordsplit.py score predictions.jsonl         # score a model's outputs
  python score_sa_wordsplit.py baseline                        # score the copy-the-input baseline
  python score_sa_wordsplit.py baseline --regex                # score the virama-split regex baseline

predictions.jsonl: one JSON object per line, {"id": "...", "output": "<the model's words>"}.
A test item with no prediction counts as an empty output. Only the first non-empty line of an output is
scored (a leading "Words:" label is dropped), because a base model goes on to write the next "Text:" line.

Scoring compares the model's words with the gold words, in order (difflib alignment), after a light
normalisation of word-final sounds (normalise() below), so a correct split scores the same whether the model
writes the edition's form (नमस्, वधीर्, नमो before ऽ/अ) or the pause form (नमः, वधीः).

Reported, micro-averaged over the test items:
  word P / R / F1   P = matched / predicted words, R = matched / gold words
  hidden-word recall  recall over the gold words that the input does not show as separate words
                      (the joined ones, e.g. both words of नमस्ते); this is the part that needs splitting
  exact match       share of items whose normalised word list equals the gold list
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "sa_wordsplit_v0.jsonl"

VIRAMA = "\u094d"
VISARGA = "\u0903"
ANUSVARA = "\u0902"
AVAGRAHA = "\u093d"
# word-final consonant -> class representative (the pause form where there is one)
FINAL = {"स": VISARGA, "श": VISARGA, "ष": VISARGA, "र": VISARGA,
         "द": "त" + VIRAMA, "च": "त" + VIRAMA, "ग": "क" + VIRAMA,
         "म": "म" + VIRAMA}
PUNCT = "।॥|,.;:\"'"

INSTRUCTION = ("Split the Sanskrit text into its separate words. Where the last consonant of a word is "
               "joined to the next word, write the two words apart. Do not translate or explain. "
               "Write only the words, in order, separated by single spaces.")


def normalise(word: str) -> str:
    w = unicodedata.normalize("NFC", word).strip(PUNCT + " ")
    if w.startswith(AVAGRAHA):          # ऽसिमद्भ्यो == असिमद्भ्यो
        w = "अ" + w[1:]
    if w.endswith(ANUSVARA):            # पतिं == पतिम्
        w = w[:-1] + "म" + VIRAMA
    if w.endswith(VISARGA):
        return w
    if len(w) >= 2 and w.endswith(VIRAMA) and w[-2] in FINAL:
        rep = FINAL[w[-2]]
        return w[:-2] + rep
    return w


O_SIGN = "\u094b"


def normalise_words(tokens):
    """normalise() each word; also a final -ो before a word starting with ऽ or अ counts as -ः.

    -अः before अ- is written -ो (with avagraha in this edition: नमो ऽस्यद्भ्यो, or with अ kept: नमो अश्वेभ्यो),
    so नमो there and its pause form नमः are the same word. Applied the same way to gold, input and output.
    """
    out = [normalise(t) for t in tokens]
    out = [w for w in out if w]
    for i in range(len(out) - 1):
        if out[i].endswith(O_SIGN) and out[i + 1].startswith("अ"):  # ऽ is already अ after normalise()
            out[i] = out[i][:-1] + VISARGA
    return out


def regex_split(text: str) -> str:
    """No-knowledge baseline: a space after every virama that is followed by a consonant."""
    return re.sub("(" + VIRAMA + ")(?=[\u0915-\u0939\u0958-\u095f])", r"\1 ", text)


def first_line(text: str) -> str:
    """The first non-empty line of a model output, without a leading "Words:" label."""
    for line in (text or "").splitlines():
        line = line.strip()
        if line.startswith("Words:"):
            line = line[len("Words:"):].strip()
        if line:
            return line
    return ""


def words(text: str):
    return normalise_words(text.split())


def load(path=DATA):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def matched_gold_indices(gold, pred):
    sm = difflib.SequenceMatcher(None, gold, pred, autojunk=False)
    idx = set()
    for b in sm.get_matching_blocks():
        idx.update(range(b.a, b.a + b.size))
    return idx


def score(rows, preds):
    tot = {"gold": 0, "pred": 0, "match": 0, "hidden": 0, "hidden_match": 0, "exact": 0, "items": 0,
           "missing": 0}
    per_item = []
    for r in rows:
        if r["role"] != "test":
            continue
        gold = normalise_words(r["gold_words"])
        visible = matched_gold_indices(gold, words(r["input"]))
        hidden = set(range(len(gold))) - visible
        if r["id"] not in preds:
            tot["missing"] += 1
        pred = words(first_line(preds.get(r["id"], "")))
        hit = matched_gold_indices(gold, pred)
        tot["items"] += 1
        tot["gold"] += len(gold)
        tot["pred"] += len(pred)
        tot["match"] += len(hit)
        tot["hidden"] += len(hidden)
        tot["hidden_match"] += len(hidden & hit)
        tot["exact"] += int(pred == gold)
        per_item.append({"id": r["id"], "exact": pred == gold, "matched": len(hit), "gold": len(gold),
                         "pred": len(pred)})
    p = tot["match"] / tot["pred"] if tot["pred"] else 0.0
    rc = tot["match"] / tot["gold"] if tot["gold"] else 0.0
    f1 = 2 * p * rc / (p + rc) if p + rc else 0.0
    summary = {
        "items": tot["items"], "missing_predictions": tot["missing"],
        "gold_words": tot["gold"], "hidden_words": tot["hidden"],
        "word_precision": round(p, 4), "word_recall": round(rc, 4), "word_f1": round(f1, 4),
        "hidden_word_recall": round(tot["hidden_match"] / tot["hidden"], 4) if tot["hidden"] else None,
        "exact_match": round(tot["exact"] / tot["items"], 4) if tot["items"] else 0.0,
    }
    return summary, per_item


def prompt_for(row, shots):
    parts = [INSTRUCTION, ""]
    for s in shots:
        parts += [f"Text: {s['input']}", f"Words: {' '.join(s['gold_words'])}", ""]
    parts += [f"Text: {row['input']}", "Words:"]
    return "\n".join(parts)


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # Devanagari output on Windows consoles and pipes
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prompts")
    s = sub.add_parser("score")
    s.add_argument("predictions")
    s.add_argument("--per-item", action="store_true")
    b = sub.add_parser("baseline")
    b.add_argument("--regex", action="store_true", help="split after every virama before a consonant")
    a = ap.parse_args()
    rows = load()
    if a.cmd == "prompts":
        shots = [r for r in rows if r["role"] == "shot"]
        for r in rows:
            if r["role"] == "test":
                print(json.dumps({"id": r["id"], "prompt": prompt_for(r, shots)}, ensure_ascii=False))
        return
    if a.cmd == "baseline":
        preds = {r["id"]: regex_split(r["input"]) if a.regex else r["input"] for r in rows}
        per = False
    else:
        preds = {}
        for n, line in enumerate(Path(a.predictions).read_text(encoding="utf-8").splitlines(), 1):
            if line.strip():
                o = json.loads(line)
                if not isinstance(o, dict) or "id" not in o:
                    sys.exit(f"{a.predictions}:{n}: each line needs an \"id\" (and an \"output\")")
                preds[o["id"]] = o.get("output") or ""
        per = a.per_item
    summary, items = score(rows, preds)
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    if per:
        for it in items:
            print(json.dumps(it, ensure_ascii=False))


if __name__ == "__main__":
    sys.exit(main())
