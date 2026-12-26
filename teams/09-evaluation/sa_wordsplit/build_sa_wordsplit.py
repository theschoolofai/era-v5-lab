#!/usr/bin/env python3
"""Build the Sanskrit word-splitting eval set (sa_wordsplit v0) from the source text.

Source: Taittiriya Samhita 4.5.3-4.5.11 (Sri Rudram, anuvakas 3-11) as printed in the word-divided
edition on Sanskrit Wikisource, page "तैत्तिरीयसंहिता(विस्वरः)/काण्डम् ४/प्रपाठकः ५", revision 398350
(21 Aug 2023), CC BY-SA 4.0. The file in source/ is that revision's text for 4.5.3-4.5.11, markup removed.

The edition writes word divisions: "नमस् ते", "धन्वाविभ्यश् च", "नमो ऽसिमद्भ्यो". The gold words are exactly
the edition's words. The model input is the same text written the ordinary way, with those words joined
by the rules in render() below, so the input looks like a normal Devanagari text ("नमस्ते", "धन्वाविभ्यश्च",
"नमोऽसिमद्भ्यो"). The task is to give the words back.

Run:
  python build_sa_wordsplit.py --write   # writes sa_wordsplit_v0.jsonl (deterministic)
  python build_sa_wordsplit.py --check   # rebuilds in memory and compares with the file
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "source" / "ts_4_5_3-11_sa_wikisource_rev398350.txt"
OUT = HERE / "sa_wordsplit_v0.jsonl"
SRC_SHA256 = "021377d3bc300829d676ae35e5719de0b2a658823c6f60f3863151ca30e49a35"
SOURCE_NOTE = "TS {ref}, sa.wikisource rev 398350, CC BY-SA 4.0 (see README)"

VIRAMA = "\u094d"
ANUSVARA = "\u0902"
AVAGRAHA = "\u093d"
# independent vowel -> vowel sign (after a consonant); अ has no sign
VOWEL_SIGN = {"अ": "", "आ": "ा", "इ": "ि", "ई": "ी", "उ": "ु", "ऊ": "ू", "ऋ": "ृ",
              "ए": "े", "ऐ": "ै", "ओ": "ो", "औ": "ौ"}
NAMAS = {"नमः", "नमो", "नम", "नमस्"}
MAX_WORDS = 16  # long chains (anuvakas 5-9 have no danda inside) are cut before a namas word;
#               a chain with no namas word to cut before stays whole (sa-ws-4.5.11-13, 23 words)
SHOT_IDS = ("sa-ws-4.5.3-07", "sa-ws-4.5.3-15")  # fixed few-shot examples, never scored


def is_consonant(ch: str) -> bool:
    return "\u0915" <= ch <= "\u0939" or ch in "\u0958\u0959\u095a\u095b\u095c\u095d\u095e\u095f\u0933"


def sentences(text: str):
    """Yield (anuvaka, [words]) per sentence, in source order."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("0नमः", "नमः")  # one stray digit in the edition (4.5.6); see README
    parts = re.split(r"(4\.5\.\d+ अनुवाक \d+ शतरुद्रीयहोमः)", text)
    anuvaka = None
    for part in parts:
        m = re.match(r"4\.5\.(\d+) अनुवाक", part)
        if m:
            anuvaka = f"4.5.{m.group(1)}"
            continue
        for sent in re.split(r"[।॥]", part):
            words = [w for w in sent.split() if not w.isdigit()]  # drop the edition's section numbers
            if words:
                yield anuvaka, words


def chunks(words):
    """Cut a long sentence into pieces of at most MAX_WORDS words, only before a namas word."""
    if len(words) <= MAX_WORDS:
        return [words]
    starts = [i for i, w in enumerate(words) if w in NAMAS and i > 0]
    out, cur = [], []
    for i, w in enumerate(words):
        if i in starts and len(cur) >= 1:
            # look ahead: close the chunk if the next namas group would overflow
            nxt = next((s for s in starts if s > i), len(words))
            if len(cur) + (nxt - i) > MAX_WORDS:
                out.append(cur)
                cur = []
        cur.append(w)
    out.append(cur)
    return out


def short_before_n(word: str) -> bool:
    """True if the न् at the end of word follows a short vowel (inherent a, i, u, r)."""
    prev = word[-3] if len(word) >= 3 else ""
    return prev in "\u093f\u0941\u0943" or is_consonant(prev)


def render(words):
    """Write the words the ordinary way. Returns the input string.

    Rules, applied between word k and word k+1:
      1. next word starts with avagraha (ऽ): no space ("नमो ऽसिमद्भ्यो" -> "नमोऽसिमद्भ्यो").
      2. word ends in म् and next starts with a consonant: म् -> anusvara, keep the space
         ("विश्वम् पुष्टम्" -> "विश्वं पुष्टं"), the usual printed form.
      3. word ends in a virama (any other consonant, or म् before a vowel): no space; a following
         independent vowel becomes its vowel sign ("नमस् ते" -> "नमस्ते", "शम् असद्" -> "शमसद्").
         3b. a final न् after a short vowel is doubled before a vowel ("अस्मिन् अनातुरम्" ->
         "अस्मिन्ननातुरम्"), the samhita rule; it occurs once in this text.
      4. otherwise: one space.
    """
    out = words[0]
    for nxt in words[1:]:
        if nxt.startswith(AVAGRAHA):
            out += nxt
        elif out.endswith("म" + VIRAMA) and is_consonant(nxt[0]):
            out = out[:-2] + ANUSVARA + " " + nxt  # the final म् becomes ं
        elif out.endswith(VIRAMA):
            if nxt[0] in VOWEL_SIGN and out.endswith("न" + VIRAMA) and short_before_n(out):
                out = out + "न" + VOWEL_SIGN[nxt[0]] + nxt[1:]  # rule 3b: अस्मिन् अनातुरम् -> अस्मिन्ननातुरम्
            elif nxt[0] in VOWEL_SIGN:
                out = out[:-1] + VOWEL_SIGN[nxt[0]] + nxt[1:]
            else:
                out += nxt
        else:
            out += " " + nxt
    return out


def build():
    src = SRC.read_text(encoding="utf-8").rstrip("\n")
    sha = hashlib.sha256(src.encode("utf-8")).hexdigest()
    if sha != SRC_SHA256:
        sys.exit(f"source sha256 {sha} != pinned {SRC_SHA256}")
    rows, count = [], {}
    for anuvaka, words in sentences(src):
        for piece in chunks(words):
            count[anuvaka] = count.get(anuvaka, 0) + 1
            rid = f"sa-ws-{anuvaka}-{count[anuvaka]:02d}"
            inp = render(piece)
            rows.append({
                "id": rid,
                "anuvaka": anuvaka,
                "input": inp,
                "gold_words": piece,
                "n_words": len(piece),
                "n_input_tokens": len(inp.split()),
                "role": "shot" if rid in SHOT_IDS else "test",
                "source": SOURCE_NOTE.format(ref=anuvaka),
            })
    return rows


def dumps(rows):
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true")
    g.add_argument("--check", action="store_true")
    a = ap.parse_args()
    text = dumps(build())
    if a.write:
        OUT.write_text(text, encoding="utf-8")
        print(f"wrote {OUT.name}: {text.count(chr(10))} rows")
    else:
        same = OUT.read_text(encoding="utf-8") == text
        print("check: file matches the build" if same else "check: FILE DIFFERS from the build")
        sys.exit(0 if same else 1)


if __name__ == "__main__":
    main()
