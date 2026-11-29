"""Finalize ke2_names_te_v1.csv after the reader review.

Usage: python3 -I finalize_names.py <names.csv> <review.csv> <out.csv>

Drops, in order:
  1. rows a reader marked "diff" (suspicious queue and random sample);
  2. the rest of the length-suspicious rows (ratio outside 0.6..2.6);
  3. "translated word" rows: the Latin has an English word (Temple, district, ...)
     and the Telugu has no spelling of that word (so it was translated, not spelled);
  4. "Mandal" in the Latin with no మండల in the Telugu.
Prints the count each rule drops and the sha256 of the output.
"""
import csv
import hashlib
import re
import sys

names, review, out = sys.argv[1:4]
rows = list(csv.DictReader(open(names, encoding="utf-8")))
rev = {r["source_id"]: r["verdict"] for r in csv.DictReader(open(review, encoding="utf-8"))}
# reader corrections confirmed in chat (28 Nov): Narsingi Mandal is a match, Chunchupalli Mandal is not
rev["Q65317105"] = "same"
rev["Q57148059"] = "diff"

# English word -> Telugu spellings of the same English word (loanwords). If the Latin has the
# English word but the Telugu has none of these, the Telugu used its own word: a translation.
LOAN = {
    "assembly": ["అసెంబ్లీ"], "constituency": ["కాన్స్టిట్యుయెన్సీ"], "temple": ["టెంపుల్"],
    "museum": ["మ్యూజియం"], "institute": ["ఇన్స్టిట్యూట్", "ఇన్‌స్టిట్యూట్"], "district": ["డిస్ట్రిక్ట్"],
    "accident": ["యాక్సిడెంట్"], "municipal": ["మున్సిపల్", "మునిసిపల్"], "government": ["గవర్నమెంట్"],
    "legislature": [], "building": ["బిల్డింగ్"], "hospital": ["హాస్పిటల్", "హాస్పిటల్"],
    "university": ["యూనివర్సిటీ", "యూనివర్శిటీ"], "college": ["కాలేజ్", "కాలేజీ"], "river": ["రివర్"],
    "lake": ["లేక్"], "fort": ["ఫోర్ట్"], "palace": ["ప్యాలెస్"], "airport": ["ఎయిర్పోర్ట్", "ఎయిర్‌పోర్ట్"],
    "bridge": ["బ్రిడ్జి", "బ్రిడ్జ్"], "railway": ["రైల్వే"], "church": ["చర్చి"], "mosque": ["మసీదు"],
}
WORD = re.compile(r"[A-Za-z]+")


def length_suspicious(r):
    ratio = len(r["name_latin"].replace(" ", "")) / max(1, len(r["name_te"].replace(" ", "")))
    return not 0.6 <= ratio <= 2.6


def translated(r):
    words = {w.lower() for w in WORD.findall(r["name_latin"])}
    for w in words & LOAN.keys():
        if not any(t in r["name_te"] for t in LOAN[w]):
            return w
    if "mandal" in words and "మండల" not in r["name_te"]:
        return "mandal"
    return None


kept, dropped = [], {"reader_diff": 0, "length_suspicious": 0, "translated_word": 0}
for r in rows:
    v = rev.get(r["source_id"])
    if v == "diff":
        dropped["reader_diff"] += 1
    elif v == "same":
        kept.append(r)
    elif length_suspicious(r):
        dropped["length_suspicious"] += 1
    elif translated(r):
        dropped["translated_word"] += 1
    else:
        kept.append(r)

with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(kept)
by_kind = {}
for r in kept:
    by_kind[r["kind"]] = by_kind.get(r["kind"], 0) + 1
print("input", len(rows), "kept", len(kept), by_kind, "dropped", dropped)
print("sha256", hashlib.sha256(open(out, "rb").read()).hexdigest(), out)
