# KE2 R4 for Telugu: names with Telugu and Latin spellings (ke2_names_te_v1)

Data B, Lab 5. Owner: ANkumar-ai. Request: KE2 (Team 4) R4, names with Indic and Latin spellings, Telugu line.

## What the file is

`ke2_names_te_v1.csv`: 10,338 pairs (5,818 people, 4,520 places), one row per pair.

| Column | Meaning |
|---|---|
| name_te | the name in Telugu script, NFC |
| name_latin | the same name spelled in Latin script |
| lang | `te` |
| kind | `person` or `place` |
| source | `wikidata` |
| source_id | Wikidata item (Q-id), so every row can be traced |
| licence | `CC0-1.0` (Wikidata) |

sha256 `88674a4616d1f5681519117e54c610e29c9a7e34f30c5864c079e1f2a9f1f775`

Reader review in total: **351 pairs read by a native Telugu reader** (all 151 length-suspicious pairs, a random 100 from the rest, and a second random 100 from the final file).

## How it was built

1. `ke2_names_te.ipynb` (or `ke2_names_te.py`, the same code) asks Wikidata for items with both a Telugu and an English label:
   people with Indian citizenship (P27 = Q668), and places inside Andhra Pradesh (Q1159) or Telangana (Q677037), 6,000 rows per query.
   It keeps a pair only if the Telugu label is Telugu script and the English label is Latin letters, strips a trailing "(...)" note, and removes duplicates.
   Raw output: 11,144 pairs, sha256 `048ca2f8caf765553a64f78cb301dac1e76502659bdca0a3e7e1bcf5c2d6e547`. Run on 28 Nov 2026 (Wikidata changes, so a rerun can differ slightly).
2. A native Telugu reader (ANkumar-ai) reviewed three queues (check 2 is described under Quality) in a one-pair-per-screen viewer; marks are in `ke2_names_te_review.csv` (Q-ids and verdicts only):
   - all 151 pairs whose Latin and Telugu lengths differ a lot (ratio outside 0.6 to 2.6): 144 different, 7 same;
   - a fixed random sample of 50 people and 50 places from the rest (seed 1).
   A pair is "same" when each word of the Latin spells the matching word of the Telugu. A full name against initials, an extra or missing word, or an English translation ("Temple" for దేవాలయం) is "different".
3. `ke2_names_te_finalize.py` drops: the 163 rows the reader marked different, and 643 rows where the Latin has an English word (Assembly, constituency, Temple, district, municipal, Institute, ...) that the Telugu does not spell out, which means it was translated. English words that the Telugu itself spells (రైల్వే స్టేషను = railway station, రెవెన్యూ డివిజను = Revenue Division) are kept.

## Quality (reader sample)

| Kind | Sample | Correct pairs before the rules | After the translated-word rule |
|---|---:|---:|---:|
| person | 50 | 50 (100%) | 50 of 50 (100%) |
| place | 50 | 36 (72%) | 36 of 39 (92%) |

Check 2, on the final list: a second reader pass on 100 new pairs drawn at random from the finished file (50 people, 50 places, seed 2, none seen before): **95 of 100 correct** (people 47 of 50, places 48 of 50). The 5 wrong pairs are dropped too, and their Q-ids are in `ke2_names_te_review.csv` (queue `sample2`). The 3 people errors are a full name against initials or one extra middle name; the 2 place errors are one translated phrase ("Thermal Power Station") and one spelling slip.

So the final file is about 95% correct pairs by a reader check of 100 pairs it had never seen.

The rule removes 11 of the 14 wrong place pairs in the first sample. The 3 it cannot catch are small spelling slips ("Gudimalkapuram" for గుడిమల్కాపూర్, an extra "-am"), so expect about 8% of place pairs to carry such a slip. People pairs had no error in the first sample.

## Limits

- Places with an alternate English name pass when the lengths are similar, for example "Bhongir" for భువనగిరి, or an extra word ("Hyderabad Deccan railway station").
- Latin spellings follow Wikidata's English labels, which are often the official English spelling (Secunderabad), not a phonetic transliteration.
- Aksharantar (CC BY 4.0) was not used; the notebook can add it as `kind=word` if KE2 wants general word pairs.
- R6 (misspellings) is not covered.

## Commands

```
# 1. pull from Wikidata (Colab or local, needs internet; about a minute)
python3 ke2_names_te.py --out ke2_names_te_raw.csv
# 2. apply the reader review and the rules
python3 ke2_names_te_finalize.py ke2_names_te_raw.csv ke2_names_te_review.csv ke2_names_te_v1.csv
# input 11144 kept 10338 {'person': 5818, 'place': 4520}
# dropped {'reader_diff': 163, 'length_suspicious': 0, 'translated_word': 643}
```
