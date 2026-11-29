# KE2 R4 for Telugu: names with Telugu and Latin spellings (ke2_names_te_v1)

Data B, Lab 5. Owner: ANkumar-ai. Request: KE2 (Team 4) R4, names with Indic and Latin spellings, Telugu line.

**10,188 pairs (5,815 people, 4,372 places, 1 organisation).** Reader checks: 95 of 100 correct on a fresh random sample (people 47/50, places 48/50); places 92% after the translated-word rule (first sample); Rajiv's spot check 16 of 20, with all 4 errors fixed in this version.

Personal data: the file holds only public names (of people and places) and their Wikidata Q-ids. No contact details, no dates, no other personal fields.

## What the file is

`ke2_names_te_v1.csv`, one row per pair:

| Column | Meaning |
|---|---|
| name_te | the name in Telugu script, NFC, single spaces |
| name_latin | the same name spelled in Latin script, single spaces |
| lang | `te` |
| kind | `person`, `place` or `org` |
| source | `wikidata` |
| source_id | Wikidata item (Q-id), so every row can be traced |
| licence | `CC0-1.0` (Wikidata) |

sha256 `130728eaf283623a6e51ccd3b73bf9c7d34e9f607460f2344ab05ba8d07c325b`

## How it was built

1. **Pull.** `ke2_names_te.py` (`ke2_names_te.ipynb` is the same code as a notebook) asks Wikidata for items with both a Telugu and an English label: people with Indian citizenship (P27 = Q668), and places inside Andhra Pradesh (Q1159) or Telangana (Q677037), 6,000 rows per query. It keeps a pair only if the Telugu label is Telugu script and the English label is Latin letters, strips a trailing "(...)" note, and removes duplicates.
   The pull of 28 Nov 2026 is kept as `ke2_names_te_raw_20261128.csv`: 11,144 pairs, sha256 `048ca2f8caf765553a64f78cb301dac1e76502659bdca0a3e7e1bcf5c2d6e547`. Wikidata changes, so a new pull gets today's Wikidata; step 2 on the kept file reproduces this release exactly. The wall time of the 28 Nov pull was not recorded (the script prints it on each run).
2. **Finalize.** `ke2_names_te_finalize.py ke2_names_te_raw_20261128.csv ke2_names_te_review.csv ke2_names_te_v1.csv`:
   - collapses inner runs of spaces (19 fields);
   - applies the Latin fixes from the #978 review (2 rows) and retags organisations as `org` (13 rows, most then dropped by the rule below);
   - drops 12 rows from the #978 review (wrong pairs, Wikipedia lists, apps, schemes), listed with a reason in the script;
   - drops the 163 rows the reader marked different in `ke2_names_te_review.csv`;
   - drops 781 rows where the Latin has an English word (Assembly, constituency, Temple, district, municipality, Urban, Rural, Old, Reservoir, Dam, Project, branch, market, agriculture, Wildlife Sanctuary, of, ...) that the Telugu does not spell out, which means it was translated. English words that the Telugu itself spells (రైల్వే స్టేషను = railway station, మోండా మార్కెటు = Monda Market) are kept. Widening the word list after the #978 review dropped 138 more rows than the first list (643).
   Two reader verdicts were corrected in the script, not in the review CSV: Q65317105 (Narsingi Mandal) is "same", Q57148059 (Chunchupalli Mandal) is "different".

## Reader review

351 pairs read by a native Telugu reader (ANkumar-ai) in a one-pair-per-screen viewer; marks in `ke2_names_te_review.csv` (Q-ids and verdicts only):
- all 151 pairs whose Latin and Telugu lengths differ a lot (ratio outside 0.6 to 2.6): 144 different, 7 same;
- a random 100 from the rest (50 people, 50 places, seed 1);
- a second random 100 from the finished file (50 people, 50 places, seed 2, none seen before).

A pair is "same" when each word of the Latin spells the matching word of the Telugu. A full name against initials, an extra or missing word, a translated word ("Temple" for దేవాలయం), or a changed syllable ending is "different".

| Check | Sample | Correct |
|---|---:|---:|
| First random 100, people | 50 | 50 (100%) |
| First random 100, places, after the translated-word rule | 39 | 36 (92%) |
| Second random 100 (final file), people | 50 | 47 (94%) |
| Second random 100 (final file), places | 50 | 48 (96%) |
| Rajiv's spot check on #978 (20 rows not in the review) | 20 | 16 (80%); the 4 are fixed or dropped here |
| Data B pre-check on #978 (`random.Random(978)`, 50 rows; Claude-assisted, not a human read) | 50 | 45, plus 4 to check; all 5 are fixed or dropped here |

Every wrong pair found by these checks is fixed or dropped in this version. A second human reader for 50 pairs is still open (asked on #978).

## Limits

- Expect a few percent of small spelling slips that no rule catches (an extra "-am" or a wrong vowel, for example "Gudimalkapuram" for గుడిమల్కాపూర్).
- Places with an alternate English name pass when the lengths are similar ("Bhongir" for భువనగిరి).
- Latin spellings follow Wikidata's English labels, which are often the official English spelling (Secunderabad), not a phonetic transliteration.
- Aksharantar (CC BY 4.0) was not used; the notebook can add it as `kind=word` if KE2 wants general word pairs.
- R6 (misspellings) is not covered.

## Commands

```
# 1. pull from Wikidata (needs internet; gets today's Wikidata)
python3 ke2_names_te.py --out ke2_names_te_raw.csv
# 2. finalize from the kept 28 Nov pull (reproduces this release)
python3 ke2_names_te_finalize.py ke2_names_te_raw_20261128.csv ke2_names_te_review.csv ke2_names_te_v1.csv
# input 11144 kept 10188 {'person': 5815, 'place': 4372, 'org': 1}
# dropped {'reader_diff': 163, 'review_drop': 12, 'length_suspicious': 0, 'translated_word': 781}
# changed {'spaces': 19, 'latin_fix': 2, 'org': 13}
# sha256 130728eaf283623a6e51ccd3b73bf9c7d34e9f607460f2344ab05ba8d07c325b
```
