# KE2 R4 for Telugu: names with Telugu and Latin spellings (ke2_names_te_v1)

Data B, Lab 5. Owner: ANkumar-ai. Request: KE2 (Team 4) R4, names with Indic and Latin spellings, Telugu line.

**9,343 pairs (5,362 people, 3,929 places, 52 organisations).** Reader checks: 95 of 100 correct on a fresh random sample of the 29 Nov file (people 47/50, places 48/50); places 92% after the translated-word rule (first sample); Rajiv's spot check 16 of 20, with all 4 errors fixed. In this version, all 89 pairs of that second sample still in the file are ones the reader marked correct (89 of 89), and 77 of 78 for the first sample.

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
| wd_class | for place and org rows: the Wikidata class (P31 labels, `|`-joined) from `ke2_te_wd_place_p31.tsv`; empty for people |

sha256 `9f60cd13813f9865d259094cb71c7d7a5d1f74e4cea1e75d88efa02cd86ecacc`

Every dropped row is in `ke2_names_te_v1_dropped.tsv` (raw line, Wikidata id, kind, reason; no names).

## How it was built

1. **Pull.** `ke2_names_te.py` (`ke2_names_te.ipynb` is the same code as a notebook) asks Wikidata for items with both a Telugu and an English label: people with Indian citizenship (P27 = Q668), and places inside Andhra Pradesh (Q1159) or Telangana (Q677037), 6,000 rows per query. It keeps a pair only if the Telugu label is Telugu script and the English label is Latin letters, strips a trailing "(...)" note, and removes duplicates.
   The pull of 28 Nov 2026 is kept as `ke2_names_te_raw_20261128.csv`, without the 16 rows of people known mainly for a crime or as a crime victim (so no file in the repo names them): 11,128 pairs, sha256 `23d6b1b7f482ddfbb9e7dee025bbdbafd671514e12f49690db16eb105384e387` (the full pull had 11,144, sha256 `048ca2f8…`). The finalize script drops those 16 Wikidata ids again, so a new pull gives the same result. Wikidata changes, so a new pull gets today's Wikidata; step 2 on the kept file reproduces this release exactly. The wall time of the 28 Nov pull was not recorded (the script prints it on each run).
2. **Finalize.** `ke2_names_te_finalize.py ke2_names_te_raw_20261128.csv ke2_names_te_review.csv ke2_te_wd_place_p31.tsv ke2_names_te_v1.csv`:
   - collapses inner runs of spaces (19 fields);
   - applies the Latin fixes from the #978 review (2 rows) and retags organisations as `org` (13 rows, most then dropped by the rule below);
   - drops 12 rows from the #978 review (wrong pairs, Wikipedia lists, apps, schemes), listed with a reason in the script;
   - drops the 163 rows the reader marked different in `ke2_names_te_review.csv`;
   - drops 788 rows where the Latin has an English word (Assembly, constituency, Temple, district, municipality, Urban, Rural, Old, Reservoir, Dam, Project, branch, market, agriculture, Wildlife Sanctuary, of, ...) that the Telugu does not spell out, which means it was translated. English words that the Telugu itself spells (రైల్వే స్టేషను = railway station, మోండా మార్కెటు = Monda Market) are kept. Widening the word list after the #978 review dropped 138 more rows than the first list (643).
   Count per new word, for the 138 extra drops (each row counted once, under the first new word it matched):

   | Group | Words (rows) | Rows |
   |---|---|---:|
   | Admin | municipality 19, urban 9, state 7, rural 6, corporation 4, village 4, city 3, capital 1, region 1, secretariat 1, department 1, old 1 | 57 |
   | Nature | sanctuary 17, national 6, hills 3, park 3, green 1 | 30 |
   | Water | reservoir 8, dam 7, barrage 4, project 3, irrigation 1 | 23 |
   | Other | of 8, power 6, central 3, scheme 3, branch 2, school 2, and 1, agriculture 1, agro 1, academy 1 | 28 |

   Ten new words drop nothing: market, agricultural, commission, thermal, masjid, tower, technology, police, office, post (each pair with them also spells them in Telugu, or a word earlier in the list catches it).
   **Rule check:** the reader read a random 20 of the 138 extra drops (`random.Random(978).sample` over the 138 in the order of `ke2_names_te_raw_20261128.csv`, which reproduces the 20 exactly; marks in `ke2_names_te_rulecheck.csv`): all 20 are translations, so the wider rule removed no correct pair in the sample.
   - **compass words (1 Dec):** north, south, east, west, upper, lower join the word list (7 more rows; Shankar's 5 compass rows are among them).
   - **word alignment (1 Dec, 575 rows):** `ke2_te_align.py` ports #1013's check to Telugu: each Latin word must line up, in order, with a Telugu word by consonant skeleton; initials must match Telugu letter names (ఎం = M, ఎమ్మెస్ = M S); a word may match 2–3 joined words only at similarity 0.9, and never by gluing an initial onto a word. Telugu fixes: కృ = kri, ం written m at a word end (Puram, Palem), final -వు = -o/-u (రావు = Rao), zh = ళ (Azhagam), z = స (Hafeez). Word order counts: the reader read all 27 pairs whose words match only with the surname moved to the other end (Telugu writes it first: దగ్గుబాటి వెంకటేష్ = Venkatesh Daggubati) and ruled them out of sync, so they are dropped with the rest. Three of the 27 were also wrong names (Acharya Kuber Nath Rai, Rajashekhara Varman, Saraswathi Gora). The check also applies to reader "same" rows; 6 of them fail (an extra initial, initials against a full name, or a translated word such as Village or Temples) and are dropped.
     Tested on every reader mark (371 marks plus the 7 wrong pairs found on #978, 378 in all): it catches 180 of 190 pairs marked different, and 6 of 181 random-sample pairs marked "same" fail it (the 6 above). The 10 it misses differ only in vowels (Naganpalli, Choller, Kundakunda for కుందకుందాచార్యుడు), which a consonant skeleton cannot see. On a random 40 of the rows it drops (seed 2026), none was a correct pair. Results are identical over three separate runs.
   - **people known mainly for a crime or as a crime victim (1 Dec, 16 rows):** 11 from Rajiv's list on #978 (9 of them also in #1013's list), and 5 of the 26 person ids that TSAI's Wikidata check on #978 flagged for a homicide or conviction signal; each of the 26 was checked by hand, and the other 21 are known for their work (politics, the army, the freedom movement, the arts), not for a crime, so they stay. Ids only, in `CRIME` in the script.
   - **place class (1 Dec):** the Wikidata class (P31) of every place and org item was fetched on 1 Dec 2026 into `ke2_te_wd_place_p31.tsv` (5,218 items, sha256 `3ee8e2767c25b0b0dde6bb7d186c679cc1d0ac69311299349dfef960145f1e57`; the fetch code is `ke2_te_wd_p31.ipynb`). Rows whose class is a structure are dropped as in #1013 (railway and metro stations, dams, barrages, museums, buildings, lighthouses, roads, bridges, statues, palaces, power stations; 211 rows), and so are non-places such as events, schemes, lines, cuisine and post offices (28 rows) and items with no class (8 rows). Universities, colleges, schools, hospitals, libraries, research institutes, agencies and companies are retagged `org` (51 rows). Mandals, revenue divisions, districts, villages, towns, constituencies, temples, mosques, forts, lakes, rivers, parks and protected areas stay `place`.
   Two reader verdicts were corrected in the script, not in the review CSV: Q65317105 (Narsingi Mandal) is "same", Q57148059 (Chunchupalli Mandal) is "different".

## Reader review

397 pairs read by a native Telugu reader (ANkumar-ai) in a one-pair-per-screen viewer: the 350 below, the 27 moved-surname pairs above, with marks in `ke2_names_te_review.csv` (Q-ids and verdicts only), and the 20 rule drops above, in `ke2_names_te_rulecheck.csv`:
- all 151 pairs whose Latin and Telugu lengths differ a lot (ratio outside 0.6 to 2.6): 144 different, 7 same;
- a random 100 from the rest (50 people, 50 places, seed 1; one person marked same was later removed from the review file and the release as a crime victim, so 99 are listed);
- a second random 100 from the finished file (50 people, 50 places, seed 2, none seen before).

A pair is "same" when each word of the Latin spells the matching word of the Telugu. A full name against initials, an extra or missing word, a translated word ("Temple" for దేవాలయం), or a changed syllable ending is "different".

| Check | Sample | Correct |
|---|---:|---:|
| First random 100, people | 49 | 49 (100%) |
| First random 100, places, after the translated-word rule | 39 | 36 (92%) |
| Second random 100 (final file), people | 50 | 47 (94%) |
| Second random 100 (final file), places | 50 | 48 (96%) |
| Rajiv's spot check on #978 (20 rows not in the review) | 20 | 16 (80%); the 4 are fixed or dropped here |
| Data B pre-check on #978 (`random.Random(978)`, 50 rows; Claude-assisted, not a human read) | 50 | 45, plus 4 to check; all 5 are fixed or dropped here |

Accuracy by length of the Telugu name, over the two random samples (199 pairs; the 151 suspicious pairs are left out because they were picked for looking wrong):

| Telugu name | Correct |
|---|---:|
| 1 word | 67 of 70 (96%) |
| 2 words | 82 of 88 (93%) |
| 3 or more words | 31 of 41 (76%) |

Errors grow with the number of words (initials, a dropped part, a translated word). These marks were made before the wider translated-word rule, which removed many of the long translated names, so the final file is likely better than 76% on long names. A user who wants the cleanest subset can keep names of one or two Telugu words.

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
python3 ke2_names_te_finalize.py ke2_names_te_raw_20261128.csv ke2_names_te_review.csv ke2_te_wd_place_p31.tsv ke2_names_te_v1.csv
# input 11128 kept 9343 {'person': 5362, 'place': 3929, 'org': 52}
# dropped {'reader_diff': 163, 'review_drop': 12, 'crime': 0, 'length_suspicious': 0, 'translated_word': 788, 'not_aligned': 575, 'place_class': 247}
# changed {'spaces': 19, 'latin_fix': 2, 'org': 13, 'org_by_class': 51}
# sha256 9f60cd13813f9865d259094cb71c7d7a5d1f74e4cea1e75d88efa02cd86ecacc ke2_names_te_v1.csv
# ('crime': 0 because the kept raw pull already leaves those 16 rows out; on a new pull it drops them.)
```
