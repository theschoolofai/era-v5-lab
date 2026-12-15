# KE2 R4 for Telugu: names with Telugu and Latin spellings (ke2_names_te_v1)

Data B, Lab 5. Owner: ANkumar-ai. Request: KE2 (Team 4) R4, names with Indic and Latin spellings, Telugu line.

**9,262 pairs (5,306 people, 3,903 places, 53 organisations).** Reader checks: 95 of 100 correct on a fresh random sample of the 29 Nov file (people 47/50, places 48/50); places 92% after the translated-word rule (first sample); Rajiv's spot check 16 of 20, with all 4 errors fixed. In this version, all 89 pairs of that second sample still in the file are ones the reader marked correct (89 of 89), and 77 of 78 for the first sample.

Personal data: the file holds only public names (of people and places) and their Wikidata Q-ids. No contact details, no dates, no other personal fields.

## What the file is

`ke2_names_te_v1.csv`, one row per pair, 8 columns:

| Column | Meaning |
|---|---|
| name_te | the name in Telugu script, NFC, single spaces, with the zero-width non-joiners and joiners (U+200C, U+200D) of the Wikidata item's own label |
| name_latin | the same name spelled in Latin script, single spaces |
| lang | `te` |
| kind | `person`, `place` or `org` |
| source | `wikidata` |
| source_id | Wikidata item (Q-id), so every row can be traced |
| licence | `CC0-1.0` (Wikidata) |
| wd_class | for place and org rows: the Wikidata class (P31 labels, `|`-joined) from `ke2_te_wd_place_p31.tsv`; empty for people |

sha256 `d0fc4ed9581cfb4816f1621cce69df98f1acd236ab853bdb2a5947099a64883a`

Every dropped row is in `ke2_names_te_v1_dropped.tsv` (raw line, Wikidata id, kind, reason; no names).

## How it was built

1. **Pull.** `ke2_names_te.py` (`ke2_names_te.ipynb` is the same code as a notebook) asks Wikidata for items with both a Telugu and an English label: people with Indian citizenship (P27 = Q668), and places inside Andhra Pradesh (Q1159) or Telangana (Q677037), 6,000 rows per query. It keeps a pair only if the Telugu label is Telugu script and the English label is Latin letters, strips a trailing "(...)" note, and removes duplicates.
   The pull of 28 Nov 2026 is kept as `ke2_names_te_raw_20261128.csv`, without the 69 rows of people in `CRIME` (below), so no file in the repo names them: 11,075 pairs, sha256 `aa74b5a89e9e689fe848c47d87c7083cd431b8d4b8efe0fbdbbf220952280cd4` (the full pull had 11,144, sha256 `048ca2f8…`). The finalize script drops those 69 Wikidata ids again, so a new pull gives the same result. Wikidata changes, so a new pull gets today's Wikidata; step 2 on the kept file reproduces this release exactly. The wall time of the 28 Nov pull was not recorded (the script prints it on each run).
2. **Finalize.** `ke2_names_te_finalize.py ke2_names_te_raw_20261128.csv ke2_names_te_review.csv ke2_te_wd_place_p31.tsv ke2_names_te_v1.csv ke2_te_wd_label_te.tsv`:
   - collapses inner runs of spaces (19 fields);
   - applies the Latin fixes from the #978 review (2 rows) and retags organisations as `org` (13 rows, most then dropped by the rule below);
   - drops 16 rows from the #978 reviews (wrong pairs, Wikipedia lists, apps, schemes, and 4 spelling slips found by Data B on 2 Dec), listed with a reason in the script;
   - drops the 163 rows the reader marked different in `ke2_names_te_review.csv`;
   - drops 788 rows where the Latin has an English word (Assembly, constituency, Temple, district, municipality, Urban, Rural, Old, Reservoir, Dam, Project, branch, market, agriculture, Wildlife Sanctuary, of, ...) that the Telugu does not spell out, which means it was translated. English words that the Telugu itself spells (రైల్వే స్టేషను = railway station, మోండా మార్కెటు = Monda Market) are kept. Widening the word list after the #978 review dropped 138 more rows than the first list (643).
   Count per new word, for the 138 extra drops (each row counted once, under the first new word it matched in alphabetical order; the script loops over the words sorted, so the drop log is the same on every run):

   | Group | Words (rows) | Rows |
   |---|---|---:|
   | Admin | municipality 19, urban 9, rural 6, corporation 4, village 4, city 3, state 3, secretariat 2, capital 1, region 1 | 52 |
   | Nature | sanctuary 17, national 6, hills 3, park 3, green 1 | 30 |
   | Water | reservoir 8, dam 7, irrigation 5, barrage 4, project 1 | 25 |
   | Other | of 8, central 5, power 4, plant 3, and 3, school 3, branch 2, agriculture 1, agro 1, academy 1 | 31 |

   Seventeen new words are never the first failing word: market, agricultural, old, department, commission, limited, wildlife, thermal, lift, scheme, industrial, masjid, tower, technology, police, office, post (each pair with them also spells them in Telugu, or a word earlier in the alphabet catches it).
   **Rule check:** the reader read a random 20 of the 138 extra drops (`random.Random(978).sample` over the 138 in the order of `ke2_names_te_raw_20261128.csv`, which reproduces the 20 exactly; marks in `ke2_names_te_rulecheck.csv`): all 20 are translations, so the wider rule removed no correct pair in the sample.
   - **compass words (1 Dec):** north, south, east, west, upper, lower join the word list (7 more rows; Shankar's 5 compass rows are among them).
   - **word alignment (1 Dec, 575 rows):** `ke2_te_align.py` ports #1013's check to Telugu: each Latin word must line up, in order, with a Telugu word by consonant skeleton; initials must match Telugu letter names (ఎం = M, ఎమ్మెస్ = M S); a word may match 2–3 joined words only at similarity 0.9, and never by gluing an initial onto a word. Telugu fixes: కృ = kri, ం written m at a word end (Puram, Palem), final -వు = -o/-u (రావు = Rao), zh = ళ (Azhagam), z = స (Hafeez). Word order counts: the reader read all 27 pairs whose words match only with the surname moved to the other end (Telugu writes it first: దగ్గుబాటి వెంకటేష్ = Venkatesh Daggubati) and ruled them out of sync, so they are dropped with the rest. Three of the 27 were also wrong names (Acharya Kuber Nath Rai, Rajashekhara Varman, Saraswathi Gora). The check also applies to reader "same" rows; 6 of them fail (an extra initial, initials against a full name, or a translated word such as Village or Temples) and are dropped.
     Tested on every reader mark (371 marks plus the 7 wrong pairs found on #978, 378 in all): it catches 180 of 190 pairs marked different, and 6 of 181 random-sample pairs marked "same" fail it (the 6 above). The 10 it misses differ only in vowels (Naganpalli, Choller, Kundakunda for కుందకుందాచార్యుడు), which a consonant skeleton cannot see. On a random 40 of the rows it drops (seed 2026), none was a correct pair. Results are identical over three separate runs.
   - **people with a crime, death, conviction, detention or militancy signal (69 rows):** `crime_or_victim` 17 (Rajiv's list on #978, 9 of them also in #1013's list; 5 from TSAI's check of 1 Dec; 1 murder victim from the 2 Dec screen); `violent_death` 17 and `convicted` 7 (TSAI, 2 Dec: Wikidata manner or cause of death homicide, murder or capital punishment, killed by, or a conviction, whatever else the person is known for; plus 1 person convicted by a colonial court, as the others); `suicide` 20 (12 from TSAI, 2 Dec; 9 from the 2 Dec screen, minus 1 counted as militant); `detained` 4 (held in a criminal case); `militant` 4 (Data B, 2 Dec: leaders of armed militant movements, the same rule as Q3501481 and #1086). The 2 Dec screen (`ke2_te_wd_fetch.ipynb`) read every kept person's manner and cause of death, killed by, conviction, charge, place of detention, occupation, party, membership, events and English description from Wikidata; deaths by illness or accident, death in battle, protest fasts and political detention under colonial rule or abroad are kept. Ids and reason only, in `CRIME` in the script; the reason is in the drop log on a new pull.
   - **place class (1 Dec):** the Wikidata class (P31) of every place and org item was fetched on 1 Dec 2026 into `ke2_te_wd_place_p31.tsv` (5,218 items, sha256 `3ee8e2767c25b0b0dde6bb7d186c679cc1d0ac69311299349dfef960145f1e57`; the fetch code is `ke2_te_wd_p31.ipynb`). Rows whose class is a structure are dropped as in #1013 (railway and metro stations, dams, barrages, museums, buildings, lighthouses, roads, bridges, statues, palaces, power stations; 211 rows), and so are religious buildings, as TSAI ruled on #969 (11 mosques, 9 temples, 1 gurdwara, 1 Masonic lodge, 1 cathedral that was already dropped as not a place; 23 rows, 234 structures in all), non-places such as events, schemes, lines, cuisine and post offices (29 rows: 27, plus a palace and an orphanage that passed only because their class "Heritage structures in Hyderabad" matched the word heritage, which is no longer a place word) and items with no class (8 rows). Universities, colleges, schools, hospitals, libraries, research institutes, agencies, clubs and companies are retagged `org` (52 rows; the 52nd is a club that had passed as a heritage place). Mandals, revenue divisions, districts, villages, towns, constituencies, forts, lakes, rivers, parks and protected areas stay `place` (the 3 forts are kept as places; #969 drops them).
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
- Zero-width non-joiner and joiner (U+200C, U+200D): the Wikidata query service returns Telugu labels without them, though the item's own label keeps them (Q5294837: మెక్‌గవ్రాన్). `ke2_te_wd_fetch.ipynb` fetched the item's own Telugu label for every kept id on 2 Dec 2026 (`ke2_te_wd_label_te.tsv`, kept ids only, sha256 `500dbb265e16829d057137e2548a3b8f02a51412292e0d3777595457bf0963f5`). The finalize script strips a trailing "(...)" note from that label with the pull's own rule, and takes its spelling where the two then differ only by U+200C or U+200D (594 rows). After that, 12 kept rows still differ from the item's label (Wikidata edits since 28 Nov) and keep the 28 Nov text, so the release stays the reviewed pull; no row differs only by a joiner.

## Commands

```
# 1. pull from Wikidata (needs internet; gets today's Wikidata)
python3 ke2_names_te.py --out ke2_names_te_raw.csv
# 1b. item labels (for ZWNJ) and the people screen: run ke2_te_wd_fetch.ipynb in Colab on ke2_names_te_v1.csv
#     (its person screen file is for the drop decisions only and is not kept in the repo)
# 2. finalize from the kept 28 Nov pull (reproduces this release)
python3 ke2_names_te_finalize.py ke2_names_te_raw_20261128.csv ke2_names_te_review.csv ke2_te_wd_place_p31.tsv ke2_names_te_v1.csv ke2_te_wd_label_te.tsv
# input 11075 kept 9262 {'person': 5306, 'place': 3903, 'org': 53}
# dropped {'reader_diff': 163, 'review_drop': 16, 'crime': 0, 'length_suspicious': 0, 'translated_word': 788, 'not_aligned': 575, 'place_class': 271}
# changed {'spaces': 19, 'latin_fix': 2, 'org': 13, 'org_by_class': 52, 'zwnj': 594}
# sha256 d0fc4ed9581cfb4816f1621cce69df98f1acd236ab853bdb2a5947099a64883a ke2_names_te_v1.csv
# ('crime': 0 because the kept raw pull already leaves those 69 rows out; on a new pull it drops them.)
```
