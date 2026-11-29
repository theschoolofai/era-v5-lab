# KE2 R4 and R6 for Hindi, Sanskrit and Marathi (ke2_names_hi_sa_mr_v1, ke2_misspell_hi_sa_mr_v1)

Data B, Lab 5. Reply to KE2's (Team 4) design task 00 request: R4 (names with Indic and Latin spellings) and R6 (misspellings), for hi, sa and mr. Telugu R4 is in `ke2_names_te_v1.md` (#978). R1/R5 are in `ke2_words_v1.md` (#923).

## How these were checked (read this first)

- **Model-prepared.** Both files were drafted and pre-checked by a model (Claude), using pattern rulings given by Rajiv (RajivSeelam), and then **spot-checked by Rajiv** on a random 60-row sample (20 per language: 8 names, 8 misspellings, 4 real-word pairs). Every row Rajiv fixed was corrected in the file.
- **Hindi:** reviewed by Rajiv (rulings + spot check, 20 of 20 ok after fixes).
- **Sanskrit:** reviewed by Rajiv as a medium-expert reader (rulings + spot check, 20 of 20 ok after fixes).
- **Marathi:** model-checked, partial review by Rajiv. **Still needs a Marathi reader** before anyone relies on it.
- Column `checked` (names) and `spot_checked` (misspellings) say which rows were in a checked sample.

## Files

| file | rows | sha256 |
|---|---:|---|
| `ke2_names_hi_sa_mr_v1.csv` | 16,301 | `997eb0152bdda5a2a082c0fdbee01c07b07b381561388309704328042d35916c` |
| `ke2_misspell_hi_sa_mr_v1.csv` | 492 | `809b8662bddb36e171199e5efc8b0d79d7ec4d85988c2f5e007e6bafcfbbc003` |

## R4 names: `ke2_names_hi_sa_mr_v1.csv`

Same layout as the Telugu file, plus two columns.

| Column | Meaning |
|---|---|
| name_deva | the name in Devanagari, NFC |
| name_latin | the same name in Latin script |
| lang | `hi`, `sa` or `mr` |
| kind | `person` or `place` |
| source | `wikidata` |
| source_id | Wikidata Q-id |
| licence | `CC0-1.0` (Wikidata) |
| form | `main` (the well-known form), `latin_variant` or `deva_variant` (an extra common spelling of the same item, same Q-id) |
| checked | `sample` = in the 60-row checked sample per language; `+spot` = also in Rajiv's spot check; `rule` = kept by the rules only |

| lang | main pairs | people | places | latin variants | deva variants |
|---|---:|---:|---:|---:|---:|
| hi | 7,376 | 5,725 | 1,651 | 44 | 2 |
| sa | 2,247 | 1,505 | 742 | 32 | 0 |
| mr | 6,579 | 5,807 | 772 | 20 | 1 |

How it was built (Wikidata Query Service, 29 Nov 2026; Wikidata changes, so a rerun can differ a little):

1. People: Indian citizens (P27 = Q668) with an English label and a hi / mr label; for sa, people with a Sanskrit Wikipedia article. Places: hi in the Hindi-belt states (UP, Bihar, MP, Rajasthan, Haryana, Uttarakhand, Jharkhand, Chhattisgarh, HP, Delhi); mr in Maharashtra; sa places with a Sanskrit Wikipedia article and coordinates in India.
2. Cleaning: strip a trailing "(...)", NFC, Devanagari label only Devanagari letters/marks/space/./-, Latin label only Latin letters/space/.'-; dedupe. Constituency labels cut to the place name; place rows dropped when the English has a generic word the Devanagari does not spell (district, temple, river, university, ...); sa places ending in a Sanskrit geographic word dropped.
3. Checked sample: 30 people + 30 places per language at random. Wrong pairs were corrected using the Wikidata description, or dropped (hi 7, sa 9, mr 2 dropped).
4. Dropped: pairs whose Latin and Devanagari lengths differ a lot (ratio outside 0.6 to 2.6) and were not checked: hi 163, sa 111, mr 145.
5. Last pass: place rows whose Latin still has an English word the Devanagari only translates (Sanctuary, Wildlife, Reservoir, Island, Institute, Taluka, ...) are dropped: hi 3, sa 2, mr 28 (same rule as the Telugu file).
6. English-variant rule (Rajiv): the main row keeps the well-known spelling; common variants (Deo/Dev, v/w, J/Y, sh/s, ee/i, oo/u, aa/a, final -a, th/t, dh/d) are extra rows.

Limits: Sanskrit labels often carry case endings or Sanskritised forms of modern names; Latin spellings follow Wikidata's English labels (often the official spelling, not a transliteration). Outside the checked samples, rows are rule-filtered only.

## R6 misspellings: `ke2_misspell_hi_sa_mr_v1.csv`

| Column | Meaning |
|---|---|
| wrong, right | the misspelt form and the standard form |
| lang | `hi`, `sa`, `mr` |
| kind | `misspelling`, or `real_word_confusion` when both forms are real words (for example पीता/पिता, केबल/केवल) |
| pattern | vowel_length, nukta, sibilant (श/ष/स), halant, ba_va, na_nna, ri |
| wrong_count, right_count | counts in FineWeb-2 public text (first 100k docs per language; same counts as #923) |
| source, licence | `fw2-public word counts (#923)`, `ODC-By-1.0` |
| spot_checked | `y` if in Rajiv's spot check |

| lang | misspelling | real_word_confusion |
|---|---:|---:|
| hi | 120 | 40 |
| sa | 128 | 32 |
| mr | 120 | 52 |

How it was built: `ke2_misspell.py` (rule-based edit candidates where the "right" form is much more frequent), 700 candidates per language, then filtered by Rajiv's pattern rulings:

- Pairs where both forms are accepted spellings of the same word are dropped (missing nukta in hi, ँ/ं in hi and sa, ॉ loanwords like बॉलिवुड/बॉलीवुड, tatsama final halant like महान्/जगत्).
- Kept: stray or wrongly added nukta (फ़िर, इलाज़), ई-for-इ in loanwords (मोबाईल), ब/व (जबाब), halant on a non-Sanskrit word (तहत्).
- Pairs of two different real words are kept but tagged `real_word_confusion`; sa valid inflection pairs (भवती/भवति) are tagged the same way.
- sa: standalone stem forms used as words (पत्नि, विष्णू, योगि) count as misspellings.
- mr: ण-for-न and final short -u/-i (चालु for चालू) are kept as misspellings (standard Marathi spelling); pairs where both are words (वाहणे/वाहने) are `real_word_confusion`; names that collide (वरूण) are dropped.
- At most 2 rows per "right" word and 36 per pattern, so no single slip dominates.

## Not covered

- Telugu R6, and bn/ta R4/R6.
- A Marathi reader pass on both mr lists.

## Reader fixes and limits (added after the TSAI review)

Names, in the 60-row checked sample per language (before the spot check):

| lang | ok as drafted | fixed | dropped |
|---|---:|---:|---:|
| hi | 42 | 11 | 7 |
| sa | 44 | 7 | 9 |
| mr | 53 | 5 | 2 |

Fixes were wrong or extra initials, a missing or extra middle name, a title or translated word, or an old/other place name; drops were different names, languages labelled as places, and translations.

Spot check by Rajiv (after the fixes above): hi 2 changes (a Devanagari variant added), sa 3 (one main Latin spelling changed to Jayasimha Varman; two Sanskrit pairs moved from real_word_confusion to misspelling), mr 2 (वरूण dropped as ambiguous; विणा moved to real_word_confusion).

The Marathi spot check covers 19 rows of the final files, not 20: one of its 20 rows (वरूण) was dropped from the list.

**Marathi rows have no Marathi reader yet. Do not use the `mr` rows of either file for training or scoring until a Marathi reader has checked them.**
