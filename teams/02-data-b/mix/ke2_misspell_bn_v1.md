# KE2 data request R6, Bengali: misspellings as wrong/right pairs

Data B's reply to KE2's (Team 4) Lab 5 request (design task 00), item R6, for Bengali. File: `ke2_misspell_bn_v1.csv`.
Same columns as Rajiv's #1013 (`ke2_misspell_hi_sa_mr_v1.csv`: hi, sa, mr), in the same order, so the files concatenate. R4
(names) for Bengali is #969 (`ke2_names_bn_v1`). **Merge order: after #969**, whose `bn_word_sheets.py` mined the candidates
(Source, below).

## How these were checked (read this first)

- **Model-prepared.** The candidate pairs were mined by a script (Source, below); a model (Claude) then proposed a mark for each pair: it judged whether `wrong` is a
  misspelling of `right` under Bangla Academy standard spelling (প্রমিত বানান: ি/ী and ু/ূ for tatsama and non-tatsama
  words and loanwords, the -ইন্ stem to ী, ণত্ব/ষত্ব, ণ never in loanwords or verb endings, য়/য, ড়/র, ঁ), after reading
  up to 4 random hits of each `wrong` form in the two packs (up to 12 for a few forms with many look-alikes).
- **Reader-checked, 30 rows.** On 29 Nov 2026 Sourav Dhar (Bengali reader) read 30 of the 350 rows, the 13
  low-confidence rows and 17 random rows, and accepted every proposed mark. He also accepted four group rulings, below. On 30 Nov, after the recheck below, he
  ruled one of the 30 (p102 শে / সে) `drop`.
- **The other 320 rows are model-proposed, not reader-checked.** Of the 208 rows in the file, 15 are reader-checked
  (`spot_checked` = `y`) and 193 are not. One reader, not a linguist; no second reader.
- Not an Academy ruling: where the Academy's list was not known to us (পুলিস), the row is left out.

## Files

| file | rows | sha256 |
|---|---:|---|
| `ke2_misspell_bn_v1.csv` | 208 | `aab167ea3c1e03e6bd6235f2de69f6f7d09439c23da5a9d979e79c86c0a0e89b` |
| `ke2_misspell_bn_marks_v1.csv` (input: the 350 candidates with their marks) | 350 | `7a880c94f3abc1493acd4cfe4a3ef2dac6bb825df910ba986f76de77d339f354` |
| `ke2_misspell_bn.py` (build), `test_ke2_misspell_bn.py` (tests) | | |

208 rows, 32,857 bytes, UTF-8, NFC, `\n` line ends.

| Column | Meaning |
|---|---|
| `wrong`, `right` | the misspelt form and the standard form |
| `lang` | `bn` |
| `kind` | `misspelling`, or `real_word_confusion` when `wrong` is itself a real word (দীন "poor" / দিন "day", কড়া / করা, যাঁর / যার) |
| `pattern` | `vowel_length` (ি ী, ু ূ), `sibilant` (শ ষ স), `na_nna` (ন ণ), `ja_ya` (জ য), `ra_rra` (র ড়), `chandrabindu` (ঁ). The first three are #1013's names; `ja_ya`, `ra_rra`, `chandrabindu` are new for Bengali |
| `wrong_count`, `right_count` | whole-word occurrences in the train text of the two bn packs together (see Source) |
| `source`, `licence` | `bn packs of sample v0 word counts (ind-bn-fw2 + ind-bn-sangraha-v)`, `ODC-By-1.0 AND CC-BY-4.0` (SPDX style, one id per pack) |
| `spot_checked` | `y` if the Bengali reader read this row (15 rows), else blank (as in #1013) |

The `wrong_count` and `right_count` are combined over both packs: the file does not say in which pack a form occurs.

## Counts

Per kind and pattern, before and after #1013's caps. The caps (at most 2 rows per `right` word, at most 36 per pattern)
count both kinds together, as Shankar counted them on #1013:

| pattern | misspellings marked | real-word marked | in the file: misspelling | in the file: real_word_confusion | in the file: all |
|---|---:|---:|---:|---:|---:|
| vowel_length | 88 | 5 | 35 | 1 | 36 |
| na_nna | 43 | 6 | 36 | 0 | 36 |
| sibilant | 34 | 10 | 34 | 2 | 36 |
| ja_ya | 31 | 8 | 31 | 5 | 36 |
| ra_rra | 17 | 27 | 17 | 19 | 36 |
| chandrabindu | 20 | 8 | 20 | 8 | 28 |
| **all** | **233** | **64** | **173** | **35** | **208** |

The other 53 of the 350 candidates are left out by their mark: 12 `unsure` (they need a reader; all 12 were among the 30 the
reader read, and he left them unsure) and 41 `drop` (not a misspelling of `right`: fragments of split words, a wrong target
word, OCR look-alikes, encoding artefacts, accepted name variants, and the 16 rows re-marked after the recheck, below).

The caps cut 89 of the 297 accepted rows (60 misspellings, 29 real-word). When a cap must choose, a reader-checked row
stays first, then a misspelling before a real-word confusion, then a row of a pattern with fewer candidates, then the more
frequent `wrong` form, then the id (`apply_caps` in `ke2_misspell_bn.py`). So the caps cost real-word rows first: in
`na_nna` the 36 slots all go to misspellings, and the real-word rows that remain are the reader-checked ones and those in
patterns the cap leaves room in.

Reader-checked rows: 30 read, **15 in the file** (13 `misspelling`, 2 `real_word_confusion`). The other 15 are left out by
their mark, not by the caps: the 12 `unsure` rows (p031 p076 p091 p108 p138 p228 p239 p244 p246 p247 p261 p316) and three
`drop` rows (p332 খানঁ, p342 তাঁঁদের, and p102 শে, which the reader ruled `drop` on 30 Nov after the recheck). The 15 in
the file: p011 p013 p023 p027 p041 p075 p082 p083 p126 p156 p161 p198 p207 p222 p257.

## Changes after the recheck

An independent recheck of the first version of this file (254 rows) led to these changes:

- **Eleven rows re-marked `drop`** (they were real-word confusions; none of the 30 the reader read): p329 দেশঁ (name:
  Deschamps), p347 চাঁন (name: a given name), p213 জারা (name: Zara), p262 কড়িয়া (place: a village), p204 হাযার
  (transliteration: Hajar, ruling 2), p037 পারী (place: Paris), p248 জাহা (Urdu: jahān), p206 আয (Arabic: the article,
  ruling 2), p348 স্ত্রীঁ and p101 শময় (mantra: syllables of a mantra, not a slip), p018 লিগের / লীগের (backwards: one
  word in two spellings, and লিগ is the Academy's loanword form, so the pair runs the wrong way). The `category` of
  these rows in the marks file now holds that one word.
- **Five more rows `drop` after the reader's ruling on 30 Nov** (they were the rows left open by the recheck):
  p328 টিঁ and p290 ঘড় (onomatopoeia), p344 ইঁ (fragment, like the dropped এঁ), p102 শে (fragment: the date suffix written
  apart; reader ruled `drop` on 30 Nov after the recheck, although he had read it on 29 Nov as a real-word pair), p200 জে
  (name: the initial J).
- **Caps now count both kinds together** (before: each kind on its own), and **a misspelling wins a cap over a real-word
  confusion** (after the reader-read rows). Together with the 16 re-marked rows, 254 rows became 208.
- **Column `reader_checked` is now `spot_checked`** with `y` or blank, #1013's name, in #1013's position.
- **Licence** is `ODC-By-1.0 AND CC-BY-4.0` (before: two ids with the pack names in brackets).

## Source

- **Text.** The train text of two packs of sample v0, the same raw parts that #923 (R1) and #969 (R4) use:
  `ind-bn-fw2` (FineWeb-2 Bengali, 11,205 documents, part sha256 `fda2605f…`) and `ind-bn-sangraha-v`
  (Sangraha verified, 10,328 documents, sha256 `84a59d86…`), 21,533 documents, 7,671,191 Bengali word tokens, 352,131
  distinct words. Both parts are listed with these hashes and row counts in the sample-v0 manifest (sha256 `7fd647c8…`,
  as recorded in `teams/01-data-a/ke2/results/r1/r1_summary.json`). The text is the raw train split, before cleaning.
- **Only word forms and counts** left the packs: no document, sentence or doc id is in the file or in the marks file.
- **How candidates were mined** (`bn_word_sheets.py` as in #969, branch `g2-ke2-names-bn-sourav-dhar` at commit
  `f60fdc96`, file sha256 `629763be1b6c987014a06ee4d9356a554ef67eda4bb227eefd760d70f35ef575`; the file is not copied here): the text is put in NFC, split on whitespace, Unicode
  punctuation and symbols (ZWJ and ZWNJ stay in a word), and a word is kept only if every letter is in the Bengali
  block. For each word `W` seen at least 30 times, every form `V` that differs from `W` by **one** edit of a common
  Bengali confusion is looked up: ি↔ী, ু↔ূ, শ/ষ/স among themselves, ন↔ণ, জ↔য, র↔ড়, and a ঁ added or dropped. `V`
  counts as a candidate if it occurs at least once and at most a tenth as often as `W`. The 50 most frequent `W` per
  rule give 350 pairs (`bn_misspell_candidates.csv`, sha256 `3c668875…`). The run was repeated on 29 Nov 2026 from the two
  parts: it gives the same 350 rows byte for byte.

## Method

1. **Model-proposed marks** for the 350 pairs: `good` (`wrong` is not a valid standard word and is a plausible slip for
   `right`), `bad` (`wrong` is a real word, or the pair is not a misspelling of `right`), `unsure` (a reader is needed),
   with a category and a confidence. `good` becomes `kind = misspelling`; `bad` where `wrong` is a real word becomes
   `real_word_confusion`; the other `bad` rows are `drop`; `unsure` is `needs_reader`. The marks file keeps the marks,
   category and confidence of every row; the model's free-text reason per row is not part of it (it quoted hits from the
   packs).
2. **Reader check, 29 Nov 2026**: the 13 low-confidence rows plus 17 rows drawn at random from the other 337
   (`random.Random(20261129).sample(ids_of_the_non-low_rows_in_file_order, 17)`). The reader accepted every proposed mark (29 Nov; see "Changes after the recheck" for p102).
3. **Four group rulings**, accepted as proposed:
   1. **Old spellings that are no longer standard count as misspellings** (17 rows: একটী, এটী, টী, বিষয়টী, দুটী,
      কয়েকটী, তৈরী, কোটী, বিক্রী, সুরু, পাণ, জত, হাঁসপাতালে, কায, কাযে, কাযের, কাযেই; p000 p004 p016 p021 p024 p040 p005
      p013 p038 p105 p191 p234 p330 p202 p220 p224 p249). The Academy no longer lists them; they come from old books, not
      careless typing. If KE2 wants only careless slips, drop these (16 of the 17 are in the file; p021 বিষয়টী is cut by a cap).
   2. **Islamic transliterations stay `unsure` and are left out**: আবূ, আবূল, হাযির, কাযী, নযর. The ূ for Arabic ū and the
      য for ض/ظ are deliberate conventions, not slips, and not Academy standard.
   3. **Names**: established spellings (সেখ, খাঁন) are not misspellings (left out); clear name typos are (আওয়ামি, চৌধূরী,
      আব্দূল, হোসেণ). চৌধুরি stays `unsure` (left out).
   4. **পুলিস / পুলিসের stay `unsure` and are left out.** A long-standing spelling; we could not confirm what the Academy
      lists.
4. **Real-word confusions are tagged `real_word_confusion`** and kept as a separate block, as in #1013 (35 rows in the file).
   The largest group is the ড়/র pairs (কড়া / করা, বর / বড়); the honorific pairs যাঁর / যার, এঁর / এর, তাঁহা / তাহা are here too.
5. **Caps** of #1013 (above), over both kinds together. Text is **NFC** only, never NFKC. য় ড় ঢ় are stored as the base letter plus U+09BC, which is
   the NFC form (U+09DC, U+09DD and U+09DF are composition exclusions). No pair differs only by Unicode composition, and
   the four encoding artefacts of the candidates (ঁ before the vowel sign, a doubled ঁ) are `drop`.

## Licences

Both packs come from the shared licence table (`teams/10-post-training/licences/licence_table.md`, Stage 0), as copied
into `teams/01-data-a/shards/pack_table.json`:

| pack | source | licence in the table | decision in the table |
|---|---|---|---|
| `ind-bn-fw2` | `HuggingFaceFW/fineweb-2` | ODC-By v1.0 (commercial use permitted with attribution) | TSAI reserves |
| `ind-bn-sangraha-v` | `ai4bharat/sangraha` | CC-BY-4.0 (commercial use permitted with attribution) | TSAI reserves |

**What this means for the file (our reading, not a legal opinion).** The file holds single word forms, a pattern name
and two counts; it holds no sentence, document or doc id. Both licences allow commercial use with attribution, so
we attribute both packs in the `source` and `licence` columns and in this note (FineWeb-2 by Hugging Face, Sangraha
by AI4Bharat); a user of the file passes that attribution on. Because counts are summed over both packs, one row can
rest on either, so the column names both (`AND`). The decision column of the table says "TSAI reserves": the use of
the packs is TSAI's to decide, and so is any change to the two licence strings here. #1013 labels its fw2-based list
`ODC-By-1.0` in the same way.

## Mining problems, and fixes for a second run

The 350 candidates are mixed in quality (233 `misspelling`, 64 `real_word_confusion`, 41 `drop`, 12 `unsure`; the first marking had 80 real-word and 25 drop).

1. **Two rules give mostly non-misspellings.** ড় (`ra_rra`): 32 of 50 `bad`, most ড় forms are real words. ঁ
   (`chandrabindu`): 29 of 50 `bad`: honorific pairs, ওঁ, বাঁ "left", fragments and encoding artefacts.
2. **Wrong target (10 rows).** The rarer form is a slip for another word: নিযে is নিয়ে with the nukta dropped (the
   ja/ya rule cannot see য vs য়), ষে is OCR for যে, and a misplaced ঁ of the honorific (তারঁ, তাদেঁর, যারঁ, খানঁ).
3. **Fragments of split words (9 rows)**: নী, দূ, ণা, ড়, ড়ে, এঁ, তাঁ, যাঁ, কঁ come from words split by stray spaces;
   ranking by the count of `right` pushes one-akshara forms to the top.
4. **Old books and OCR in Sangraha** give the archaic -টী and কায spellings, OCR look-alikes (ষ/য, ত/চ, য/ঘ), legacy
   ঁ ordering and a stray ঁ (p311 পরঁ).
5. **Thin evidence.** 64 of the 208 rows have `wrong_count` = 1 (all misspellings); a few forms sit in very few
   documents (খূবই 3 uses in 1 document). Treat `wrong_count` as a weak signal.
6. **Names and loans** (জে, জেন, জারা, পারী, হাযার, দেশঁ, চাঁন) are names or loanwords, not slips; the recheck found that
   some of them had been tagged `real_word_confusion` and moved them to `drop`.

Fixes: minimum `wrong_count` of 2 and 2 documents; drop one-akshara `wrong` forms; normalise য to য় before the ja/ya
rule; skip honorific ঁ pairs; tag `real_word_confusion` automatically when `wrong` is a frequent word or is in a word
list.

## Personal data

The file holds word forms and counts only. No row is the name of a private person, and no row is a rare full name. Three
rows are name spellings of a common kind: two surnames or given names (চৌধূরী, হোসেণ) and a party's name (আওয়ামি). The rows
that were names or foreign forms (দেশঁ, চাঁন, জারা, কড়িয়া, পারী, হাযার, জাহা, আয) were re-marked `drop` after the recheck
and are not in the file; the established name spellings সেখ and খাঁন were already left out. The model's per-row
reasons, which quoted some hits from the packs, are not in the file or in the marks file.

## R4 names

R4 (names with Bengali and Latin spellings) is #969 (`ke2_names_bn_v1`), not this file.

## Rebuild

```bash
cd teams/02-data-b/mix
python ke2_misspell_bn.py --marks ke2_misspell_bn_marks_v1.csv --out ke2_misspell_bn_v1.csv
python -m unittest test_ke2_misspell_bn      # no network, no packs needed
```

The build reads only the marks file and writes the CSV byte for byte (the last line printed is a JSON summary with the
row count and the sha256 above). The marks file is the proposals file of 29 Nov 2026 (sha256 `240c9a98…`) without its
free-text `reason` column, and with the 16 rows of "Changes after the recheck" re-marked. To redo the mining from the packs (about 10 seconds), run `bn_word_sheets.py` of #969 on the two
raw parts: `python -I bn_word_sheets.py --parts <raw>/train/ind-bn-fw2/part-00000.parquet
<raw>/train/ind-bn-sangraha-v/part-00000.parquet --config ../audit/lang_label_config.json --stopwords <out>/sw.csv
--misspell <out>/ms.csv`; the marks then have to be redone for any new candidate.

## Not covered

- Rows outside the 30 were not read by a Bengali reader. A second reader would help most for the `na_nna` and `ja_ya`
  rows with a `wrong_count` of 1, and for the 17 old-spelling rows if KE2 wants careless slips only.
- Whether the Academy accepts পুলিস, and the Islamic transliterations, are open.
