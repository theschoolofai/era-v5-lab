# KE2 data request to Team 1 (Data A) and Team 2 (Data B): spelling, new words, rare words

From: Team 4 (KE2), Capstone Lab 5, design task 00. Sent: Sat 28 Nov 2026.
Reply wanted by: **Mon 30 Nov, 18:00 IST** (what you can give, size, licence, when), so the plan can name its data.
Files wanted by: Tue 1 Dec, 18:00 IST, or tell us what is not possible.

## Why we ask

The output head is KE2's KAS head: every unit's input row and output score are built from its bytes. So a unit
that never appeared in training still has a row and a score. TSAI's 21 Nov head decision gives the two headline
results on the 49M model: 97% of newly added words land in the top 10 with no retraining, and after a short
spelling fine-tune the KAS model spells 79% of unseen words correctly against 32% for a dense head. (Our re-runs
of these tests are in the private KE2 repository, `results/s05-s08-job/`.)

These tests used English web text and GPT-2 units. For Lab 5 we have to test spelling, new words, rare words,
code identifiers and names on our own data and tokenizer. We need the data teams for two things only you have:
the corpus counts (which words are rare or unseen in the training shards) and held-out text with verified
language labels.

## What we ask for

| # | Item | From | Size | Format |
|---|---|---|---|---|
| R1 | **Word frequency table** of the training shards (or the 38 sample packs if the shards are not ready): word, count, language, lane. Word = maximal run of letters/marks/digits/underscore between spaces or punctuation; tell us your rule. | T1 (English, code, math, science), T2 (Indic, code-adjacent) | one CSV per language/lane; drop words with count < 2 if too big | CSV: `word,count,lang,lane` |
| R2 | **Held-out text** that is not in any training shard: a fixed-seed slice per lane (the validation shards are fine), with the verified language label per document | T1, T2 | 5-20 MB per lane | `docs.parquet` (`doc_id, pack_id, text`) + `lang_verified` |
| R3 | **Code with identifiers**: held-out Python, JS/TS and C++ files (snake_case, camelCase, names like `x_velocity`) | T1 | 10-20 MB per language | `docs.parquet` |
| R4 | **Names**: people, places, organisations with Indic and Latin spellings (for example Wikidata labels, CC0, or transliteration pairs such as Aksharantar, CC BY 4.0) | T2 (Indic), T1 (English) | 10k-100k names per language | CSV: `name,lang,script,type,source,licence` |
| R5 | **Rare and long Indic words**: per language, words with count 1-10 in R1, plus Sanskrit compounds; we use them to test units longer than 32 bytes | T2 | 1k-10k words per language | from R1, or CSV `word,count,lang` |
| R6 | **Misspellings** (optional): typo and correction pairs with a licence that allows training, if you know a source | T1, T2 | any | CSV `wrong,right,lang,source,licence` |

R1 and R2 matter most. If you can give only one item, give R1.

## What we do with it

- Pick test words: unseen in training (count 0 in R1), rare (1-10), and new units longer than 32 bytes.
- Measure, on the held-out text (R2/R3), the share of positions whose unit never appeared in training, per lane.
- Run the KE2 tests (new unit from bytes with 0/2/10 examples, spelling after a fine-tune, KAS vs dense) on
  identifiers (R3), names (R4) and Indic words (R5), not only English web words.
- No training data is copied out of the shards; test lists are word lists with counts.

## Licences and checks

- Licence rule (brief, source priority rule 1): NC, ND and unstated licences are allowed; please keep the licence
  column.
- Please run R2/R3 through the same F2 benchmark check as the shards, so a test list cannot leak a benchmark.
- Where to put the files: your team folder in the lab repo (a PR) or the shared sample store; tell us the path.

Contact: Team 4 group (G4) or the CAP channel. Questions and the answers go into this file's PR.

## Answers (as of 2 Dec)

| # | Answer | Where | Used |
|---|---|---|---|
| R1 | Team 1: word-frequency tables of the 38 sample packs, per language and lane. Team 2: `ke2_words_v1.csv` (top 3,000 words per Indic language, plus rare and long samples; digit-only rows removed) | #947; `teams/02-data-b/mix/ke2_words_v1.csv` (#923) | T3 (32-byte count); rare-word sets of T1 |
| R2 | Team 1: held-out text per lane, cleaned and through F2. Team 2: Indic held-out text from the FineWeb-2 test split with labels (`ke2_heldout_v1`) | #972; #923 | not yet (unseen-unit share per lane is an open item) |
| R3 | Team 1: held-out Python, JS/TS and C++ with identifiers, cleaned, through F2, near-copy check; shared by link with sha256 | #961 | not yet: documents, not a word list (identifier set is v2) |
| R4 | Team 1: English names from Wikidata (`names_en.csv`). Team 2: Hindi, Sanskrit, Marathi names (`ke2_names_hi_sa_mr_v1.csv`, merged); Bengali #969, Telugu #978 (about 9,300 pairs; rows can be kind `org`) and Tamil #1086 are open | #972; #1013; #969; #978; #1086 | T1 sets `en_names`, `hi_names`, `sa_names` |
| R5 | Team 2: rare samples (count 1-10) per language in `ke2_words_v1.csv` | #923 | T1 sets `hi_rare`, `mr_rare`, `bn_rare`, `ta_rare`, `sa_rare` |
| R6 | Team 2: misspelling pairs for Hindi, Sanskrit, Marathi (merged) and Bengali (205 pairs, approved, merges after #969); both are marked not for training or scoring until a second native reader checks them | #1013; #1042 | not yet (a typo test is an open item) |


## What we decided together

1. **Units stay at most 32 bytes** (with Team 3: the 262k list in #924 is capped at 32 bytes). So the 64-byte test is
   dropped, and the cost of the cap is reported instead: 9.8% of the top-3,000 Tamil words can never be one unit,
   0.9-2.5% for the other languages (plan, section 6).
2. **Test lists are word lists with counts and hashes**, built only from files merged in this repository; no shard
   text is copied out. `units_lab5_v1.json` records the sha256 of every source file.
3. **Names and rare words first, identifiers next.** R3 came as held-out documents, so identifier units need one
   more step (extracting identifiers that are not p1536 units); it is a v2 set.
4. **Marathi names wait for a Marathi reader** (Team 2, #1013); Bengali, Telugu and Tamil names join when #969,
   #978 and #1086 merge. Misspelling pairs are used only after their second reader check.
5. **Proposal back to Teams 1 and 2 (from the results, not yet agreed):** every model spells 0% before a short
   spelling fine-tune and 12-24% after 1M tokens of spelling text, so if the full run should spell, the mix needs a
   small share of spelling-style text (plan, section 8).
