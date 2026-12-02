# KE2 data request (R1, R5): Indic word list from Data B

Reply to KE2's Lab 5 request (design task 00) for R1 (word frequency table) and R5 (rare and long Indic words, Sanskrit compounds). File: `ke2_words_v1.csv`.

## Provenance

| file | source | licence | command | contents |
|---|---|---|---|---|
| `ke2_words_v1.csv` | FineWeb-2 (`HuggingFaceFW/fineweb-2`), train split, configs hin_Deva, mar_Deva, ben_Beng, tam_Taml, san_Deva; first 100,000 documents per language (sa: all 21,453) | ODC-By 1.0 (FineWeb-2) | `python word_cost.py --docs 100000 --out out --ke2` (Colab CPU, 29 Nov 2026, 1,277 s for all five languages) | Word counts only, no document text: 17,000 rows, 850,800 bytes, sha256 `10313459de6d43c545b729743b202408e578c0aa15e7ca81ec71567bcb405565`, 0 digit-only rows |

## What is in the file

- Columns: `word,count,lang,lane,bytes,kind` (KE2 asked for word, count, lang, lane; `bytes` is the UTF-8 length, `kind` says which list the row is from).
- `kind=top3000`: the 3,000 most frequent words per language (R1, trimmed so it fits in the repo).
- `kind=rare_1_10`: 200 words per language with count 1 to 10, a seeded random sample (seed 0: 300 drawn, first 200 kept) (R5).
- `kind=long_gt32`: the 200 most frequent words per language over 32 bytes with count at least 2 (R5). For `sa` these are mostly compounds and sandhi forms.
- Languages: hi, mr, bn, ta, sa; 3,400 rows each.
- No row is made only of digits, and no word with 5 or more digits is written (keeps phone-number-like strings out of a public repo). The first version (28 Nov) had 216 digit-only rows, two of them number strings shaped like phone numbers; this version replaces it.

## Source and lane

- Text: public FineWeb-2, the same run as `word_cost_v1.md`. This is the source of our fw2 packs, but it is NOT the training shards themselves, so `lane` is `fw2-public`. A rerun on the shards needs only `docs_for` in `word_cost.py` changed.

## Word rule

Same as `word_cost_v1.md`: split on whitespace, Unicode punctuation (P*) and symbols (S*); ZWJ/ZWNJ stay inside a word; a hyphen splits; keep a word only if it has at least one letter or mark in the language's script block and no letter or mark from another script. Digits never make a word native.

## How it was built

`word_cost.py --ke2` writes the file in the same run (function `ke2_rows`; settings in `word_cost_v1.json` under `meta.ke2`). Rows per language: the top 3,000 by count, then the rare sample, then the long words, from the native-word counts, after dropping words with 5 or more digits.

## Not covered here

- R2 is in `ke2_heldout_v1.md`. R3 (code) is Team 1's. R4 (names with Indic and Latin spellings) and R6 (misspellings) are being done per language by readers in G2.
- Full-size tables are not committed (up to 160 MB per language); ask if you want them.
