# Lab 5 D1 + B1: dataset list and unique-token supply (Team 1, Data A)

**In one line:** for a 20T Stage 1 with each dataset read at most 4 times, English and science have enough unique data. Code, synthetic code, code-adjacent and math are short, and Indic cannot fill its fixed 8% (144B unique against 400B needed). Each gap has a fix and its cost in `unique_tokens.md`, section 5.

Nothing in this folder was made by downloading a dataset. Every number comes from Hub metadata, dataset cards, Parquet footers, and, for jsonl / .txt / HPLT files, the first 4 MB of 3 files, read in memory and not saved.

## 1. What the brief asks, and where the answer is

| Task | What it asks | Where |
|---|---|---|
| **B1** | Per dataset: Hub ID or URL, stored size, token count, licence, access type, fallback; each marked "in the 38" or "new"; a supply check per part with every gap marked; compare with TSAI's list after ours | `dataset_list.csv` (the 38), `new_sources_preliminary.csv` (new), `unique_tokens.md` sections 3 and 7 |
| **D1** | Unique tokens needed for a 20T Stage 1 per part, the gaps, and a fix with its cost for each gap (more repeats, another source, a smaller share) | `unique_tokens.md` sections 1, 4, 5 |

TSAI's answers used here:
- **29 Nov:** no fixed mix (D6 finds it); D1 measures supply. Indic is fixed at 8% of every batch, translated sangraha-s inside it; give unique tokens per Indic language.
- **28 Nov, lab rule 1:** NC, ND and unstated licences are allowed; the licence, its source and any generator are recorded.

**Who does what:** B1 (this folder) finds and measures sources. B2 (#974) onboards the non-Indic sources chosen; Data B's task 4 (#1037) does the new Indic ones. D6 (#1046) sets the shares.

## 2. The result

| Part | Unique tokens (the 38) | Max share of 20T, 4 reads | Enough? | With new sources, 4 reads |
|---|---:|---:|---|---:|
| code | 84.3B | 1.7% | Short | 5.3% |
| synthetic code | 0 | 0% | Short | 1.1% |
| code-adjacent | 11.0B | 0.2% | Short | 19.8% |
| math | 219.4B | 4.4% | Short | 5.7% to 8.6% |
| English real | 3,664B (dclm) | 73% | Yes | - |
| English synthetic | 1,900B (paper) | 38% | Yes | - |
| science | 1,206.9B | 24% | Yes | - |
| Indic (fixed 8%) | 144.1B | 2.9% | Short: 255.9B at 4 reads, 389.3B at 3 reads (same as Data B, #1037) | 3.1% to 4.9%, then translation |

- **How to read it.** Max share = unique tokens x 4 / 20T. Short = under 5%; Yes = 20% or more; Indic is judged against its 8%.
- **"With new sources"** adds the rows of `new_sources_preliminary.csv` that bring new supply. Where a range is given, the upper end includes rows that may overlap Common Crawl text already counted.
- **More** is in `unique_tokens.md`: 3 reads, cleaned figures, Indic per language and against Data B's final split of the 8% (#1094), repeat costs, translation cost, and the check against TSAI's lists.

## 3. Files

| File | Rows | What it is |
|---|---:|---|
| `dataset_list.csv` | 38 | The datasets behind the 38 packs (16 non-Indic, 22 Indic), measured at full source size. **The supply totals use this file.** |
| `new_sources_preliminary.csv` | 79 | Datasets outside the 38, all marked "new". These are the candidates for the "another source" fix and for B2: 35 non-Indic from the first list, 32 Indic, 11 from the D8 note (#941) and PG-19. |
| `new_sources_ne_india.csv` | 83 | Languages of North-East India, added 30 Nov 2026 as candidates after TSAI's G1 ruling. Same columns as `new_sources_preliminary.csv`; not in the D1 totals. Small sentence-pair sets are SFT candidates for Team 10. Token columns are left blank (see the notes file). |
| `new_sources_ne_india_notes.md` | | Notes for that file: evaluation-only sets, sources checked and not usable, generator terms. |
| `corpus_v1_tokens.csv` | 33 | Tokens and documents per pack in TSAI's corpus-v1 shards (run `first-training-v1`, from its `shards_summary.json`). Used for the comparison with TSAI's list. |
| `unique_tokens.md` | | The D1 write-up: answer, supply, Indic, gaps and fixes with costs, TSAI comparison, method, limits. |
| `supply_by_part.md` | | Full output of `supply.py`, the source of every table in `unique_tokens.md`. |
| `hub_meta.py` | | Fills `revision` and `stored_bytes` from Hub metadata. |
| `text_bytes.py` | | Fills `text_bytes` and `tokens_p1536` from Parquet footers. |
| `jsonl_sample.py` | | Fills token counts for rows with no footer (jsonl, .gz, .zst, .txt, HPLT over HTTP) and for gated Parquet rows. Works on both lists. |
| `extra_meta.py` | | Adds the descriptive columns (files, format, revision date, documents, tokens per document, max share). Works on both lists. |
| `supply.py` | | Marks overlaps, totals per part, runs the Indic checks and fix tables, and compares with TSAI's pack table and corpus-v1. |
| `test_supply.py` | | Checks `supply.py`'s fix arithmetic (repeat value, superset subtraction). Run: `python test_supply.py`. |

## 4. How to read the two lists

Both lists use the same idea per row: **one dataset (or one subset of a repo) = one row**.

**Units:**
- `dataset_list.csv` gives sizes in bytes and tokens as whole numbers.
- `new_sources_preliminary.csv` gives sizes in GB and tokens in billions (B).
- Shares are % of the 20T Stage 1.

### Columns in both lists

| Column | Meaning |
|---|---|
| `part` | The D1 part the dataset feeds: code, synthetic code, code-adjacent, math, English real, English synthetic, science, Indic. |
| `dataset`, `hub_id`, `hub_url` | Short name, Hugging Face dataset ID (or URL when not on the Hub) and its page. |
| `subset` / `hub_paths` | Folders or files of the repo the row covers (`;`-separated). |
| `revision`, `revision_date` | Hub commit the numbers were read at, and its date. |
| `stored_size_GB` / `stored_bytes` | Sum of the file sizes as stored on the Hub (compressed). |
| `tokens_p1536_B` / `tokens_p1536` | Measured p1536 tokens: stored size x text share ÷ bytes per token. |
| `tokens_card` | The dataset card's own count, with its own tokenizer. A cross-check, or the only number when nothing could be measured. |
| `files`, `format` | Number of data files, and their types (parquet, jsonl, jsonl.zst, txt). |
| `docs_est` | Estimated documents (rows), from rows per byte in the same 3 sampled files. Blank for plain .txt (no document boundaries). |
| `tokens_per_doc` | Tokens ÷ documents: average document length. |
| `max_share_20T_4reads`, `max_share_20T_3reads` | The share of 20T this row alone can fill at 4 or 3 reads. |
| `licence`, `licence_source` | Licence of the data and where it was read: Hub tag, card text, G10's `licence_table.md`, or the D8 note. |
| `access` | `open`, `gated-auto` (accept terms on the Hub), `gated-manual` (the owner approves). |
| `fallback` | What can stand in if this row is dropped. |
| `notes` | How the tokens were measured, overlaps, and anything else. |

### Only in `dataset_list.csv` (the 38)

| Column | Meaning |
|---|---|
| `in_38`, `pack_id` | Always `in_38`; the pack it feeds. |
| `text_bytes`, `text_source` | Text bytes and how the text share was read (footer columns, or 4 MB sample). |
| `rate_source`, `p1536_bytes_per_token` | The pack's bytes-per-token rate from G3. |
| `counted`, `count_reason` | Whether the row counts toward supply; overlapping rows are counted once. |
| `in_corpus_v1`, `corpus_v1_tokens` | Whether the pack is in TSAI's corpus-v1 shards, and its tokens there. |
| `blocked`, `overlaps_with`, `generator`, `card_tokenizer` | Staging blocks, overlaps, generator model, and the card's tokenizer. |

### Only in `new_sources_preliminary.csv` (new sources)

| Column | Meaning |
|---|---|
| `in_38_or_new` | Always `new`. |
| `commercial_use`, `attribution`, `generator` | What the licence allows; the model that wrote the text, for synthetic sets. |
| `lab_rule_1` | TSAI's licence rule (28 Nov): `allowed (licence and source recorded)`, or `allowed once its licence is read` for the 3 cards still gated. |
| `g10_rule_check` | The older, stricter check against G10's exclusion rules, plus Team 10's decision for the SFT sets. Kept for Team 10; not a block under lab rule 1. |
| `adds_new_supply` | `yes` = new tokens; `partly` = may overlap web text already counted (upper bound); `no` = overlaps a listed row. |
| `overlaps_with` | Rows that share documents. "X (in the 38, ...)" means X is inside this row, and its tokens are subtracted. |
| `rate_pack` | For Indic rows: the pack whose bytes-per-token rate is used (the same language). |

## 5. Commands

Run from this folder on 28-30 Nov 2026, with huggingface_hub 0.36.2, pyarrow 21.0.0 and zstandard 0.23.0. Each script skips rows it has already filled, so rerun it after rows are added or access is granted.

```
python hub_meta.py dataset_list.csv
python text_bytes.py dataset_list.csv ../../03-tokenizer/results/fertility_domains.json
python jsonl_sample.py dataset_list.csv ../../03-tokenizer/results/fertility_domains.json
python jsonl_sample.py new_sources_preliminary.csv ../../03-tokenizer/results/fertility_domains.json
python extra_meta.py dataset_list.csv
python extra_meta.py new_sources_preliminary.csv
python supply.py dataset_list.csv supply_by_part.md
```

What `supply.py` reads by default, as repo paths:
- `new_sources_preliminary.csv` and `corpus_v1_tokens.csv` (this folder)
- `../shards/pack_table.json`
- `../jobs/2026-11-19-first-training/staged_packs_33.json`
- `../../02-data-b/mix/indic_share_v2.csv`

`supply_by_part.md` was made with `pack_table.json` from main (`fa3e49d5`) and Data B's final `indic_share_v2.csv` from #1094 (`a0481171`, built on the corpus-v1 shards).

`corpus_v1_tokens.csv` was made from the `shards_summary.json` in TSAI's corpus-v1 upload (30 Nov), summed per pack over its train and held-out parts.

Gated repos need a Hub token whose account has accepted their terms.

## 6. Where the inputs come from

- **Hub IDs and licences of the 38:** `teams/10-post-training/licences/licence_table.md` (Stage 0) and `jobs/2026-11-19-first-training/approved_inputs.json`.
- **Indic subsets** follow each pack's language and script:
  - fineweb-2 `data/<lang>_<Script>`
  - sangraha `verified/<lang>` and `synthetic/<lang>_<Script>`
  - IndicCorpV2 `data/hi-1..3.txt`
  - HPLT 3.0 `sorted/hin_Deva`
- **Other subsets:**
  - MegaMath `megamath-web`, starcoder2data-extras `stackoverflow` and issues-kaggle-notebooks `kaggle`: from `dedup/licence_status_before_scale_v1.md`.
  - finemath `finemath-4plus`: from the week-1 diagnosis.
- **Not staged for corpus-v1** (TSAI, 24 Nov): en-dclm, en-nemotroncc, en-nemotroncc-synth, math-finemath, and ind-hi-hplt.
- **D8 sources:** Sourav's `data_kinds/lead8_missing_kinds_v1.md` (#941), with Team 10's licence decisions.
- **The commitpack point** comes from D6, #1046 section 12: commitpack is a superset of commitpackft, so it is new supply.
- **p1536 bytes per token:** `teams/03-tokenizer/results/fertility_domains.json`.

## 7. Still open

- **No count yet** for 4 NVIDIA sets waiting for the owner's approval: Nemotron-Pretraining-Code-v1, Nemotron-CC-v2 real and synthetic, Nemotron-Pretraining-SFT-v1. xlam-function-calling-60k is now measured (0.022B; one JSON array, read from its first 4 MB).
- **No Hub size:** the-stack-v2-dedup and stack-edu hold file ids only. Their content is on Software Heritage.
- **Translation cost** is an estimate. The cap on translated text inside the 8% is TSAI's decision.
