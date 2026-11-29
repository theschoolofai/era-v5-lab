# Lab 5 D1 + B1: dataset list and unique-token supply (Team 1, Data A, draft)

## What this folder answers

The Lab 5 brief gives Team 1 two linked tasks:

- **B1, dataset list.** For each dataset: Hub ID or URL, stored size, token count, licence, access type and a fallback. Mark each one "in the 38" or "new" (task 0: any source that is not one of the 38 sample packs is a new source).
- **D1, unique tokens.** Stage 1 trains on 20T tokens, and each dataset may be read at most 4 times (1 read + 3 repeats). For each part (code, synthetic code, code-adjacent, math, English web real and synthetic, science): how many unique tokens exist, where the gaps are, and a fix for each gap (more repeats, another source, a smaller share) with its cost.

**Who does what with the new sources:** B1 (this folder) finds and measures them. B2 (Team 1 lead) onboards the ones we use: clean rules, pack_table row and parquet conversion.

No dataset is downloaded. Every number comes from Hub metadata, dataset cards, Parquet footers, and for jsonl files the first 4 MB of 3 files, read in memory (nothing saved).

## Files

| File | Rows | What it is |
|---|---:|---|
| `dataset_list.csv` | 16 | The datasets behind the 16 non-Indic packs of the 38, at full Hub size. **The D1 supply totals use this file only.** |
| `new_sources_preliminary.csv` | 35 | Datasets outside the 38, marked "new". Candidates for the "another source" fix and for B2 onboarding. **Not in the D1 totals.** Preliminary: the final picks depend on the gaps, which wait on the shares per part. |
| `unique_tokens.md` | | D1 write-up: supply per part, findings, method, limits, what is left. |
| `supply_by_part.md` | | Table made by `supply.py`: raw and cleaned, 4 and 3 passes. |
| `hub_meta.py` | | Fills `revision` and `stored_bytes` from Hub metadata. |
| `text_bytes.py` | | Fills `text_bytes` from Parquet footers, then `tokens_p1536`. |
| `jsonl_sample.py` | | Fills token counts for jsonl rows (plain, .gz, .zst) from the first 4 MB of 3 files, read in memory. Works on both CSVs. |
| `supply.py` | | Marks overlaps (`COUNT`), then totals per part. |

The 22 Indic packs of the 38 are not listed: Indic is not in D1's parts list, and Data B covers it.

## The result in short (from `unique_tokens.md`)

Share of 20T each part can fill at 4 passes, using `dataset_list.csv` only:

| Part | Unique tokens (p1536) | Max share of 20T | Enough? |
|---|---:|---:|---|
| code | 84.3B | 1.7% | Short |
| synthetic code | 0 (no pack in the 38) | 0% | Short |
| code-adjacent | 11.0B | 0.2% | Short |
| math | 219.4B | 4.4% | Short |
| English real | 3,664B (dclm) | 73% | Yes |
| English synthetic | 1,900B (paper count) | 38% | Yes |
| science | 1,206.9B | 24% | Yes |

Short = less than 5% of 20T; Yes = 20% or more.

## Licence status of the new sources

From the `licence_rule_check` column (35 rows):

| Status | Rows | Which |
|---|---:|---|
| passes | 18 | starcoderdata other languages, git commits, GitHub issues, Jupyter; commitpack; opc-fineweb-code, opc-annealing algorithmic; finemath-3plus, infiwebmath-3plus, opc-fineweb-math, open-web-math; fineweb; starcoder2data-extras wikipedia; cosmopedia, cosmopedia-v2; peS2o; common-pile arxiv_papers, pubmed |
| check | 14 | the-stack-v2 and stack-edu (drop `no_license` files); compiler IR, documentation, issues+kaggle, issues-kaggle-notebooks issues, starcoder2data-extras arxiv (no licence on card); opc-annealing synthetic, MegaMath web-pro, Nemotron-CC-Math-v1 (generator not named); the-stack-github-issues (card gated); proof-pile-2 algebraic-stack and arxiv (per-source licences); dolma (source terms) |
| needs Hub approval | 3 | Nemotron-Pretraining-Code-v1, Nemotron-CC-v2 real and synthetic (gated-manual, card not readable) |

## Columns of `new_sources_preliminary.csv`

Ordered as the brief asks for B1, then the extra columns B2 needs.

| Column | Meaning |
|---|---|
| `in_38_or_new` | Always `new` in this file. |
| `part` | Which D1 part the dataset feeds. |
| `dataset` | Short name; a dataset split into parts (for example starcoderdata) has one row per part. |
| `hub_id`, `hub_url` | Hugging Face dataset ID and its page. |
| `subset` | Folders or configs of the repo that the row covers (`;`-separated). |
| `stored_size_GB` | Sum of the file sizes on the Hub for that subset (compressed, as stored). Empty when the Hub holds only ids or URL lists. |
| `tokens_p1536_B` | Measured p1536 tokens, in billions. The bytes-per-token rate is the mean of that part's packs in G3's `fertility_domains.json`, since new sources have no pack of their own. |
| `tokens_card` | Count from the dataset card, with its tokenizer. Used only when there is no measured count. |
| `licence` | Licence of the data, as stated by the repo or its sources. "per file" / "per document" means each item keeps its own licence. |
| `licence_source` | Where the licence was read (29 Nov 2026): Hub licence tag, dataset card text, or the same repo's row in G10's `licence_table.md`. |
| `commercial_use` | Whether the licence allows commercial use (`yes`, `only permissive files`, `unclear`, `unknown`). |
| `attribution` | Whether the licence requires attribution (`yes, share-alike` for CC BY-SA). |
| `generator` | Model that wrote or rewrote the text, for synthetic or LLM-refined sets; `none` for human-written or only filtered data. |
| `licence_rule_check` | The row checked against G10's exclusion rules (non-commercial licence, closed OpenAI or Anthropic generator, Llama or custom licence, unstated licence or generator): `passes`, `check: <what to verify>`, or `needs Hub approval`. Not legal clearance; the final decision stays with TSAI (`TSAI reserves`). |
| `access` | `open`, `gated-auto` (click to accept on the Hub), `gated-manual` (the owner approves). |
| `fallback` | Another source in this list or in the 38 that can stand in if this one is dropped. `none in this list` where there is none. |
| `adds_new_supply` | `yes` if the row adds tokens not already listed; `no` if it overlaps a listed row (reason in `notes`). |
| `overlaps_with` | Listed datasets that share documents with this one (for dedup and source priority). |
| `notes` | Overlap reason, why a count is missing, and other remarks. |
| `revision` | Hub commit the size was read at. |

`dataset_list.csv` keeps the scripts' working columns (`text_bytes`, `rate_source`, `counted`, `count_reason`, and others), because the three scripts read and write it.

## How the numbers are made

1. **Size.** `hub_meta.py` sums the file sizes of each row's subset from Hub metadata and records the revision.
2. **Text share.** `text_bytes.py` reads the Parquet footers of 3 files per row (footer bytes only). A footer gives the uncompressed size of the text column, so text bytes = stored bytes × (text column size ÷ file size).
   For jsonl files (no footer), `jsonl_sample.py` reads the first 4 MB of 3 files (first, middle, last) in memory, decompressing .gz or .zst, and takes text bytes ÷ file bytes over the complete lines. The text field is `text` or `content`, or every string field for records that have neither (commits).
3. **Tokens.** Text bytes ÷ p1536 bytes per token for that pack, from G3's held-out measurement (`teams/03-tokenizer/results/fertility_domains.json`).
4. **Overlaps and totals.** `supply.py` marks rows that repeat another row's documents (the `COUNT` dict) and totals the rest per part: raw and cleaned, 4 and 3 passes.

**Overlap choice:** dclm, fineweb-edu and Nemotron-CC v1 real are all Common Crawl, so only dclm is counted.

**Cleaned:** raw × 0.9794, the sample-v0 document drop rates (cleaning 1.97%, #244; dedup 1,345 of 1,414,996). This assumes the dropped documents are of average length.

**Check against the cards:** finemath-4plus 10.0B vs 9.6B; dclm 3.66T vs 4T; fineweb-edu 1.54T vs 1.3T (GPT-2).

## Commands (run 28 Nov 2026, huggingface_hub 0.36.2, pyarrow 21.0.0)

From this folder:

```
python hub_meta.py dataset_list.csv
python text_bytes.py dataset_list.csv ../../03-tokenizer/results/fertility_domains.json
python jsonl_sample.py dataset_list.csv ../../03-tokenizer/results/fertility_domains.json
python supply.py dataset_list.csv supply_by_part.md
python jsonl_sample.py new_sources_preliminary.csv ../../03-tokenizer/results/fertility_domains.json
```

`jsonl_sample.py` was run 29 Nov 2026 (zstandard 0.23.0).

Each script skips rows it already filled, so it can be rerun after rows are added. Gated repos need a Hub token that has accepted their terms.

## Known gaps in the numbers

- jsonl rows (commitpackft, commitpack, opc-annealing-corpus, proof-pile-2, peS2o v2, common-pile) are measured from the first 4 MB of 3 files, a smaller sample than a footer gives.
- Not measured, gated: the-stack-github-issues and Nemotron-CC-Math-v1 (gated-auto: someone must click "accept" on the Hub), and the 3 gated-manual NVIDIA repos (the owner must approve).
- Nemotron-CC v1 counts come from its paper; its data is served from data.commoncrawl.org, not the Hub.
- the-stack-v2 and stack-edu hold file ids only; their content is on Software Heritage, so there is no Hub size.
- peS2o: `data/` holds v1, v2 and v3 of the same corpus; only v2 is listed (87.1 GB, 62.3B p1536 tokens; the card's 42B is whitespace words).
- Footer sampling uses 3 files per row; datasets with uneven files can be off by a few %.

## Sources for the in-38 rows

- Hub IDs and licences: `teams/10-post-training/licences/licence_table.md` (Stage 0) and `teams/01-data-a/jobs/2026-11-19-first-training/approved_inputs.json`.
- Subsets:
  - MegaMath `megamath-web`, starcoder2data-extras `stackoverflow` and issues-kaggle-notebooks `kaggle` come from `teams/01-data-a/dedup/licence_status_before_scale_v1.md`.
  - finemath `finemath-4plus` comes from the week-1 diagnosis `medicine.md`.
- Blocked for corpus-v1 staging (TSAI, 24 Nov): en-dclm, en-nemotroncc, en-nemotroncc-synth, math-finemath.
- p1536 bytes per token: `teams/03-tokenizer/results/fertility_domains.json`.

## Still to do

1. Shares per part (team decision, on hold).
2. Need per part, the gap in tokens, a fix for each gap and its cost. The fix "another source" picks from `new_sources_preliminary.csv`.
3. Compare with TSAI's list, after ours is finished.
