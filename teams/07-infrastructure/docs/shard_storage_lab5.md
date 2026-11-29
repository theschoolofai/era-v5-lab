# Shard count, storage and streaming (Lab 5, core task 2; storage part of design task 5)

Owner: Smita (Team 07). Review: Suresh. Due Wed 2 Dec 2026, 7:00 AM IST. The projection, token budget and burst
sections build on Pradeep's draft (`pradeep-kumar-gs:g7-lab5-data-capacity`, `docs/data_capacity_lab5.md`).

> **Status: placeholder numbers.** corpus-v1 (Team 1's job, amended in #973; it includes Team 2's Indic packs) started
> on 29 Nov and has not returned yet. The shard tables below are from Team 1's **sample v0 rehearsal** (38 packs,
> 19 Nov), which ran the same pipeline and the same sharder; TSAI agreed to this placeholder. When corpus-v1's
> `shards_summary.json` lands in `teams/01-data-a/jobs/results/2026-11-19-first-training/`, the same command gives
> the real tables.

## 1. Inputs

| Input | Value | Source |
|---|---|---|
| Shard stage summary | `shards_summary.json`, per part and per shard: documents, tokens, status | rehearsal: `teams/01-data-a/jobs/logs/2026-11-19-first-training-rehearsal-38packs/summaries/38pack/`; corpus-v1: `teams/01-data-a/jobs/results/2026-11-19-first-training/` |
| Shard limit | 2^26 = 67,108,864 tokens (`settings.tokens` in the summary) | brief; Team 1's sharder default (`shards/shard_format_v1.md`) |
| Shard format | `.bin`: 1,024-byte header + uint32 ids; `.idx.npy`: int64 per document + 1 | `teams/01-data-a/shards/shard_writer.py` (format `brahmic_u32_v2+doc_index`) |
| Vocabulary | 131,072 ids, so ids need 4 bytes | `shard_writer.py` `VOCAB` |
| Training rate | measured in dry run 2: **dry run 2 shape, not the production model** (176M parameters, 1 GPU, 8 rows x 2,048 positions a step, rows right-padded) | `teams/05-architecture/results/dryrun2-1234/metrics.jsonl`, `summary.json`, `manifest.json`; TSAI's instruction, 29 Nov |
| Full supply | 7,229.7B raw unique p1536 tokens, all 38 packs (non-Indic 7,085.6B + Indic 144.1B) x 0.9794 cleaned = **7,080.8B** | Team 1 #959 (draft, at `43854e40`), `supply/supply_by_part.md`. 0.9794 is sample v0's document keep rate (cleaning and dedup), applied to tokens. 1,900B (English synthetic) is a paper count, not measured |
| Token budget | Stage 1: 20T tokens, over 30 or 60 days | 20T: TSAI (Stage 1 budget, stated in #959). 30 and 60 days: assumptions, the two scenarios in Pradeep's draft; to confirm |
| Ranks per node | 8 | Lab 5 brief: 1 node, 8 GPUs |

## 2. Command

```
python support/cost/shard_storage.py \
  --summary <shards_summary.json> --label "<what it is>" \
  --dryrun-metrics teams/05-architecture/results/dryrun2-1234/metrics.jsonl \
  --dryrun-summary teams/05-architecture/results/dryrun2-1234/summary.json \
  --tokens "full supply, all 38 packs, cleaned (#959 draft at 43854e40)=7080.8e9" \
  --budget "Stage 1: 20T (TSAI, #959); 30 days (assumption)=20e12@30" \
  --budget "Stage 1: 20T (TSAI, #959); 60 days (assumption)=20e12@60" \
  --json <out.json>
```

Each rate, projection and budget is an input, so a number can be replaced without changing the code: a measured
production rate goes in with `--rate "label=tokens_per_s"`.

Tests: `python -m pytest -q support/tests/test_shard_storage.py` (8 passed).

## 3. Results (sample v0 rehearsal, placeholder for corpus-v1)

Input sha256 `6e0a7d2868ce168d…`, run `rehearsal-38pack`, tokenizer `e6b93a93a605…`.
Part statuses: train written 48; validation not_sharded 38 (the rehearsal predates same-job validation sharding).

### 3.1 Shard count

| | train | validation | total |
|---|---:|---:|---:|
| Parts written | 48 | 0 | 48 |
| Documents | 1,385,709 | 0 | 1,385,709 |
| Tokens (incl. one EOS per document) | 1,132,509,915 | 0 | 1,132,509,915 |
| Formula: ceil(tokens / 67,108,864) | 17 | 0 | 17 |
| Per part: sum of ceil(part tokens / 67,108,864) | 48 | 0 | 48 |
| **Actual shards written** | **48** | **0** | **48** |
| Mean fill (tokens / (shards x limit)) | 35.2% | n/a | 35.2% |
| Largest / smallest shard | 66,908,856 / 4,369,657 | n/a | |

This table gives both shard counts, the formula ("Formula" row) and the actual ("Actual shards written" row), for
train and validation separately. The validation column is 0 here only because the rehearsal did not shard held-out
parts (`not_sharded` 38). corpus-v1 shards them as validation in the same job (#973), so its run fills that column.

### 3.2 Storage

| | train | validation | total |
|---|---:|---:|---:|
| .bin payload, uint32 (GiB) | 4.22 | 0.00 | 4.22 |
| .idx.npy document index (GiB) | 0.01 | 0.00 | 0.01 |
| **.bin + .idx.npy (GiB)** | **4.23** | **0.00** | **4.23** |
| .bin if ids were uint16 (GiB), not usable | 2.11 | 0.00 | 2.11 |

Not counted: `.docs.parquet`, `.quality_report.json`, `.dump.md` and the manifest `.json` of each shard (IDs and
counts only). They are measured on disk once corpus-v1's shard folder exists.

### 3.3 Shard listing

48 shards x 6 files + 1 `cleaning_pipeline.json` = **289 files**, flat in one folder: 1 LIST request at 1,000 keys
on an S3-compatible store. A loader plans from the 48 `.json` manifests, then reads the `.bin` and `.idx.npy` of each
shard it uses.

### 3.4 Projection: full supply (no shards yet)

| Scenario | Tokens | Shards, formula (lower bound) | .bin payload (TiB) | (TB) |
|---|---:|---:|---:|---:|
| full supply, all 38 packs, cleaned (#959 draft at 43854e40) | 7,080,800,000,000 | 105,513 | 25.8 | 28.3 |

Shards = ceil(tokens / 67,108,864); payload = 4 bytes x tokens + 1,024 bytes x shards. The count is a lower bound:
on the sample the sharder wrote 48 shards where the formula gives 17.

### 3.5 Training rate (dry run 2 shape, not the production model)

1,221 steps, 4,788.2 s wall clock, 16,384 input positions a step; 41.8% of positions are scored tokens (row fill).

| Rate | Tokens/s | Formula |
|---|---:|---|
| Scored tokens/s, wall clock | 1,747 | 8,365,665 scored tokens / 4,788.2 s wall |
| Scored tokens/s, inside steps | 2,282 | median over 1,220 steps of scored_tokens / step_ms x 1000 |
| Input positions/s, wall clock | 4,178 | 20,004,864 positions / 4,788.2 s wall |
| Input positions/s, inside steps | 5,443 | median over 1,220 steps of input_positions / step_ms x 1000 |

Scored tokens are the real tokens: read from the shards, predicted and counted in the loss (`train_week2.py`: targets
that are not -100). Input positions add the right padding that fills each row; it is made in memory, not read.
Wall clock includes evaluations and saves, which a node-hour also pays for. Step 1 is left out of the medians (warm-up).

### 3.6 Streaming (train split of the sample)

| Rate | Tokens/s | Read MiB/s (payload) | s per mean shard | s per full 2^26 shard | h per pass over train |
|---|---:|---:|---:|---:|---:|
| dry run 2 shape, not the production model: scored tokens/s, wall clock | 1,747 | 0.007 | 13,504 | 38,410 | 180.06 |
| dry run 2 shape, not the production model: scored tokens/s, inside steps | 2,282 | 0.009 | 10,339 | 29,408 | 137.86 |

Read rate = scored tokens/s x 4 bytes (padding is not read); the index adds 8 bytes per document.

### 3.7 Token budget

| Budget | Tokens | Days | Average tokens/s | Read MB/s | Read MiB/s | Passes over the full supply |
|---|---:|---:|---:|---:|---:|---:|
| Stage 1: 20T (TSAI, #959); 30 days (assumption) | 20,000,000,000,000 | 30 | 7,716,049 | 30.9 | 29.4 | 2.82 |
| Stage 1: 20T (TSAI, #959); 60 days (assumption) | 20,000,000,000,000 | 60 | 3,858,025 | 15.4 | 14.7 | 2.82 |

Average tokens/s = tokens / (days x 86,400); read = that x 4 bytes. Passes = budget / unique tokens.

### 3.8 Start and restore burst (one node)

If each of 8 ranks opens its own full shard (256 MiB) at start or restore, a node reads **2.0 GiB** at once, and
keeping the next shard too needs **4.0 GiB** of local disk. Part-full shards need less; this is the upper bound.

## 4. Findings

1. **The formula undercounts shards by 2.8x.** tokens / 2^26 gives 17; the sharder wrote 48. Team 1's sharder writes
   each pack's part into its own shards and opens a new shard only when the part passes 2^26 tokens; a document is
   never split. The count that sets the file count is the per-part one, which equals the shards actually written.
   Shards are 35% full on average (4.4M to 66.9M tokens). The full-supply count (105,513) is therefore a lower bound.
2. **Ids are 4 bytes.** The p1536 vocabulary has 131,072 ids, above uint16's 65,535, so the payload is 4 bytes a
   token: twice what 2-byte ids would take (4.22 GiB against 2.11 GiB on the sample; 28.3 TB for the full supply).
3. **Streaming bandwidth is not the bottleneck; capacity and the restore burst are.** Training 20T tokens reads
   15 MB/s on average over 60 days, 31 MB/s over 30. The storage plan should size capacity (28.3 TB at least for the
   full supply), the 2 GiB per-node burst at start and restore, and 4 GiB of local disk per node for the next shard.
4. **58% of dry run 2's input positions are padding.** Rows are right-padded, and only 41.8% of positions hold real
   (scored) tokens. Cost per position understates cost per real token by 2.4x, so the cost table uses scored tokens
   (as Team 5's go/no-go throughput gate does, `lab5/go_no_go/check_gates.py`) and shows positions beside them.
   Whether the production loader packs rows, and so removes most of the padding, is a question for Team 5.
5. **corpus-v1 also shards validation.** The rehearsal left held-out parts unsharded; corpus-v1 writes them as
   validation shards in the same job (#973), so its tables will have a validation column.

## 5. Differences from Pradeep's draft

- Full supply: his 6,939.2B (from #959 at `6aa37abe`) is non-Indic only; this file adds the 144.1B Indic tokens,
  since corpus-v1 shards Indic packs too (7,080.8B, at `43854e40`).
- Rate: his wall-clock rate (4,113 tokens/s) differs from the 4,178 positions/s in 3.5, and his ~6,759 scored
  tokens a step from the 6,851 mean here (8,365,665 / 1,221). The formulas are printed so they can be checked.

## 6. To do when corpus-v1 returns

- Rerun the command on corpus-v1's `shards_summary.json` and replace the tables in section 3.
- Measure the files the summary does not cover (`du` on the shard folder) and add them to the storage table.
- Update the full-supply projection when #959 is final.
- Confirm the run duration for the 20T budget (30 or 60 days, or another).
