# Shard count, storage and streaming (Lab 5, core task 2; storage part of design task 5)

Owner: Smita (Team 07). Review: Suresh. Due Wed 2 Dec 2026, 7:00 AM IST.

> **Status: placeholder numbers.** corpus-v1 (Team 1's job, amended in #973; it includes Team 2's Indic packs) has not
> returned yet. Every table below is from Team 1's **sample v0 rehearsal** (38 packs, 19 Nov), which ran the same
> pipeline and the same sharder. When corpus-v1's `shards_summary.json` lands in
> `teams/01-data-a/jobs/results/2026-11-19-first-training/`, the same command gives the real tables.

## Inputs

| Input | Value | Source |
|---|---|---|
| Shard stage summary | `shards_summary.json`, per part and per shard: documents, tokens, status | rehearsal: `teams/01-data-a/jobs/logs/2026-11-19-first-training-rehearsal-38packs/summaries/38pack/`; corpus-v1: `teams/01-data-a/jobs/results/2026-11-19-first-training/` |
| Shard limit | 2^26 = 67,108,864 tokens (`settings.tokens` in the summary) | brief; Team 1's sharder default |
| Shard format | `.bin`: 1,024-byte header + uint32 ids; `.idx.npy`: int64 per document + 1 | `teams/01-data-a/shards/shard_writer.py` (format `brahmic_u32_v2+doc_index`) |
| Vocabulary | 131,072 ids, so ids need 4 bytes | `shard_writer.py` `VOCAB` |
| Training read rate | dry run 2: 5,443 input positions/s (median of 1,220 steps, 16,384 positions a step) | `teams/05-architecture/results/dryrun2-1234/metrics.jsonl`, command below |

## Command

```
python support/cost/shard_storage.py \
  --summary <shards_summary.json> --label "<what it is>" \
  --rate "dry run 2, measured (median input positions/s)=5443" \
  --rate "8 x A100, 25B dense, 40% MFU (estimate, 6N FLOPs/token)=6656" \
  --rate "upper bound for the table (placeholder)=1000000" \
  --json <out.json>
```

The dry run 2 rate:

```
python -c "import json,statistics; r=[json.loads(l) for l in open('teams/05-architecture/results/dryrun2-1234/metrics.jsonl')]; \
print(statistics.median(x['train/input_positions']*1000/x['perf/step_ms'] for x in r if 'perf/step_ms' in x and x['step']>1))"
```

Tests: `python -m pytest -q support/tests/test_shard_storage.py` (5 passed).

## Results (sample v0 rehearsal, placeholder for corpus-v1)

Input sha256 `6e0a7d2868ce168d…`, run `rehearsal-38pack`, tokenizer `e6b93a93a605…`.
Part statuses: train written 48; validation not_sharded 38 (the rehearsal predates same-job validation sharding).

### Shard count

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

### Storage

| | train | validation | total |
|---|---:|---:|---:|
| .bin payload, uint32 (GiB) | 4.22 | 0.00 | 4.22 |
| .idx.npy document index (GiB) | 0.01 | 0.00 | 0.01 |
| **.bin + .idx.npy (GiB)** | **4.23** | **0.00** | **4.23** |
| .bin if ids were uint16 (GiB), not usable | 2.11 | 0.00 | 2.11 |

Not counted: `.docs.parquet`, `.quality_report.json`, `.dump.md` and the manifest `.json` of each shard (IDs and
counts only). They are measured on disk once corpus-v1's shard folder exists.

### Shard listing

48 shards x 6 files + 1 `cleaning_pipeline.json` = **289 files**, flat in one folder: 1 LIST request at 1,000 keys
on an S3-compatible store. A loader plans from the 48 `.json` manifests, then reads the `.bin` and `.idx.npy` of each
shard it uses.

### Streaming (train split)

| Rate | Tokens/s | Read MiB/s (payload) | s per mean shard | s per full 2^26 shard | h per pass over train |
|---|---:|---:|---:|---:|---:|
| dry run 2, measured (median input positions/s) | 5,443 | 0.02 | 4,335 | 12,329 | 57.80 |
| 8 x A100, 25B dense, 40% MFU (estimate, 6N FLOPs/token) | 6,656 | 0.03 | 3,545 | 10,082 | 47.26 |
| upper bound for the table (placeholder) | 1,000,000 | 3.81 | 24 | 67 | 0.31 |

The 25B row is an estimate, not a measurement: 8 GPUs x 312 TFLOP/s bf16 x 0.40 / (6 x 25e9 FLOPs per token).

## Findings

1. **The formula undercounts shards by 2.8x.** tokens / 2^26 gives 17; the sharder wrote 48. Team 1's sharder writes
   each pack's part into its own shards and opens a new shard only when the part passes 2^26 tokens; a document is
   never split. The count that sets the file count is the per-part one, which equals the shards actually written.
   Shards are 35% full on average (4.4M to 66.9M tokens).
2. **Ids are 4 bytes.** The p1536 vocabulary has 131,072 ids, above uint16's 65,535, so the payload is 4 bytes a
   token: twice what 2-byte ids would take (4.22 GiB against 2.11 GiB on the sample).
3. **Streaming is not the bottleneck.** Even at 1M tokens/s a node reads under 4 MiB/s of shard payload. Any local
   disk or object store serves that; the plan should size storage capacity and a prefetch of the next shard, not
   bandwidth. A full shard is 256 MiB, so two shards of prefetch per reading rank is 512 MiB.
4. **corpus-v1 also shards validation.** The rehearsal left held-out parts unsharded; corpus-v1 writes them as
   validation shards in the same job (#973), so its tables will have a validation column.

## To do when corpus-v1 returns

- Rerun the command on corpus-v1's `shards_summary.json` and replace the tables above.
- Measure the files the summary does not cover (`du` on the shard folder) and add them to the storage table.
- Replace the estimated training rate with a measured one for the chosen model size and GPU.
