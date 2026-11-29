# Data capacity: shard count, storage, streaming, CPU capacity and cost (Lab 5: core tasks 2 and 3, design task 5)

Owner: Smita (Team 07). Review: Suresh. Due Wed 2 Dec 2026, 7:00 AM IST. Builds on Pradeep's draft
(`pradeep-kumar-gs:g7-lab5-data-capacity`) and uses his restart costs from
[restart_cost_lab5.md](restart_cost_lab5.md).

> **Status: measured rates, placeholder sizes.** corpus-v1 (Team 1's job, amended in #973; it includes Team 2's Indic
> packs) started on 29 Nov and has not returned yet. The shard tables are from Team 1's **sample v0 rehearsal** (38
> packs, 19 Nov), which ran the same pipeline and sharder; TSAI agreed to this placeholder. The full supply is #959's
> draft. Every rate is a measurement, named with its machine and source. When corpus-v1's `shards_summary.json` lands in
> `teams/01-data-a/jobs/results/2026-11-19-first-training/`, the same commands give the real tables.

## 0. Summary

| Item | Value | Section |
|---|---|---|
| Shards, sample v0: formula against actual | 17 against **48** (the formula undercounts 2.8x) | 2.1 |
| Shards, full supply (formula, a lower bound) | at least **105,513** | 2.4 |
| Storage, full supply (uint32) | **28.3 TB** (25.8 TiB) | 2.4 |
| Average read rate, 20T tokens in 60 or 30 days | 15 or 31 MB/s | 2.7 |
| Start or restore burst, per node | 2 GiB read; 4 GiB local disk | 2.8 |
| CPU, full supply | **34,548 core-hours**: 45 days on 32 vCPU at best, 67 days with F2 at its measured efficiency | 3.2 |
| Download, full supply | 11.37 TB stored: 25 h at 1 Gbit/s | 3.5 |
| Cost per million real tokens, dry run 2 shape (on-demand / spot) | H100 80GB **$0.60 / $0.38**; B200 **$1.36 / $0.71** | 4.2 |
| Restart cost, 8-GPU node (unplanned / planned) | H100 on-demand $3.55 / $0.79; B200 on-demand $7.99 / $1.78 | 4.3 |

## 1. Inputs

| Input | Value | Source |
|---|---|---|
| Shard stage summary | `shards_summary.json`, per part and per shard: documents, tokens, status | rehearsal: `teams/01-data-a/jobs/logs/2026-11-19-first-training-rehearsal-38packs/summaries/38pack/`; corpus-v1: `teams/01-data-a/jobs/results/2026-11-19-first-training/` |
| Shard limit | 2^26 = 67,108,864 tokens (`settings.tokens` in the summary) | brief; Team 1's sharder default (`shards/shard_format_v1.md`) |
| Shard format | `.bin`: 1,024-byte header + uint32 ids; `.idx.npy`: int64 per document + 1 | `teams/01-data-a/shards/shard_writer.py` (format `brahmic_u32_v2+doc_index`) |
| Vocabulary | 131,072 ids, so ids need 4 bytes | `shard_writer.py` `VOCAB` |
| Sizes | sample v0 1.13B; corpus-v1 about 3.3B (estimate: 4,208,197 staged documents, 2.91x the sample); full supply 7,229.7B raw (non-Indic 7,085.6B + Indic 144.1B), x 0.9794 cleaned = **7,080.8B** | rehearsal; TSAI's corpus-v1 sizing (`pipeline/passes_design_v1.md` section 4); Team 1 #959 (draft, at `43854e40`), `supply/supply_by_part.md`. 0.9794 is sample v0's document keep rate, applied to tokens. 1,900B (English synthetic) is a paper count |
| Training rate | measured in dry run 2: **dry run 2 shape, not the production model** (176M parameters, 1 GPU, 8 rows x 2,048 positions a step, rows right-padded) | `teams/05-architecture/results/dryrun2-1234/` `metrics.jsonl`, `summary.json`, `manifest.json`; TSAI's instruction, 29 Nov |
| Token budget | Stage 1: 20T tokens, over 30 or 60 days | 20T: TSAI (Stage 1 budget, stated in #959). 30 and 60 days: assumptions, the two scenarios in Pradeep's draft; to confirm |
| CPU stage rates | 5 stages, p1536 tokens per core-second (section 3.1) | Team 1: rehearsal (19 Nov), #898, MinHash sample run (23 Nov), #935, #1010 |
| Brief's "Team 1's tokens-per-second number" | **406K tokens/s per core** for tokenizing and writing shards | Team 1 brief task B5, #1010 (open) |
| Node | 8 GPUs; CPU boxes of 32 vCPU (the rehearsal pod) and 128 vCPU (an example) | Lab 5 brief (1 node, 8 GPUs); the main node's CPU count is not known yet (asked of TSAI) |
| Download size | 11.37 TB stored (compressed), 35 datasets | #959 `dataset_list.csv` `stored_bytes`; Nemotron-CC synthetic has no size |
| Bandwidth | 1 and 10 Gbit/s | assumptions; the node's is not known yet |

Clean, exact hashing and the download read **raw** tokens; MinHash, F2, tokenizing and the shards hold **cleaned**
tokens.

## 2. Shard count, storage and streaming (core task 2)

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

Each rate, projection and budget is an input; a measured production rate goes in with `--rate "label=tokens_per_s"`.
Tests: `python -m pytest -q support/tests/test_shard_storage.py` (8 passed).

Input sha256 `6e0a7d2868ce168d…`, run `rehearsal-38pack`, tokenizer `e6b93a93a605…`.
Part statuses: train written 48; validation not_sharded 38 (the rehearsal predates same-job validation sharding).

### 2.1 Shard count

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

### 2.2 Storage

| | train | validation | total |
|---|---:|---:|---:|
| .bin payload, uint32 (GiB) | 4.22 | 0.00 | 4.22 |
| .idx.npy document index (GiB) | 0.01 | 0.00 | 0.01 |
| **.bin + .idx.npy (GiB)** | **4.23** | **0.00** | **4.23** |
| .bin if ids were uint16 (GiB), not usable | 2.11 | 0.00 | 2.11 |

Not counted: `.docs.parquet`, `.quality_report.json`, `.dump.md` and the manifest `.json` of each shard (IDs and
counts only). They are measured on disk once corpus-v1's shard folder exists.

### 2.3 Shard listing

48 shards x 6 files + 1 `cleaning_pipeline.json` = **289 files**, flat in one folder: 1 LIST request at 1,000 keys
on an S3-compatible store. A loader plans from the 48 `.json` manifests, then reads the `.bin` and `.idx.npy` of each
shard it uses.

### 2.4 Projection: full supply (no shards yet)

| Scenario | Tokens | Shards, formula (lower bound) | .bin payload (TiB) | (TB) |
|---|---:|---:|---:|---:|
| full supply, all 38 packs, cleaned (#959 draft at 43854e40) | 7,080,800,000,000 | 105,513 | 25.8 | 28.3 |

Shards = ceil(tokens / 67,108,864); payload = 4 bytes x tokens + 1,024 bytes x shards. The count is a lower bound:
on the sample the sharder wrote 48 shards where the formula gives 17.

### 2.5 Training rate (dry run 2 shape, not the production model)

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

### 2.6 Streaming (train split of the sample)

| Rate | Tokens/s | Read MiB/s (payload) | s per mean shard | s per full 2^26 shard | h per pass over train |
|---|---:|---:|---:|---:|---:|
| dry run 2 shape, not the production model: scored tokens/s, wall clock | 1,747 | 0.007 | 13,504 | 38,410 | 180.06 |
| dry run 2 shape, not the production model: scored tokens/s, inside steps | 2,282 | 0.009 | 10,339 | 29,408 | 137.86 |

Read rate = scored tokens/s x 4 bytes (padding is not read); the index adds 8 bytes per document.

### 2.7 Token budget

| Budget | Tokens | Days | Average tokens/s | Read MB/s | Read MiB/s | Passes over the full supply |
|---|---:|---:|---:|---:|---:|---:|
| Stage 1: 20T (TSAI, #959); 30 days (assumption) | 20,000,000,000,000 | 30 | 7,716,049 | 30.9 | 29.4 | 2.82 |
| Stage 1: 20T (TSAI, #959); 60 days (assumption) | 20,000,000,000,000 | 60 | 3,858,025 | 15.4 | 14.7 | 2.82 |

Average tokens/s = tokens / (days x 86,400); read = that x 4 bytes. Passes = budget / unique tokens.

### 2.8 Start and restore burst (one node)

If each of 8 ranks opens its own full shard (256 MiB) at start or restore, a node reads **2.0 GiB** at once, and
keeping the next shard too needs **4.0 GiB** of local disk. Part-full shards need less; this is the upper bound.

## 3. CPU capacity for download, dedup hashing and tokenizing (core task 3)

```
python support/cost/cpu_capacity.py --inputs support/cost/cpu_capacity_inputs.json --json <out.json>
```

Every rate, size and assumption is in [`support/cost/cpu_capacity_inputs.json`](../support/cost/cpu_capacity_inputs.json),
each with its source. Tests: `python -m pytest -q support/tests/test_cpu_capacity.py` (4 passed); one checks that the
sample-v0 scenario gives back the core-seconds each sample-measured rate came from.

### 3.1 Measured rates (p1536 tokens per core-second)

| Stage | Brief item | Tokens/s per core | Formula | Machine | Source |
|---|---|---:|---|---|---|
| clean | download pass (read + clean) | 790,307 | 1,132,509,915 tokens / (1,433 s x 1 core) | rehearsal pod, 32 vCPU, Linux | rehearsal README (clean 1,433 s, 1,444,766 rows) |
| exact-hash dedup (B3) | dedup hashing | 13,319,641 | 11,987,677 tokens / (0.9 s x 1 core) | Apple M4, 10 cores | #898, 1% slice README (hash-only overlap 0.9 s) |
| MinHash near-dup overlap | dedup hashing | 238,323 | 1,132,509,915 tokens / (2,376 s x 2 cores) | Linux, 2 cores | MinHash sample run README (39.6 min on 2 cores, 1,395,320 documents) |
| F2 benchmark-overlap check | (same pass, Team 1) | 104,843 | 1,132,509,915 tokens / (10,802 s x 1 core) | rehearsal pod, 32 vCPU, Linux, 30 workers | #935, `f2_full_scale_v1.md` |
| tokenize + write shards | tokenization | 406,146 | 568,766,305 tokens / (116.7 s x 12 cores) | Apple M3 Pro, 12 cores | #1010 (open), B5 README (runs 1 and 2, `--workers 12`, `RAYON_NUM_THREADS=1`) |

Caveats per rate:

- **clean:** one process (clean workers came later, #767, 24 Nov), and the old cleaner `6a57276c`, not `b9e78f73`.
  The tokens are the sample's train shard tokens, a proxy for the text cleaned.
- **exact-hash dedup (B3):** the finding pass only. The hash is computed inside clean; on the 1% slice its added time
  was within run-to-run noise (#898).
- **MinHash:** the token proxy is the rehearsal's 48 train parts (the run had 47). The signature step costs about
  16 ms per code document (Pygments), so the rate depends on the share of code.
- **F2:** 30 workers on 32 vCPU share the machine; one worker alone on an Apple M6 measured 0.37M to 0.65M tokens/s
  (#935).
- **tokenize + write shards:** per core of 12, about 10.5 busy; not measured on Linux. On 19 Nov the pod's single
  writer did 657K tokens/s using the tokenizer's own threads, which is a per-machine figure, not per core.

Measured pool efficiency, F2: **52%** = (1,132,509,915 tokens / 687.7 s) / (30 workers x 104,843). On 19 Nov the
30-worker train pool ran 687.7 s; four parts ran past 600 s while the other workers had finished (#935,
`f2_full_scale_v1.md`). F2 is the only stage with a measured pool efficiency so far.

### 3.2 Full supply, all 38 packs

| Stage | Tokens in | Core-hours | Hours on 32 vCPU (best case) | Hours on 128 vCPU (best case) |
|---|---:|---:|---:|---:|
| clean | 7,229,700,000,000 | 2,541 | 79.4 | 19.9 |
| exact-hash dedup (B3) | 7,229,700,000,000 | 151 | 4.7 | 1.2 |
| MinHash near-dup overlap | 7,080,800,000,000 | 8,253 | 258 | 64.5 |
| F2 benchmark-overlap check | 7,080,800,000,000 | 18,760 | 586 | 147 |
| tokenize + write shards | 7,080,800,000,000 | 4,843 | 151 | 37.8 |
| **Total** | | **34,548** | **1,080** (45.0 days) | **270** (11.2 days) |
| Total with F2 at its measured efficiency (52%) | | | 1,613 (67.2 days) | 403 (16.8 days) |

Core-hours = tokens / (tokens per core-second x 3,600). Hours on a box = core-hours / its vCPUs: every core busy to the
end, so a lower bound on the time. The last row divides F2's hours by its measured 52% and keeps the other stages at
their best case; F2 alone is then 1,119 h (46.6 days) on 32 vCPU.

### 3.3 corpus-v1 (estimate: 2.91x sample v0 by documents)

| Stage | Tokens in | Core-hours | Hours on 32 vCPU (best case) | Hours on 128 vCPU (best case) |
|---|---:|---:|---:|---:|
| clean | 3,298,000,000 | 1.2 | 0.04 | 0.01 |
| exact-hash dedup (B3) | 3,298,000,000 | 0.07 | 0.00 | 0.00 |
| MinHash near-dup overlap | 3,298,000,000 | 3.8 | 0.12 | 0.03 |
| F2 benchmark-overlap check | 3,298,000,000 | 8.7 | 0.27 | 0.07 |
| tokenize + write shards | 3,298,000,000 | 2.3 | 0.07 | 0.02 |
| **Total** | | **16.1** | **0.50** | **0.13** |
| Total with F2 at its measured efficiency (52%) | | | 0.75 | 0.19 |

### 3.4 Sample v0 (check)

| Stage | Tokens in | Core-hours | Hours on 32 vCPU (best case) | Hours on 128 vCPU (best case) |
|---|---:|---:|---:|---:|
| clean | 1,132,509,915 | 0.40 | 0.01 | 0.00 |
| exact-hash dedup (B3) | 1,132,509,915 | 0.02 | 0.00 | 0.00 |
| MinHash near-dup overlap | 1,132,509,915 | 1.3 | 0.04 | 0.01 |
| F2 benchmark-overlap check | 1,132,509,915 | 3.0 | 0.09 | 0.02 |
| tokenize + write shards | 1,132,509,915 | 0.77 | 0.02 | 0.01 |
| **Total** | | **5.5** | **0.17** | **0.04** |

Clean, MinHash and F2 give back the core-seconds they were measured from (1,433; 4,752; 10,802). The 19 Nov rehearsal's
whole pipeline took 2 h 35 min on the 32 vCPU pod: far above the 0.17 h best case, because its overlap stage was the
older all-pairs version (5,036 s on one core) and most stages did not use all cores.

### 3.5 Download

Stored (compressed) bytes: 11.37 TB, 35 datasets. Uncompressed text: 24.43 TB.

| Bandwidth | Hours | Days |
|---|---:|---:|
| 1 Gbit/s | 25.3 | 1.1 |
| 10 Gbit/s | 2.5 | 0.1 |

Hours = bytes x 8 / bandwidth. Bandwidths are assumptions. Download uses little CPU; its cost is network time and
disk (the 11.37 TB, plus the cleaned text and the shards while the stages run).

### 3.6 Memory per stage

Measured peaks, so a box's RAM can be checked against its worker counts:

| Stage | Measured peak | Source |
|---|---|---|
| clean | about 250 MB per worker (0.4 GB for the one 19 Nov process) | `pipeline/clean.json` `_workers`; rehearsal README |
| MinHash | main process about 2 GB per 1x sample v0, growing with the corpus; each worker about 0.13 to 0.16 GiB plus its part (largest 1.5 GB on sample v0) | `pipeline/passes_design_v1.md` section 4 |
| F2 | about 1.3 to 1.4 GB per worker; 30 workers summed to 31 GB RSS on 19 Nov, which counts shared pages more than once (how much they share was not measured) | #935 `f2_full_scale_v1.md` section 3; rehearsal README |
| tokenize + write shards | 1 to 4 GB per writer on sample-v0 parts; 12 writers peaked at 6.4 GiB in total | `shards/run_shards.py` docstring; #1010 |

On a 32 vCPU box with 30 F2 workers, F2 needs up to about 31 to 42 GB. MinHash's main process is the stage that
outgrows one machine (finding 8).

## 4. Cost per million tokens (design task 5)

GPU types and prices as TSAI asked on 29 Nov: the **H100 80GB and the B200**, bf16, on-demand and spot, from a public
source, with the URL and the date next to each price. The rate is dry run 2's, measured, labelled **dry run 2 shape,
not the production model**, with the formula shown so it can be replaced.

```
python support/cost/gpu_cost.py --inputs support/cost/gpu_cost_inputs.json \
  --dryrun-metrics teams/05-architecture/results/dryrun2-1234/metrics.jsonl \
  --dryrun-summary teams/05-architecture/results/dryrun2-1234/summary.json --json <out.json>
```

Prices, their sources and the restart node-hours are in
[`support/cost/gpu_cost_inputs.json`](../support/cost/gpu_cost_inputs.json). Tests:
`python -m pytest -q support/tests/test_gpu_cost.py` (4 passed).

### 4.1 Prices (per GPU-hour, bf16)

| GPU | On-demand | Spot | Spot / on-demand | 8-GPU node-hour, on-demand | 8-GPU node-hour, spot | Statistic | Source | Page updated | Read |
|---|---:|---:|---:|---:|---:|---|---|---|---|
| H100 80GB | $3.79 | $2.38 | 63% | $30.32 | $19.04 | median per GPU-hour: on-demand over 242 configs, spot over 57; mostly SXM, some PCIe | https://getdeploying.com/gpus/nvidia-h100 | 2026-11-29 | 2026-11-30 |
| B200 | $8.54 | $4.46 | 52% | $68.32 | $35.68 | median per GPU-hour: on-demand over 85 configs (24 providers), spot over 30; mostly SXM | https://getdeploying.com/gpus/nvidia-b200 | 2026-11-29 | 2026-11-30 |

Cross-check, a second tracker (each price within 8% of the medians above):

| GPU | On-demand | Spot | Statistic | Source | Page updated | Read |
|---|---:|---:|---|---|---|---|
| H100 80GB | $4.01 | $2.40 | average per GPU-hour over 63 providers | https://www.bargo.ai/gpu/h100 | 2026-11-15 | 2026-11-30 |
| B200 | $8.28 | $4.80 | average per GPU-hour over 45 providers | https://www.bargo.ai/gpu/b200 | 2026-11-15 | 2026-11-30 |

One tracker gives the main prices, so both GPUs are priced the same way (median, same day). Single providers range
widely around these medians (for the H100 roughly $2 to $6 on-demand); the medians are a market price, not a quote.

### 4.2 Cost per million tokens (dry run 2 shape, not the production model)

| GPU | Price | Per million real tokens, wall clock | Per million real tokens, inside steps | Per million input positions, wall clock |
|---|---|---:|---:|---:|
| H100 80GB | on-demand, $3.79/GPU-h | **$0.603** | $0.461 | $0.252 |
| H100 80GB | spot, $2.38/GPU-h | **$0.378** | $0.290 | $0.158 |
| B200 | on-demand, $8.54/GPU-h | **$1.36** | $1.04 | $0.568 |
| B200 | spot, $4.46/GPU-h | **$0.709** | $0.543 | $0.297 |

Cost per million tokens = price per GPU-hour x 1,000,000 / (tokens per second per GPU x 3,600), with dry run 2's
measured rates on 1 GPU (section 2.5): real tokens over the wall clock 1,747/s, inside steps 2,282/s; input positions
over the wall clock 4,178/s. **The bold column is the one to use:** real (scored) tokens over the wall clock, what a
paid hour actually produces. Dry run 2's GPU type is not named in its record, so both GPUs get the same measured rate
and differ here only by price.

### 4.3 What a restart costs

| GPU | Price | 8-GPU node-hour | Unplanned restart (0.117 node-h) | Planned stop (0.026 node-h) |
|---|---|---:|---:|---:|
| H100 80GB | on-demand | $30.32 | $3.55 | $0.788 |
| H100 80GB | spot | $19.04 | $2.23 | $0.495 |
| B200 | on-demand | $68.32 | $7.99 | $1.78 |
| B200 | spot | $35.68 | $4.17 | $0.928 |

Restart cost = node-hours x 8 GPUs x price per GPU-hour. The node-hours are Pradeep's (#900,
[restart_cost_lab5.md](restart_cost_lab5.md) section 2): unplanned = half the measured 671 s commit spacing + MTTR +
restore; planned = finish the step + save + MTTR + restore; 1 node, dry run 2's 2,081 MiB checkpoint. They grow with the
checkpoint of a larger model.

### 4.4 When spot stops being cheaper

| GPU | Spot / on-demand | Break-even unplanned restarts per hour | Break-even planned stops per hour |
|---|---:|---:|---:|
| H100 80GB | 63% | 5.1 | 22.8 |
| B200 | 52% | 7.8 | 35.2 |

Break-even restarts per hour = (on-demand price / spot price - 1) / node-hours per restart: below it, spot plus its
restarts costs less than on-demand. Calendar time lost waiting for a spot node is not in node-hours.

## 5. Findings

Storage and streaming:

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

CPU and download:

6. **The full supply needs about 34,500 core-hours of CPU:** at least 45 days on a 32 vCPU box, 11 days on 128 vCPU,
   if every core stays busy. With F2 at its measured 52% pool efficiency, 67 and 17 days. Data preparation is a
   planning item of its own, not a side job of the GPU node.
7. **F2 is 54% of it, MinHash 24%, tokenizing 14%, clean 7%, exact hashing under 1%.** The cheapest place to save CPU
   is F2; #935 notes that moving F2 into the tokenizing pass (D2's C4) saves a copy of the text, not F2's time. Its
   pool loses about half its capacity to a few large parts finishing last, so splitting large parts (or spreading them
   over boxes, as #935 plans) is worth more than adding workers.
8. **MinHash as built does not fit the full supply in one machine's memory.** Its main process grows by about 2 GB per
   1x sample v0 (#898, `passes_design_v1.md` section 4), and the full supply is about 6,250x the sample. Team 1 notes a
   sharded main pass is needed past 10 to 12x the sample; it is not built. corpus-v1 (about 3x) fits.
9. **Download is small next to processing:** 11.37 TB is about 25 hours at 1 Gbit/s, against weeks of CPU.
10. **The rates come from four machines.** A Mac core is not a pod vCPU: one F2 worker did 0.37M to 0.65M tokens/s on
    an Apple M6 and about 105K on the pod. Per-core rates from different machines should not be mixed in one plan for
    long; corpus-v1's run gives Linux rates for every stage on one machine.
11. **The 19 Nov shard stage ran one writer.** One writer kept about 2.5 of 12 cores busy on the M3 Pro; `--workers 12`
    with `RAYON_NUM_THREADS=1` was 4.6x faster with byte-identical output (#1010). The corpus-v1 job should set
    `stages.shards.workers` to the box's cores.

Cost:

12. **A million real tokens costs $0.60 on an H100 on demand, $0.38 on spot; $1.36 and $0.71 on a B200**, at dry run 2's
    shape. Both GPUs get the same measured rate (dry run 2's GPU is not named), so the B200 looks 2.3x dearer only
    because its hour is. A B200 does more work per hour; comparing the two needs a rate measured on each.
13. **The rate, not the price, is the big unknown.** Dry run 2 ran at about 6 x 176M parameters x 4,178 positions/s =
    4.4 TFLOP/s, about 0.45% of an H100's dense bf16 peak (989 TFLOP/s; NVIDIA's H100 datasheet gives 1,979 with
    sparsity). A production-shape run should be far more efficient per token, so these costs are an upper bound for
    a model of this size; the formula takes a new rate without code changes.
14. **Spot stays cheaper unless reclaimed more than about 5 times an hour** (H100; 7.8 for the B200), or 23 and 35
    times an hour when each reclaim saves within its notice. Hardware failures are far rarer (one per node every 1,240
    to 6,335 hours, #900). What spot really costs is calendar time waiting for capacity, and a save that must finish
    within the notice (the `--signal` work in #950).

## 6. Differences from Pradeep's draft

- **Full supply:** his 6,939.2B (from #959 at `6aa37abe`) is non-Indic only; this file adds the 144.1B Indic tokens,
  since corpus-v1 shards Indic packs too (7,080.8B, at `43854e40`).
- **Training rate:** his wall-clock rate (4,113 tokens/s) differs from the 4,178 positions/s in 2.5, and his ~6,759
  scored tokens a step from the 6,851 mean here (8,365,665 / 1,221). The formulas are printed so they can be checked.
- **Tokenizing:** his draft gives "Tokenize the raw 7,085.2 B once at 105k tokens/s per core: 18,744 core-hours".
  105K tokens/s is F2's rate (#935), not tokenizing's. Tokenizing measured 406K per core (#1010), so 4,843 core-hours
  here; F2 is a separate stage of 18,760 core-hours on the cleaned 7,080.8B. All stages together: 34,548 core-hours.

## 7. To do

When corpus-v1 returns:
- Rerun both commands on its `shards_summary.json`: replace the tables in section 2, the corpus-v1 estimate in 3.3,
  and the Mac tokenizing rate with the per-part `seconds` from its summary (Linux, the job's machine).
- Measure the files the summary does not cover (`du` on the shard folder) and add them to the storage table.

Other:
- Replace dry run 2's rate with one measured per GPU type at the production model's shape (section 4.2).
- Confirm with Suresh where the prices should live. TSAI's review of #150 said "no price in the repo"; TSAI's
  29 Nov instruction asks for prices with their URL and date. They are in this doc and its inputs file for now.
- Update the full-supply projection when #959 is final.
- Confirm the run duration for the 20T budget (30 or 60 days, or another).
- Measure the new cleaner `b9e78f73` per core on a large slice (only the old cleaner's rate is measured at scale).
- The main node's CPU count and network bandwidth (asked of TSAI): replace the example box sizes and bandwidths.
- Add the Nemotron-CC synthetic download size once known (1,900B tokens, no stored size in #959).
