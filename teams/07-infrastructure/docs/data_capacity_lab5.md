# Data capacity and cost: shards, storage, CPU and GPU cost

Team 07, Lab 5. Owner: Smita. Review: Suresh. Due Wed 2 Dec 2026, 7:00 AM IST. Builds on Pradeep's draft
(`pradeep-kumar-gs:g7-lab5-data-capacity`) and uses his restart costs from [restart_cost_lab5.md](restart_cost_lab5.md).

> **Status: measured rates; corpus-v1 files pending.** corpus-v1 (Team 1's job, amended in #973; it includes Team 2's
> Indic packs) finished on 30 Nov. TSAI reported **103 shards (70 train, 33 validation) and 3.65B tokens** (3.61B train,
> 37.4M validation); its files are not in the repository yet. Until they are, the shard tables are from Team 1's
> **sample v0 rehearsal** (38 packs, 19 Nov), which ran the same pipeline and sharder; TSAI agreed to this placeholder.
> The full supply is #959's draft. Every rate is a measurement, named with its machine and source. When corpus-v1's
> files land, pointing the inputs file at them gives the real tables (section 7).

## 0. Summary

| Item | Value | Section |
|---|---|---|
| Shards, sample v0: formula against actual | 17 against **48** (the formula undercounts 2.8x) | 2.1 |
| Shards, corpus-v1 (reported): formula against actual | about 55 against **103**; validation alone 1 against 33 | 2.1 |
| Shards, full supply (formula, the fewest possible) | at least **105,513** | 2.2 |
| Storage, full supply (uint32) | **28.3 TB** (25.8 TiB) | 2.2 |
| Average read rate for 20T tokens over D days | 926 / D MB/s (31 MB/s over 30 days) | 2.6 |
| Start or restore burst, per node | 2 GiB read; 4 GiB local disk | 2.7 |
| CPU, full supply | **34,548 core-hours**: 45 days on 32 vCPU at best, 68 days with F2 at its measured efficiency | 3.2 |
| Download, full supply | 11.37 TB stored: 25 h at 1 Gbit/s | 3.5 |
| Cost per million real tokens, dry run 2 shape (on-demand / spot) | H100 80GB **$0.60 / $0.38**; B200 **$1.36 / $0.71** | 4.2 |
| Restart cost, 8-GPU node (unplanned / planned) | H100 on-demand $3.55 / $0.79; B200 on-demand $7.99 / $1.78 | 4.3 |

## 1. Inputs

All three scripts read one inputs file, [`data_capacity_inputs.json`](../support/cost/data_capacity_inputs.json), where
every value has its source and each value appears once. Where a Team 1 run recorded a number, the file names the run's
files and the script reads the number from them (section 3); it holds by hand only what no run records.

| Input | Value | Source |
|---|---|---|
| Shard stage summary | `shards_summary.json`, per part and per shard: documents, tokens, status | rehearsal: `teams/01-data-a/jobs/logs/2026-11-19-first-training-rehearsal-38packs/summaries/38pack/`; corpus-v1: `teams/01-data-a/jobs/results/2026-11-19-first-training/` |
| Shard limit | 2^26 = 67,108,864 tokens (`settings.tokens` in the summary) | Team 1's sharder default (`shards/shard_format_v1.md`) |
| Shard format | `.bin`: 1,024-byte header + uint32 ids; `.idx.npy`: int64 per document + 1 | `teams/01-data-a/shards/shard_writer.py` (format `brahmic_u32_v2+doc_index`) |
| Vocabulary | 131,072 ids, so ids need 4 bytes | `shard_writer.py` `VOCAB` |
| Sizes | sample v0 1.13B; corpus-v1 3.65B (reported); full supply 7,229.7B raw (non-Indic 7,085.6B + Indic 144.1B), x 0.9794 cleaned = **7,080.8B** | rehearsal `shards_summary.json`; TSAI's message in the Team 1 channel, 30 Nov (files pending); Team 1 #959 (draft, at `43854e40`), `supply/supply_by_part.md`. 0.9794 is sample v0's document keep rate, applied to tokens. 1,900B (English synthetic) is a paper count |
| Training rate | measured in dry run 2: **dry run 2 shape, not the production model** (176M parameters, 1 GPU, 8 rows x 2,048 positions a step, rows right-padded) | `teams/05-architecture/results/dryrun2-1234/` `metrics.jsonl`, `summary.json`, `manifest.json`; TSAI's instruction, 29 Nov |
| Token budget | Stage 1: 20T tokens. The run time is not set, so read rates are given per D days | TSAI (Stage 1 budget, stated in #959) |
| CPU stage rates | 5 stages, p1536 tokens per core-second (section 3.1) | Team 1: rehearsal (19 Nov), #898, MinHash sample run (23 Nov), #935, #1010 |
| Team 1's tokens/s number (named in the Lab 5 brief) | **406K tokens/s per core** for tokenizing and writing shards | #1010 |
| Node | 8 GPUs; CPU boxes of 32 vCPU (the rehearsal pod) and 128 vCPU (an example) | Lab 5 brief (1 node, 8 GPUs); the main node's CPU count is not known yet (asked of TSAI) |
| Download size | 11.37 TB stored (compressed), 35 datasets | #959 `dataset_list.csv` `stored_bytes`; Nemotron-CC synthetic has no size |
| Bandwidth | 1 and 10 Gbit/s | assumptions; the node's is not known yet |
| GPU prices | H100 80GB and B200, on-demand and spot, per GPU-hour | section 4.1 (URL and date for each) |

Clean, exact hashing and the download read **raw** tokens; MinHash, F2, tokenizing and the shards hold **cleaned**
tokens.

## 2. Shards, storage and streaming

From the repository root:

```
python teams/07-infrastructure/support/cost/shard_storage.py
python teams/07-infrastructure/support/cost/shard_storage.py --summary <corpus-v1>/shards_summary.json --label corpus-v1
```

The first line uses the sample v0 summary named in the inputs file; the second is for corpus-v1 when it returns. Tests:
`python -m pytest -q teams/07-infrastructure/support/tests/test_shard_storage.py` (8 passed).

Shard summary: `rehearsal-38pack` (sha256 `6e0a7d2868ce168d…`), tokenizer `e6b93a93a605…`. Part statuses: train written
48; validation not_sharded 38 (the rehearsal predates same-job validation sharding).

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
parts. corpus-v1 shards them as validation in the same job (#973), so its run fills that column.

corpus-v1, as reported by TSAI on 30 Nov (to be replaced by its `shards_summary.json`):

| | train | validation | total |
|---|---:|---:|---:|
| Tokens | 3.61B | 37.4M | 3.65B |
| Formula: ceil(tokens / 67,108,864) | about 54 | 1 | about 55 |
| **Actual shards written** | **70** | **33** | **103** |

The token counts are rounded, so the formula counts may be off by one. Validation shows the per-part effect most: 33
held-out parts give 33 shards for 37.4M tokens, about 1.7% full on average.

### 2.2 Storage

| | Sample v0 (measured) | Full supply (estimate) |
|---|---:|---:|
| Tokens | 1,132,509,915 | 7,080,800,000,000 |
| Shards | 48 written (17 by formula) | at least 105,513 (formula) |
| .bin payload, uint32 | 4.22 GiB | 25.8 TiB (28.3 TB) |
| .idx.npy document index | 0.01 GiB | needs the document count |
| .bin if ids were uint16 (not usable) | 2.11 GiB | 12.9 TiB (14.2 TB) |

The sample's column is measured from the 48 shards it wrote; the full supply has no shards yet, so its column is
estimated from its token total. .bin = 4 bytes x tokens + 1,024 bytes x shards. The full supply's shard count is the
formula's, the fewest possible: the sharder fills shards only partly, so the real count is higher. uint16 cannot hold
the 131,072 ids. Not counted: each shard's `.docs.parquet`, `.quality_report.json`, `.dump.md` and manifest `.json` (IDs
and counts only); they are measured on disk once corpus-v1's shard folder exists.

### 2.3 Shard listing

48 shards x 6 files + 1 `cleaning_pipeline.json` = **289 files**, flat in one folder: 1 LIST request at 1,000 keys
on an S3-compatible store. A loader plans from the 48 `.json` manifests, then reads the `.bin` and `.idx.npy` of each
shard it uses.

### 2.4 Training rate (dry run 2 shape, not the production model)

1,221 steps, 4,788.2 s wall clock, 16,384 input positions a step; 41.8% of positions are scored tokens (row fill).

| Rate | Tokens/s | Formula |
|---|---:|---|
| Real (scored) tokens/s, wall clock | 1,747 | 8,365,665 scored tokens / 4,788.2 s wall |
| Real (scored) tokens/s, inside steps | 2,282 | median over 1,220 steps of scored_tokens / step_ms x 1000 |
| Input positions/s, wall clock | 4,178 | 20,004,864 positions / 4,788.2 s wall |
| Input positions/s, inside steps | 5,443 | median over 1,220 steps of input_positions / step_ms x 1000 |

Real (scored) tokens are read from the shards, predicted and counted in the loss (`train_week2.py`: targets that are
not -100). Input positions add the right padding that fills each row; it is made in memory, not read. Wall clock
includes evaluations and saves, which a node-hour also pays for. Step 1 is left out of the medians (warm-up).

### 2.5 Streaming

Rates: dry run 2 shape, not the production model.

| Rate | Tokens/s | Read MiB/s | Hours to read one full shard |
|---|---:|---:|---:|
| real tokens, wall clock | 1,747 | 0.007 | 10.7 |
| real tokens, inside steps | 2,282 | 0.009 | 8.2 |

Read MiB/s = real tokens/s x 4 bytes (padding is not read; the index adds 8 bytes per document). Hours per full shard =
67,108,864 tokens / tokens/s: how long a rank has to get its next shard ready.

### 2.6 Token budget

Stage 1, 20T tokens (TSAI's Stage 1 budget, stated in #959): trained over D days, it reads on average
**925.9 / D MB/s** (30.9 MB/s over 30 days). That is 2.82 passes over the full supply.

Read rate = tokens x 4 bytes / (D x 86,400 s). Passes = budget / unique tokens.

### 2.7 Start and restore burst (one node)

If each of 8 ranks opens its own full shard (256 MiB) at start or restore, a node reads **2.0 GiB** at once, and
keeping the next shard too needs **4.0 GiB** of local disk. Part-full shards need less; this is the upper bound.

## 3. CPU capacity: download, dedup hashing and tokenizing

```
python teams/07-infrastructure/support/cost/cpu_capacity.py
```

Where a Team 1 run measured a stage, the script reads its rate from the run's own files: seconds per stage from
`pipeline_manifest.json`, tokens from `shards_summary.json`, and F2's worker-seconds per part from `f2_part_seconds.csv`
(the inputs file names the run). Today the run is the sample v0 rehearsal, which measured clean and F2. Its overlap
stage was the older all-pairs version and its shard stage ran one writer on the tokenizer's own threads, so MinHash and
tokenizing come from Team 1's separate runs, typed into the inputs file with their sources; exact hashing too, as #898
did not commit its run files. The script can already read MinHash (overlap seconds x its workers, from the settings
file the run names) and the shard stage (each part's writer seconds x its tokenizer threads, from `shards_summary.json`)
from corpus-v1's files; the inputs file holds the entries to switch to. A run's manifest records the worker count only
for F2, so the other stages' workers come from the run's settings, capped at the machine's vCPUs. Tests:
`python -m pytest -q teams/07-infrastructure/support/tests/test_cpu_capacity.py` (6 passed).

### 3.1 Measured rates (p1536 tokens per core-second)

| Stage | Tokens/s per core | Formula | Machine | Source |
|---|---:|---|---|---|
| clean | 790,197 | 1,132,509,915 shard tokens / (1,433.2 s x 1 core) (`pipeline_manifest.json` stage clean; 1 worker from the inputs file) | rehearsal pod, 32 vCPU, Linux | sample v0 rehearsal, 19 Nov: clean stage seconds |
| exact-hash dedup (B3) | 13,319,641 | 11,987,677 tokens / (0.9 s x 1 core) | Apple M4, 10 cores | #898, 1% slice README (hash-only overlap 0.9 s) |
| MinHash near-dup overlap | 238,323 | 1,132,509,915 tokens / (2,376 s x 2 cores) | Linux, 2 cores | MinHash sample run README and log (first full run: 39.6 min on 2 cores, 1,395,320 documents) |
| F2 benchmark-overlap check | 104,846 | 1,132,509,915 train shard tokens / 10,801.7 worker-seconds (train parts of `f2_part_seconds.csv`) | rehearsal pod, 32 vCPU, Linux | sample v0 rehearsal, 19 Nov; #935 reads the same files |
| tokenize + write shards | 406,146 | 568,766,305 tokens / (116.7 s x 12 cores) | Apple M3 Pro, 12 cores | #1010, B5 README (runs 1 and 2, `--workers 12`, `RAYON_NUM_THREADS=1`) |

Caveats per rate:

- **clean:** one process (clean workers came later, #767, 24 Nov; the manifest does not record it, so the inputs file
  gives 1 worker), and the old cleaner `6a57276c`, not `b9e78f73`. The tokens are the run's shard tokens, a proxy for
  the text cleaned.
- **exact-hash dedup (B3):** the finding pass only. The hash is computed inside clean; on the 1% slice its added time
  was within run-to-run noise (#898).
- **MinHash:** the token proxy is the rehearsal's 48 train parts (the run had 47). The signature step costs about
  16 ms per code document (Pygments), so the rate depends on the share of code.
- **F2:** 30 workers on 32 vCPU share the machine; one worker alone on an Apple M6 measured 0.37M to 0.65M tokens/s
  (#935).
- **tokenize + write shards:** per core of 12, about 10.5 busy; not measured on Linux.

Measured pool efficiency, F2: **52%** = 11,161.8 worker-seconds (all parts) / (30 workers x 719.3 s wall,
`pipeline_manifest.json` stage f2). A few large parts kept running after the other workers had finished (#935).
F2 is the only stage with a measured pool efficiency so far.

### 3.2 Full supply, all 38 packs

| Stage | Tokens in | Core-hours | Hours on 32 vCPU (best case) | Hours on 128 vCPU (best case) |
|---|---:|---:|---:|---:|
| clean | 7,229,700,000,000 | 2,541 | 79.4 | 19.9 |
| exact-hash dedup (B3) | 7,229,700,000,000 | 151 | 4.7 | 1.2 |
| MinHash near-dup overlap | 7,080,800,000,000 | 8,253 | 258 | 64.5 |
| F2 benchmark-overlap check | 7,080,800,000,000 | 18,760 | 586 | 147 |
| tokenize + write shards | 7,080,800,000,000 | 4,843 | 151 | 37.8 |
| **Total** | | **34,548** | **1,080** (45.0 days) | **270** (11.2 days) |
| Total with F2 at its measured efficiency (52%) | | | 1,627 (67.8 days) | 407 (16.9 days) |

Core-hours = tokens / (tokens per core-second x 3,600). Hours on a box = core-hours / its vCPUs: every core busy to the
end, so a lower bound on the time. The last row divides F2's hours by its measured 52% and keeps the other stages at
their best case; F2 alone is then 1,133 h (47.2 days) on 32 vCPU.

### 3.3 corpus-v1 (reported: 3.65B tokens)

| Stage | Tokens in | Core-hours | Hours on 32 vCPU (best case) | Hours on 128 vCPU (best case) |
|---|---:|---:|---:|---:|
| clean | 3,650,000,000 | 1.3 | 0.04 | 0.01 |
| exact-hash dedup (B3) | 3,650,000,000 | 0.08 | 0.00 | 0.00 |
| MinHash near-dup overlap | 3,650,000,000 | 4.3 | 0.13 | 0.03 |
| F2 benchmark-overlap check | 3,650,000,000 | 9.7 | 0.30 | 0.08 |
| tokenize + write shards | 3,650,000,000 | 2.5 | 0.08 | 0.02 |
| **Total** | | **17.8** | **0.56** | **0.14** |
| Total with F2 at its measured efficiency (52%) | | | 0.84 | 0.21 |

Shard tokens stand in for raw tokens, as for sample v0. When corpus-v1's files land, its own stage seconds replace
these projections: a measured run, on one Linux machine, for every stage.

### 3.4 Sample v0 (check)

| Stage | Tokens in | Core-hours | Hours on 32 vCPU (best case) | Hours on 128 vCPU (best case) |
|---|---:|---:|---:|---:|
| clean | 1,132,509,915 | 0.40 | 0.01 | 0.00 |
| exact-hash dedup (B3) | 1,132,509,915 | 0.02 | 0.00 | 0.00 |
| MinHash near-dup overlap | 1,132,509,915 | 1.3 | 0.04 | 0.01 |
| F2 benchmark-overlap check | 1,132,509,915 | 3.0 | 0.09 | 0.02 |
| tokenize + write shards | 1,132,509,915 | 0.77 | 0.02 | 0.01 |
| **Total** | | **5.5** | **0.17** | **0.04** |

Clean and F2 give back the run's own core-seconds (1,433.2 and 10,801.7), and MinHash its sample run's (4,752). The 19
Nov rehearsal's whole pipeline took 2 h 35 min on the 32 vCPU pod: far above the 0.17 h best case, because its overlap
stage was the older all-pairs version (5,036 s on one core) and most stages did not use all cores.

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

## 4. Cost per million tokens

GPU types and prices as TSAI asked on 29 Nov: the **H100 80GB and the B200**, bf16, on-demand and spot, from a public
source, with the URL and the date next to each price. The rate is dry run 2's, measured, labelled **dry run 2 shape,
not the production model**, with the formula shown so it can be replaced.

```
python teams/07-infrastructure/support/cost/gpu_cost.py
```

Tests: `python -m pytest -q teams/07-infrastructure/support/tests/test_gpu_cost.py` (5 passed).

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
measured rates on 1 GPU (section 2.4): real tokens over the wall clock 1,747/s, inside steps 2,282/s; input positions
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

Shards, storage and streaming:

1. **The shard formula gives the fewest shards possible, not the count.** On the sample it gives 17; the sharder wrote
   48, because it writes each pack's part into its own shards (35% full on average). corpus-v1 confirms it: about 55
   by the formula, 103 written (reported). The full supply's 105,513 is a lower bound for the same reason.
2. **Ids take 4 bytes.** The 131,072-id vocabulary is above uint16's range, which doubles storage against 2-byte ids.
3. **Storage capacity matters; read speed does not.** 20T tokens over even 30 days reads about 31 MB/s. The plan
   should size the capacity (28.3 TB at least for the full supply), the 2 GiB start and restore burst per node, and
   4 GiB of local disk per node.
4. **58% of dry run 2's input positions are padding.** Cost per position understates cost per real token by 2.4x, so
   costs here use real tokens, as Team 5's go/no-go throughput gate does (`lab5/go_no_go/check_gates.py`). Whether
   production rows are packed, removing most of the padding, is a question for Team 5.
5. **Validation shards are nearly empty.** corpus-v1 wrote its 37.4M validation tokens as 33 shards, one per held-out
   part, about 1.7% full (reported). Small, but 33 more files to list, verify and open.

CPU and download:

6. **Data preparation is a planning item of its own.** The full supply needs about 34,500 core-hours: 45 to 68 days on a
   32 vCPU box, not a side job of the GPU node.
7. **F2 is over half of it.** Its pool lost half its capacity to a few large parts finishing last, so splitting large
   parts (or spreading them over boxes, as #935 plans) helps more than adding workers. Moving F2 into the tokenizing
   pass saves a copy of the text, not F2's time (#935).
8. **MinHash as built does not fit the full supply in one machine's memory.** Its main process grows about 2 GB per
   sample-v0 of data, and the full supply is about 6,250x the sample. Team 1 notes a sharded main pass is needed past
   10 to 12x the sample; it is not built. corpus-v1 (about 3x) fits.
9. **Download is small next to processing:** about a day at 1 Gbit/s, against weeks of CPU.
10. **The rates come from four machines.** A Mac core is not a pod vCPU: one F2 worker did 0.37M to 0.65M tokens/s on
    an Apple M6 and about 105K on the pod. corpus-v1's run gives Linux rates for every stage on one machine.
11. **Run the shard stage with one writer per core.** On 19 Nov it ran one writer; on the M3 Pro one writer kept about
    2.5 of 12 cores busy, and 12 writers were 4.6x faster with byte-identical output (#1010). The corpus-v1 job should
    set `stages.shards.workers` to the box's cores.

Cost:

12. **The B200 looks dearer only because both GPUs get the same rate.** Dry run 2's GPU is not named, so both get its
    rate and differ only by price. Per peak FLOP they are close: dense bf16 is 2,250 TFLOP/s per B200 (NVIDIA's HGX page,
    https://www.nvidia.com/en-us/data-center/hgx/: 36 PFLOPS for 8 GPUs, sparse; "Dense is ½ sparse spec shown") against
    989.5 per H100 SXM, 2.27x, while its price is 2.25x on demand and 1.87x on spot. At the same efficiency, a token would
    cost about the same on demand and about 18% less on a B200 on spot. Comparing the two properly needs a rate measured
    on each.
13. **The rate, not the price, is the big unknown.** Dry run 2 ran at about 6 x 176M parameters x 4,178 positions/s =
    4.4 TFLOP/s, about 0.45% of an H100 SXM's dense bf16 peak: 989.5 TFLOP/s, half the 1,979 "with sparsity" on NVIDIA's
    H100 page (https://www.nvidia.com/en-us/data-center/h100/, read 30 Nov 2026). A production-shape run should be far
    more efficient per token, so these costs are an upper bound for a model of this size.
14. **Spot stays cheaper unless reclaimed more than about 5 times an hour** (H100; 7.8 for the B200). Hardware failures
    are far rarer (one per node every 1,240 to 6,335 hours, #900). What spot really costs is calendar time waiting for
    capacity, and a save that must finish within the notice (the `--signal` work in #950).

## 6. Differences from Pradeep's draft

Two choices differ enough to change the results:

- **Tokenizing rate.** His draft gives "Tokenize the raw 7,085.2 B once at 105k tokens/s per core: 18,744
  core-hours". 105K tokens/s is F2's rate (#935), not tokenizing's. Here tokenizing uses its own measured rate, 406K
  per core (#1010): 4,843 core-hours. F2 is a separate stage of 18,760 core-hours, and all stages together need 34,548
  core-hours, about twice his figure.
- **Full supply includes Indic.** His 6,939.2B (from #959 at `6aa37abe`) is non-Indic only. corpus-v1 shards the Indic
  packs too, so this file adds their 144.1B tokens: 7,080.8B cleaned (#959 at `43854e40`).

## 7. To do

When corpus-v1's files are in the repository (TSAI posts the download path and manifests):
- In `data_capacity_inputs.json`, point `shards.summary` at its `shards_summary.json` and rerun `shard_storage.py`:
  section 2 gets the real shard count, storage and validation column. Replace the reported numbers in 2.1 and 3.3.
- Point `cpu.run` at its `pipeline_manifest.json` and `shards_summary.json`, and set its `vcpus` and F2's per-part
  seconds file. For MinHash and tokenizing, replace the typed-in rate with the `_from_run_for_corpus_v1` entry beside it,
  with the worker counts from its run config (asked of TSAI). Every CPU rate then comes from one Linux run (finding 10).
- Measure the files the summary does not cover (`du` on the shard folder) and add them to the storage table.

Other:
- Replace dry run 2's rate with one measured per GPU type at the production model's shape (section 4.2).
- Confirm with Suresh where the prices should live. TSAI's review of #150 said "no price in the repo"; TSAI's
  29 Nov instruction asks for prices with their URL and date. They are in this doc and the inputs file for now.
- Update the full-supply projection when #959 is final.
- Measure the new cleaner `b9e78f73` per core on a large slice (only the old cleaner's rate is measured at scale).
- The main node's CPU count and network bandwidth (asked of TSAI): replace the example box sizes and bandwidths.
- Add the Nemotron-CC synthetic download size once known (1,900B tokens, no stored size in #959).
