# Data capacity and cost: shards, storage, CPU and GPU cost

Team 07, Lab 5. Owner: Smita. Review: Suresh. Due Wed 2 Dec 2026, 7:00 AM IST. Builds on Pradeep's draft
(`pradeep-kumar-gs:g7-lab5-data-capacity`) and uses his restart costs from [restart_cost_lab5.md](restart_cost_lab5.md).

> **Status: measured on corpus-v1.** corpus-v1 (Team 1's production run, amended in #973; it includes Team 2's Indic
> packs) finished on 30 Nov. Its returned files (`pipeline_manifest.json`, `shards_summary.json`, the stage summaries and
> logs) are read from Team 1's results folder, `teams/01-data-a/jobs/results/2026-11-19-first-training/`, where the job
> request returns them; they reach main with Team 1's results PR (#1106). Until then the two tests that read them are
> skipped with that reason. `shards_summary.json` is sha256 `4165944793cbea68…`. The full supply is #959's draft; its
> totals are the same at `43854e40` and at its head `a09850ca` (30 Nov). Every rate is a measurement, named with its
> machine and source.

## 0. Summary

| Item | Value | Section |
|---|---|---|
| Shards, corpus-v1: formula against written | 55 against **103**; validation alone 1 against 33 | 2.1 |
| Storage, corpus-v1 (uint32) | **13.6 GiB** (14.6 GB) of token payload | 2.2 |
| Shards, full supply (formula, the fewest possible) | at least **105,513** | 2.2 |
| Storage, full supply (uint32) | **28.3 TB** (25.8 TiB) of token payload only: not the index, the docs parquet, or the raw and cleaned text held while the stages run | 2.2 |
| Average read rate for 20T tokens over D days | 926 / D MB/s (31 MB/s over 30 days) | 2.6 |
| Start or restore burst, per node | 2 GiB read; 4 GiB local disk | 2.7 |
| corpus-v1 processing time | 6.8 h; the shard stage alone 3.6 h (52%), with one writer | 3.3 |
| Shard stage, full supply, with one writer at corpus-v1's rate | about **287 days** | 3.3 |
| CPU, full supply, a linear estimate at corpus-v1's rates | **89,598 core-hours**: 117 days on 32 vCPU, 29 on 128. Not a schedule: 54% of it is MinHash, which as built does not fit one machine's memory at this size (finding 8). Without MinHash: **40,992 core-hours** (53 days on 32 vCPU, 13 on 128) | 3.2 |
| Download, sized datasets only (74% of tokens) | 11.37 TB stored: 25 h at 1 Gbit/s. All datasets, if Nemotron-CC synthetic compresses like the rest: about 15.4 TB, 34 h | 3.4 |
| GPU price per 8-GPU node-hour (on-demand / spot) | H100 80GB **$30.32 / $19.04**; B200 **$68.32 / $35.68** | 4.1 |
| Cost per million real tokens, dry run 2 shape (on-demand / spot) | H100 80GB **$0.60 / $0.38**; B200 **$1.36 / $0.71** | 4.2 |
| Restart cost, 8-GPU node (unplanned / planned) | H100 on-demand $3.55 / $0.79; B200 on-demand $7.99 / $1.78 | 4.3 |

## 1. Inputs

All three scripts read one inputs file, [`data_capacity_inputs.json`](../support/cost/data_capacity_inputs.json). Values
that corpus-v1's returned files hold are read from those files; the inputs file holds only what they do not (the full
supply, the token budget, prices, and the two rates corpus-v1 did not measure per core), each with its source and a
date. `python -m pytest -q teams/07-infrastructure/support/tests/test_data_capacity_inputs.py` (2 passed) fails if a
block that holds a typed value has no source or no date.

| Input | Value | Source |
|---|---|---|
| corpus-v1's returned files | `shards_summary.json` (tokens, documents, shards, per part), `pipeline_manifest.json` (seconds per stage, F2's workers), `clean_job_summary.json`, `overlap_summary.json` (wall seconds, workers, memory) | `teams/01-data-a/jobs/results/2026-11-19-first-training/` |
| Shard limit | 2^26 = 67,108,864 tokens (`settings.tokens` in the summary) | Team 1's sharder default (`shards/shard_format_v1.md`) |
| Shard format | `.bin`: 1,024-byte header + uint32 ids; `.idx.npy`: int64 per document + 1 | `teams/01-data-a/shards/shard_writer.py` (format `brahmic_u32_v2+doc_index`) |
| Vocabulary | 131,072 ids, so ids need 4 bytes | `shard_writer.py` `VOCAB` |
| Full supply | 7,229.7B raw unique p1536 tokens (non-Indic 7,085.6B + Indic 144.1B), x 0.9794 cleaned = **7,080.8B** | Team 1 #959 (draft; the same at `43854e40` and its head `a09850ca`), `supply/supply_by_part.md`. 0.9794 is sample v0's document keep rate, applied to tokens. 1,900B (English synthetic) is a paper count |
| Training rate | measured in dry run 2: **dry run 2 shape, not the production model** (176M parameters, 1 GPU, 8 rows x 2,048 positions a step, rows right-padded) | `teams/05-architecture/results/dryrun2-1234/`; TSAI's instruction, 29 Nov |
| Token budget | Stage 1: 20T tokens. The run time is not set, so read rates are given per D days | TSAI (Stage 1 budget, stated in #959) |
| CPU rates not measured per core by corpus-v1 | exact hashing (#898) and tokenizing, 406K tokens/s per core (#1010, Team 1's tokens/s number named in the brief) | section 3.1 |
| Node | 8 GPUs; CPU boxes of 32 and 128 vCPU (examples) | Lab 5 brief (1 node, 8 GPUs); the main node's CPU count is not known yet (asked of TSAI) |
| Download size | 11.37 TB stored (compressed), 35 datasets: the sized datasets only, 74% of the raw tokens | #959 `dataset_list.csv` `stored_bytes`; Nemotron-CC synthetic (1,900B tokens) has no size |
| Bandwidth | 1 and 10 Gbit/s | assumptions; the node's is not known yet |
| GPU prices | H100 80GB and B200, on-demand and spot, stated per 8-GPU node-hour; the inputs file keeps the per-GPU-hour medians they come from | section 4.1 (URL and date for each) |

Clean, exact hashing and the download read **raw** tokens; MinHash, F2, tokenizing and the shards hold **cleaned**
tokens.

## 2. Shards, storage and streaming

From the repository root:

```
python teams/07-infrastructure/support/cost/shard_storage.py
```

Tests: `python -m pytest -q teams/07-infrastructure/support/tests/test_shard_storage.py` (8 passed; the one that reads
corpus-v1's files is skipped while they are not in the repository).

Shard summary: corpus-v1, run `first-training-v1` (sha256 `4165944793cbea68…`), tokenizer `e6b93a93a605…`. Part statuses:
train written 33; validation written 33.

### 2.1 Shard count

| | train | validation | total |
|---|---:|---:|---:|
| Parts written | 33 | 33 | 66 |
| Documents | 4,021,176 | 40,958 | 4,062,134 |
| Tokens (incl. one EOS per document) | 3,614,152,087 | 37,438,072 | 3,651,590,159 |
| Formula: ceil(tokens / 67,108,864) | 54 | 1 | 55 |
| Per part: sum of ceil(part tokens / 67,108,864) | 70 | 33 | 103 |
| **Actual shards written** | **70** | **33** | **103** |
| Mean fill (tokens / (shards x limit)) | 76.9% | 1.7% | 52.8% |
| Largest / smallest shard | 67,108,825 / 7,561,455 | 6,021,313 / 156,350 | |

This table gives both shard counts, the formula ("Formula" row) and the actual ("Actual shards written" row), for
train and validation separately. Each pack's part is sharded on its own, so every part's last shard is part-full and
each of the 33 held-out parts makes one small validation shard. On the sample v0 rehearsal (19 Nov) the same effect gave
48 shards where the formula gives 17.

### 2.2 Storage

| | corpus-v1 (measured) | Full supply (estimate) |
|---|---:|---:|
| Tokens | 3,651,590,159 | 7,080,800,000,000 |
| Shards | 103 written (55 by formula) | at least 105,513 (formula) |
| .bin payload, uint32 | 13.60 GiB | 25.8 TiB (28.3 TB) |
| .idx.npy document index | 0.03 GiB | needs the document count |
| .bin if ids were uint16 (not usable) | 6.80 GiB | 12.9 TiB (14.2 TB) |

corpus-v1's column is measured from the shards it wrote; the full supply has no shards yet, so its column is estimated
from its token total. .bin = 4 bytes x tokens + 1,024 bytes x shards. The full supply's shard count is the formula's,
the fewest possible: the sharder fills shards only partly, so the real count is higher. uint16 cannot hold the 131,072
ids. Not counted: each shard's `.docs.parquet`, `.quality_report.json`, `.dump.md` and manifest `.json` (IDs and counts
only).

### 2.3 Shard listing

103 shards x 6 files + 1 `cleaning_pipeline.json` = **619 files** as the writer leaves them, flat in one folder: 1 LIST
request at 1,000 keys on an S3-compatible store. A loader plans from the 103 `.json` manifests, then reads the `.bin`
and `.idx.npy` of each shard it uses. TSAI's upload of corpus-v1 has 517: 5 files per shard (no `.dump.md`, which only
`verify_shards.py` checks) plus `cleaning_pipeline.json` and `shards_summary.json`.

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

The script reads corpus-v1's rates from its returned files: clean from `clean_job_summary.json` (clean ran as its own job
and the pipeline adopted its output), MinHash from `overlap_summary.json`, and F2 from `pipeline_manifest.json`; tokens
from `shards_summary.json`. Exact hashing and tokenizing stay typed into the inputs file with their sources: corpus-v1
found exact copies inside MinHash, and its shard stage ran one writer on the tokenizer's own threads, which gives a rate
per writer, not per core. The returned files do not give the machine's vCPU count, so corpus-v1's rates are per worker.
Tests: `python -m pytest -q teams/07-infrastructure/support/tests/test_cpu_capacity.py` (8 passed); one checks that the
corpus-v1 scenario gives back the run's own worker-seconds (skipped while corpus-v1's files are not in the repository).

### 3.1 Measured rates (p1536 tokens per worker- or core-second)

| Stage | Tokens/s per worker or core | Formula | Machine | Source |
|---|---:|---|---|---|
| clean | 813,601 | 3,651,590,159 shard tokens / (1,122.046 s x 4 workers) | TSAI's job machine | corpus-v1, `clean_job_summary.json` |
| exact-hash dedup (B3) | 13,319,641 | 11,987,677 tokens / (0.9 s x 1 core) | Apple M4, 10 cores | #898, 1% slice README (hash-only overlap 0.9 s) |
| MinHash near-dup overlap | 40,466 | 3,651,590,159 shard tokens / (5,639.9 s x 16 workers) | TSAI's job machine | corpus-v1, `overlap_summary.json` |
| F2 benchmark-overlap check | 58,660 | 3,651,590,159 shard tokens / (3,890.6 s x 16 workers) | TSAI's job machine | corpus-v1, `pipeline_manifest.json` stage f2 |
| tokenize + write shards | 406,146 | 568,766,305 tokens / (116.7 s x 12 cores) | Apple M3 Pro, 12 cores | #1010, B5 README (runs 1 and 2, `--workers 12`, `RAYON_NUM_THREADS=1`) |

Caveats per rate:

- **clean:** 4 workers, one process per part, cleaner `b9e78f73`. The run's shard tokens stand in for the text cleaned.
- **exact-hash dedup (B3):** the finding pass only, measured on the 1% slice; corpus-v1 found its exact copies inside
  MinHash (rule H1), not with this pass.
- **MinHash:** per worker: 16 workers, and the machine's vCPU count is not in the returned files (the job request asked
  for 32). With fewer than 16 vCPUs the rate per core is higher. The signature step took 5,254 of the 5,640 s; corpus-v1
  ran without #807's row ranges, which #1083 estimates would bring signing to about 2,900 s (not measured).
- **F2:** per worker over the wall clock, so workers left idle at the end of the pool are included: an effective rate,
  not a busy one. corpus-v1 returned no per-part F2 seconds. It agrees with the 19 Nov rehearsal: a busy rate of 104,846
  per worker at 52% pool efficiency gives about 54,000.
- **tokenize + write shards:** per core of 12, about 10.5 busy; not measured on Linux. corpus-v1's single writer did
  3,651,590,159 tokens in 12,798.5 s, a per-writer rate on all the machine's tokenizer threads (finding 11).

### 3.2 Full supply, all 38 packs

| Stage | Tokens in | Core-hours | Hours on 32 vCPU | Hours on 128 vCPU |
|---|---:|---:|---:|---:|
| clean | 7,229,700,000,000 | 2,468 | 77.1 | 19.3 |
| exact-hash dedup (B3) | 7,229,700,000,000 | 151 | 4.7 | 1.2 |
| MinHash near-dup overlap | 7,080,800,000,000 | 48,606 | 1,519 | 380 |
| F2 benchmark-overlap check | 7,080,800,000,000 | 33,530 | 1,048 | 262 |
| tokenize + write shards | 7,080,800,000,000 | 4,843 | 151 | 37.8 |
| **Total** | | **89,598** | **2,800** (116.7 days) | **700** (29.2 days) |
| Total without MinHash near-dup overlap | | 40,992 | 1,281 (53.4 days) | 320 (13.3 days) |

Core-hours = tokens / (tokens per worker- or core-second x 3,600). Hours on a box = core-hours / its vCPUs, with every
core working at the measured rate.

**This is a linear estimate at corpus-v1's rates, not a bound.** Some things would lower it: corpus-v1's rates count a
worker as a core, so if the machine had fewer vCPUs than workers the true core-hours are lower; and its rates already
include its pools' idle tails. Others would raise it: it leaves out H3 and dedup, apply, survivor loss, ledger and
reconcile (1,063 s, 4.3% of corpus-v1's time); it assumes MinHash grows linearly over 1,940 times more data; and the
exact-hashing and tokenizing rates are per busy core on Macs, so their hours are a lower bound.

**It is not a schedule.** As built, MinHash's main process holds every signature in one machine's memory: 11.25 GiB on
corpus-v1, about 23 TB at the full supply if it grows linearly (finding 8). A sharded main pass is not built, so 54% of
the total cannot run as built. The row without MinHash is the part that can.

### 3.3 corpus-v1: where the time went

| Stage | Seconds | Workers | Share |
|---|---:|---:|---:|
| clean (its own job) | 1,122.0 | 4 | 4.6% |
| MinHash overlap | 5,651.4 | 16 | 23.0% |
| H3 | 654.5 | | 2.7% |
| dedup, apply, survivor loss, ledger, reconcile | 408.6 | | 1.7% |
| F2 | 3,890.6 | 16 | 15.9% |
| **shards (tokenize + write)** | **12,798.5** | **1 writer** | **52.2%** |
| **Total** | **24,525.6** (6.8 h) | | |

Seconds from `pipeline_manifest.json`, except clean, which the pipeline adopted (2.6 s there) and which took 1,122.0 s
in `clean_job_summary.json`. The run stopped twice (H3, then dedup) and resumed; the manifest keeps each stage's seconds
from the attempt that ran it. In the scenario check, clean, MinHash and F2 give back their own worker-seconds exactly
(MinHash from its summary's 5,639.9 s wall).

**One writer.** The run config sets no `stages.shards.workers`, and both `run_pipeline.py` and `run_shards.py` default
to 1 writer, so corpus-v1 wrote one part at a time, with the tokenizer's threads on all the machine's cores. At that
rate, 3,651,590,159 tokens / 12,798.5 s = 285,314 tokens/s, the full supply's 7,080.8B tokens would take about
24.8 million s, **287 days**. `run_shards.py --workers N` (#823) writes N packs at once, with each tokenizer limited to
cores / N threads; on the M3 Pro, 12 writers were 4.6 times faster than one with byte-identical output (#1010). Team 1
should set `stages.shards.workers` in the next run, timed on the job machine first, as TSAI asked on #1010.

### 3.4 Download

Stored (compressed) bytes: 11.37 TB, 35 datasets; their uncompressed text is 24.43 TB (#959 `dataset_list.csv`
`text_bytes` of the same rows, in the inputs file). **These are the sized datasets only, 74% of the supply's raw
tokens.** Nemotron-CC synthetic, 1,900B of the 7,229.7B tokens (26%), is a card count with no stored size. If it
compresses like the rest, all datasets are about 15.4 TB (11.37 TB / 0.737).

| Bandwidth | Hours, sized datasets | Days | Hours, all datasets (estimate) |
|---|---:|---:|---:|
| 1 Gbit/s | 25.3 | 1.1 | 34.3 |
| 10 Gbit/s | 2.5 | 0.1 | 3.4 |

Hours = bytes x 8 / bandwidth. Bandwidths are assumptions. Download uses little CPU; its cost is network time and
disk (the 11.37 TB, plus the cleaned text and the shards while the stages run).

### 3.5 Memory per stage

Measured peaks, so a box's RAM can be checked against its worker counts:

| Stage | Measured peak | Source |
|---|---|---|
| clean | 1.0 GiB for the clean job (4 workers) | corpus-v1 `clean_job_summary.json` (`peak_rss_mib` 1,012.8) |
| MinHash | main process **11.25 GiB** (12.1 GB, after the rules step); largest of 16 workers 4.27 GiB (4.6 GB) | corpus-v1 `overlap_summary.json` (`peak_rss_mb`, which is MiB: 11,518.5 and 4,373.1) |
| F2 | about 1.3 to 1.4 GB per worker; corpus-v1 did not return it | #935 `f2_full_scale_v1.md` section 3; rehearsal README |
| tokenize + write shards | 0.7 to 3.6 GiB per part's writer process, one at a time | corpus-v1 `shards_summary.json` (`peak_rss_mb` per part, MiB: 752.7 to 3,734.9) |

MinHash's main process is the stage that outgrows one machine (finding 8). With 16 F2 workers, F2 needs up to about
21 to 22 GB.

## 4. Cost per million tokens

GPU types and prices as TSAI asked on 29 Nov: the **H100 80GB and the B200**, bf16, on-demand and spot, from a public
source, with the URL and the date next to each price. Prices are stated per 8-GPU node only, as TSAI's rule asks; the
per-GPU-hour medians they are made from stay as inputs in `data_capacity_inputs.json`. The rate is dry run 2's,
measured, labelled **dry run 2 shape, not the production model**, with the formula shown so it can be replaced.

```
python teams/07-infrastructure/support/cost/gpu_cost.py
```

Tests: `python -m pytest -q teams/07-infrastructure/support/tests/test_gpu_cost.py` (6 passed; one checks that no price is
stated per GPU).

### 4.1 Prices (per 8-GPU node-hour, bf16)

| GPU | 8-GPU node-hour, on-demand | 8-GPU node-hour, spot | Spot / on-demand | Statistic | Source | Page updated | Read |
|---|---:|---:|---:|---|---|---|---|
| H100 80GB | $30.32 | $19.04 | 63% | 8 x the median per GPU-hour: on-demand over 242 configs, spot over 57; mostly SXM, some PCIe | https://getdeploying.com/gpus/nvidia-h100 | 2026-11-29 | 2026-11-30 |
| B200 | $68.32 | $35.68 | 52% | 8 x the median per GPU-hour: on-demand over 85 configs (24 providers), spot over 30; mostly SXM | https://getdeploying.com/gpus/nvidia-b200 | 2026-11-29 | 2026-11-30 |

Cross-check, a second tracker (each price within 8% of the medians above):

| GPU | 8-GPU node-hour, on-demand | 8-GPU node-hour, spot | Statistic | Source | Page updated | Read |
|---|---:|---:|---|---|---|---|
| H100 80GB | $32.08 | $19.20 | 8 x the average per GPU-hour over 63 providers | https://www.bargo.ai/gpu/h100 | 2026-11-15 | 2026-11-30 |
| B200 | $66.24 | $38.40 | 8 x the average per GPU-hour over 45 providers | https://www.bargo.ai/gpu/b200 | 2026-11-15 | 2026-11-30 |

Node-hour = 8 x the per-GPU-hour price in the inputs file: the trackers publish per-GPU prices. One tracker gives the
main prices, so both GPUs are priced the same way (median, same day). Single providers range widely around these
medians (for an 8-GPU H100 node roughly $16 to $48 an hour on-demand); the medians are a market price, not a quote.

### 4.2 Cost per million tokens (dry run 2 shape, not the production model)

| GPU | Price | Per million real tokens, wall clock | Per million real tokens, inside steps | Per million input positions, wall clock |
|---|---|---:|---:|---:|
| H100 80GB | on-demand, $30.32/node-h | **$0.603** | $0.461 | $0.252 |
| H100 80GB | spot, $19.04/node-h | **$0.378** | $0.290 | $0.158 |
| B200 | on-demand, $68.32/node-h | **$1.36** | $1.04 | $0.568 |
| B200 | spot, $35.68/node-h | **$0.709** | $0.543 | $0.297 |

Cost per million tokens = price per node-hour x 1,000,000 / (tokens per second per node x 3,600). Tokens per second per
node = 8 x dry run 2's measured rate on 1 GPU (section 2.4): real tokens over the wall clock 1,747/s per GPU, inside
steps 2,282/s; input positions over the wall clock 4,178/s. Dry run 2 ran on 1 GPU, so this assumes 8 GPUs scale
perfectly; any scaling loss raises the cost. **The bold column is the one to use:** real (scored) tokens over the wall clock, what a
paid hour actually produces. Dry run 2's GPU type is not named in its record, so both GPUs get the same measured rate
and differ here only by price.

### 4.3 What a restart costs

| GPU | Price | 8-GPU node-hour | Unplanned restart (0.117 node-h) | Planned stop (0.026 node-h) |
|---|---|---:|---:|---:|
| H100 80GB | on-demand | $30.32 | $3.55 | $0.788 |
| H100 80GB | spot | $19.04 | $2.23 | $0.495 |
| B200 | on-demand | $68.32 | $7.99 | $1.78 |
| B200 | spot | $35.68 | $4.17 | $0.928 |

Restart cost = node-hours x price per 8-GPU node-hour. The node-hours are Pradeep's (#900,
[restart_cost_lab5.md](restart_cost_lab5.md) section 2): unplanned = half the measured 671 s commit spacing + MTTR +
restore; planned = finish the step + save + MTTR + restore; 1 node, dry run 2's 2,081 MiB checkpoint. The MTTR is
80 s from a simulation (tiny model, no download), and getting a new node is not counted. They grow with the checkpoint
of a larger model.

### 4.4 When spot stops being cheaper

| GPU | Spot / on-demand | Break-even unplanned restarts per clock hour | Break-even planned stops per clock hour |
|---|---:|---:|---:|
| H100 80GB | 63% | 3.2 | 14.3 |
| B200 | 52% | 4.1 | 18.4 |

Break-even restarts per clock hour = (1 - spot price / on-demand price) / node-hours per restart: below it, spot plus
its restarts costs less per useful hour than on-demand. r restarts an hour leave 1 - r x node-hours of useful work, so
a useful hour on spot costs spot / (1 - r x node-hours). (Counted per useful hour instead, the break-even is
(on-demand / spot - 1) / node-hours: 5.1 and 7.8.) The restart node-hours use the simulated 80 s MTTR and leave out
getting a new node (section 4.3). Calendar time lost waiting for a spot node is not in node-hours.

## 5. Findings

Shards, storage and streaming:

1. **The shard formula gives the fewest shards possible, not the count.** corpus-v1 wrote 103 shards where tokens / 2^26
   gives 55, because each pack's part is sharded on its own. The full supply's 105,513 is a lower bound for the same
   reason.
2. **Ids take 4 bytes.** The 131,072-id vocabulary is above uint16's range, which doubles storage against 2-byte ids:
   corpus-v1's payload is 13.6 GiB against 6.8.
3. **Storage capacity matters; read speed does not.** 20T tokens over even 30 days reads about 31 MB/s. The plan
   should size the capacity (28.3 TB at least for the full supply), the 2 GiB start and restore burst per node, and
   4 GiB of local disk per node.
4. **58% of dry run 2's input positions are padding.** Cost per position understates cost per real token by 2.4x, so
   costs here use real tokens, as Team 5's go/no-go throughput gate does (`lab5/go_no_go/check_gates.py`). Whether
   production rows are packed, removing most of the padding, is a question for Team 5.
5. **Validation shards are nearly empty.** corpus-v1's 37.4M validation tokens sit in 33 shards, one per held-out part,
   1.7% full on average (the largest holds 6.0M tokens). Small, but 33 more files to list, verify and open.

CPU and download:

6. **Data preparation is a planning item of its own.** At corpus-v1's rates the full supply needs about 89,600
   core-hours: 117 days on a 32 vCPU box, 29 on 128 vCPU. This is a linear estimate at corpus-v1's rates, not a bound
   (section 3.2), and far above the 34,500 the earlier sample-based rates gave. It is not a schedule either: 54% of it
   is MinHash, which as built does not run at this size (finding 8). The rest is 40,992 core-hours.
7. **MinHash is now the largest stage (54%), then F2 (37%).** On corpus-v1, MinHash did 45 documents per worker-second
   against 294 on its 2-core sample run: six times fewer. There are three possible causes: the job machine had fewer
   than 16 vCPUs, so workers shared cores; MinHash slows down at scale; or corpus-v1 ran without #807's row ranges,
   which #1083 estimates would bring signing from 5,254 s to about 2,900 s (not measured). The vCPU count (asked of
   TSAI) settles only the first. F2's effective rate matches the rehearsal: a pool that leaves about half its capacity
   idle in its last large parts.
8. **MinHash as built does not fit the full supply in one machine's memory.** corpus-v1's main process peaked at
   11.25 GiB (12.1 GB; `peak_rss_mb` is MiB, #1083), about 4 GB per sample-v0 of data (twice the 2 GB Team 1
   estimated). The full supply is about 1,940x corpus-v1: about 23 TB for the main process if it grows linearly. A
   sharded main pass is needed; it is not built.
9. **Download is small next to processing:** about a day at 1 Gbit/s, against months of CPU on one box.
10. **Clean, MinHash and F2 now come from one run on one machine.** Tokenizing (Mac) and exact hashing (Mac) do not.
    With the machine's vCPU count, corpus-v1's per-worker rates become per-core rates.
11. **The shard stage ran one writer and took half of corpus-v1's time:** 12,798.5 of 24,525.6 s, 3.6 h. The run config
    sets no `stages.shards.workers`, so it ran the default, 1. At that rate one writer would need about **287 days** for
    the full supply. On the M3 Pro one writer kept about 2.5 of 12 cores busy, and 12 writers were 4.6x faster with
    byte-identical output (#1010). Team 1 should set `stages.shards.workers` in the next run, timed on the job machine
    first, as TSAI asked on #1010.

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
    more efficient per token, so these costs are likely high. Dry run 2's GPU name is redacted, so its rate may not be
    an H100's or a B200's at all.
14. **Spot stays cheaper unless reclaimed more than about 3 times an hour** (3.2 for the H100, 4.1 for the B200, per
    clock hour). The restart cost behind it uses a simulated 80 s MTTR and leaves out getting a new node. Hardware failures
    are far rarer (one per node every 1,240 to 6,335 hours, #900). What spot really costs is calendar time waiting for
    capacity, and a save that must finish within the notice (the `--signal` work in #950).

## 6. Differences from Pradeep's draft

Two choices differ enough to change the results:

- **Tokenizing rate.** His draft gives "Tokenize the raw 7,085.2 B once at 105k tokens/s per core: 18,744
  core-hours". 105K tokens/s is F2's rate (#935), not tokenizing's. Here tokenizing uses its own measured rate, 406K
  per core (#1010): 4,843 core-hours. F2 is a separate stage of 33,530 core-hours at corpus-v1's rate, and all stages
  together need 89,598 core-hours, about five times his figure.
- **Full supply includes Indic.** His 6,939.2B (from #959 at `6aa37abe`) is non-Indic only. corpus-v1 shards the Indic
  packs too, so this file adds their 144.1B tokens: 7,080.8B cleaned (#959 at `43854e40`, unchanged at `a09850ca`).

## 7. To do

- Team 1's results PR (#1106): corpus-v1's returned files must be on main at
  `teams/01-data-a/jobs/results/2026-11-19-first-training/` for these commands to run there (they are read from that
  folder). Until then the two tests that read them are skipped.
- The job machine's vCPU count (asked of TSAI): add it as `cpu.run.vcpus`. Workers are then capped at the machine's
  cores, per-worker rates become per-core rates, and finding 7 is settled.
- F2's per-part seconds (the `.f2.json` reports): a busy rate and pool efficiency on corpus-v1, as the rehearsal had.
- A shard stage run with one writer per core on Linux: a per-core tokenizing rate from the job machine, in place of the
  Mac's.
- Replace dry run 2's rate with one measured per GPU type at the production model's shape (section 4.2).
- Prices stay in this doc and the inputs file, with their URL and date, following TSAI's 29 Nov instruction;
  `metrics/prices.yaml` stays null (Suresh, review of #1050). TSAI to confirm this is the exception to #150's "no price
  in the repo".
- Update the full-supply projection when #959 is final.
- The main node's CPU count and network bandwidth (asked of TSAI): replace the example box sizes and bandwidths.
- Add the Nemotron-CC synthetic download size once known (1,900B tokens, no stored size in #959).
