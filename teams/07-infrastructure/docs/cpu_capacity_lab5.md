# CPU capacity for download, dedup hashing and tokenizing (Lab 5, core task 3; CPU part of design task 5)

Owner: Smita (Team 07). Review: Suresh. Due Wed 2 Dec 2026, 7:00 AM IST. Companion to
[shard_storage_lab5.md](shard_storage_lab5.md) (shard count, storage, streaming).

> **Status: measured rates, projected sizes.** Every rate below is a Team 1 measurement (tokens / (seconds x cores)),
> named with its machine and source. The corpus sizes are projections: corpus-v1 has not returned, and the full supply
> is #959's draft. When corpus-v1's `shards_summary.json` lands, its per-part `seconds` (recorded since #823) give a
> tokenizing rate on the job's own Linux machine; it replaces the Mac rate in `cpu_capacity_inputs.json`.

## 1. Inputs

All inputs are in [`support/cost/cpu_capacity_inputs.json`](../support/cost/cpu_capacity_inputs.json), each with its source.

| Input | Value | Source |
|---|---|---|
| Stage rates | 5 stages, p1536 tokens per core-second (section 3.1) | Team 1: rehearsal (19 Nov), #898, MinHash sample run (23 Nov), #935, #1010 |
| Brief's "Team 1's tokens-per-second number" | **406K tokens/s per core** for tokenizing and writing shards | Team 1 brief task B5, #1010 (open) |
| Sizes | sample v0 1.13B; corpus-v1 about 3.3B (estimate); full supply 7,229.7B raw, 7,080.8B cleaned | rehearsal; TSAI's corpus-v1 sizing (4,208,197 documents); #959 draft at `43854e40` |
| Box sizes | 32 vCPU (the rehearsal pod) and 128 vCPU (an example) | the main node's CPU count is not known yet (asked of TSAI) |
| Download size | 11.37 TB stored (compressed), 35 datasets | #959 `dataset_list.csv` `stored_bytes`; Nemotron-CC synthetic (1,900B tokens, card count) has no size |
| Bandwidth | 1 and 10 Gbit/s | assumptions; the node's is not known yet |

Clean, exact hashing and the download read **raw** tokens; MinHash, F2 and tokenizing read **cleaned** tokens
(raw x 0.9794, #959).

## 2. Command

```
python support/cost/cpu_capacity.py --inputs support/cost/cpu_capacity_inputs.json --json <out.json>
```

Tests: `python -m pytest -q support/tests/test_cpu_capacity.py` (4 passed). One test checks that the sample-v0 scenario
gives back the core-seconds each sample-measured rate came from.

## 3. Results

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
outgrows one machine (finding 3).

## 4. Findings

1. **The full supply needs about 34,500 core-hours of CPU:** at least 45 days on a 32 vCPU box, 11 days on 128 vCPU,
   if every core stays busy. With F2 at its measured 52% pool efficiency, 67 and 17 days. Data preparation is a
   planning item of its own, not a side job of the GPU node.
2. **F2 is 54% of it, MinHash 24%, tokenizing 14%, clean 7%, exact hashing under 1%.** The cheapest place to save CPU
   is F2; #935 notes that moving F2 into the tokenizing pass (D2's C4) saves a copy of the text, not F2's time. Its
   pool loses about half its capacity to a few large parts finishing last, so splitting large parts (or spreading them
   over boxes, as #935 plans) is worth more than adding workers.
3. **MinHash as built does not fit the full supply in one machine's memory.** Its main process grows by about 2 GB per
   1x sample v0 (#898, `passes_design_v1.md` section 4), and the full supply is about 6,250x the sample. Team 1 notes a
   sharded main pass is needed past 10 to 12x the sample; it is not built. corpus-v1 (about 3x) fits.
4. **Download is small next to processing:** 11.37 TB is about 25 hours at 1 Gbit/s, against weeks of CPU.
5. **The rates come from four machines.** A Mac core is not a pod vCPU: one F2 worker did 0.37M to 0.65M tokens/s on an
   Apple M6 and about 105K on the pod. Per-core rates from different machines should not be mixed in one plan for
   long; corpus-v1's run gives Linux rates for every stage on one machine.
6. **The 19 Nov shard stage ran one writer.** One writer kept about 2.5 of 12 cores busy on the M3 Pro; `--workers 12`
   with `RAYON_NUM_THREADS=1` was 4.6x faster with byte-identical output (#1010). The corpus-v1 job should set
   `stages.shards.workers` to the box's cores.

## 5. Differences from Pradeep's draft

His draft gives "Tokenize the raw 7,085.2 B once at 105k tokens/s per core: 18,744 core-hours". 105K tokens/s is F2's
rate (#935), not tokenizing's. Tokenizing measured 406K per core (#1010), so 4,843 core-hours here; F2 is a separate
stage of 18,760 core-hours on the cleaned 7,080.8B (Indic included). All stages together: 34,548 core-hours.

## 6. To do

- When corpus-v1 returns: replace its estimate with the real tokens, and the Mac tokenizing rate with the per-part
  `seconds` from its `shards_summary.json` (Linux, the job's machine).
- Measure the new cleaner `b9e78f73` per core on a large slice (only the old cleaner's rate is measured at scale).
- The main node's CPU count and network bandwidth (asked of TSAI): replace the example box sizes and bandwidths.
- Add the Nemotron-CC synthetic download size once known (1,900B tokens, no stored size in #959).
