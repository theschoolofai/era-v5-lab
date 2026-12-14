# T01: streamed pipeline rehearsal on one worker machine (from 13 Dec 2026)

Team 1 runs the streamed data path end to end on small packs, on one worker machine, to check that queue, stream, store
and Data A's finish steps work together on real data, and to measure the stream's cost per stage. This log records
each run, what passed, what failed, and the PR that fixes each failure. It is updated as runs finish.

## Setup

| | |
|---|---|
| Machine | one worker: 16 vCPU (x86-64), 32 GB RAM, 300 GB SSD (250 MB/s), Linux with glibc 2.39 |
| Code | upstream main `0863fad3` |
| Python | 3.12 venv, `teams/01-data-a/pipeline/requirements_worker_top1m.txt` plus `boto3` (finding 3) |
| Dictionary, encoder, byte table | TSAI's indic3 archive of 8 Dec, unpacked by hand and checked as `worker_bootstrap_top1m.sh` checks it (finding 4): encoder sha256 `f88045b1…`, the dictionary's SHA256SUMS, `dictionary_sha256` `12940dda…`, byte table pin `5e8ba010…` and its three files, and the golden ids |
| Preflight | `registry/preflight.py --role cpu-worker`: artifacts ok; ok after `boto3` |
| Store | local folder (`"s3": null` in the finish config), MinHash off (the v1.4 run of record) |

## Runs

| Run | What | Result |
|---|---|---|
| E2E-1 stream | `run_second_pack.sh`, `PACK=ind-sa-fw2` (one Hub file of 88,005,869 bytes), 1 worker, 16 encoder threads | **Pass**, exit 0 in 187 s: 21,453 rows in, 20,808 written, 35,254,762 tokens, 1 shard, 188,528 tokens/s, store 219 MB, verify: no problems |
| E2E-1 finish | `finish_data_a.py` on that store | **Fail** on main at step 1, `store_check` (finding 1). **Complete** with #1949 |
| E2E-2 stream | `make-queue --pack ind-sa-fw2 --pack ind-or-fw2 --split-bytes 134217728` (12 parts: the same file, and 11 sub-parts of a 1,373,319,465-byte file), `start_workers.sh start 2` (8 encoder threads each) | **Pass**: 12 of 12 parts done, 0 failed, 0 stage timeouts. Worker 1: 5 parts in 1,439 s; worker 2: 7 parts in 1,537 s. 1,319,641 rows in, 1,318,996 written, 455,702,308 tokens, 12 shards: about 296,000 tokens/s for the machine |
| E2E-2 finish | `finish_data_a.py` on that store | **Fail** on main at `store_check`, 12 of 12 parts (finding 1). **Complete** with #1949 |
| E2E-2 composition | the dashboard adapter of #1896 (`adapt_stream_composition.py`) on that store, with `--queue`, the finish receipt and `--dry-run` | **Pass**, exit 0: 2 rows equal to the sums of the 12 done markers, `ind-or-fw2` 1,298,188 documents in and kept, 420,447,546 tokens; `ind-sa-fw2` 21,453 in, 20,808 kept, 35,254,762 tokens |
| A: one large part | `run_second_pack.sh`, `PACK=ind-hi-fw2`, `data/hin_Deva/train/000_00000.parquet` (4,841,503,429 bytes, 2,910,000 rows), whole | **Fail**, `rc 3` after 4,236 s: the clean stage stopped at a repeated doc_id after 63 minutes (finding 5). Fixed by #1963 |
| D: encoder threads | the shards stage alone (`run_shards.py`, the production arguments) on one cleaned `en-fineweb-edu` part, 110,789,244 tokens, at 1, 2, 4, 8 and 16 threads | **Done**: see "Encoder threads" below |
| F and G: cost per lane | `bench_sign_cost.py` (#1803) on one converted part per lane, 1 encoder thread, MinHash off and on; six packs in parallel (CPU seconds, not wall) | **Done**, with a local copy of the benchmark (finding 6): see "Cost per lane" below |
| E: workers per node | `start_workers.sh start N` for N = 1, 4, 8, 16, on a queue of 2N `math-finemath` sub-parts (`--split-bytes 134217728`), the v1.4 stages, `VCPU / N` encoder threads per worker (16, 4, 2, 1) | **Done**: 2, 8, 16 and 32 parts, 0 failed, 0 stage timeouts. See "Workers per node" below |
| A2: the same file split | run A's file as 37 sub-parts (`--split-bytes 134217728`), `start_workers.sh start 8` (2 encoder threads each), on main | **Pass**: 37 of 37 parts done in 1,981 s, 0 failed, 0 stage timeouts; 2,910,000 rows in, 2,810,234 kept, 1,270,590,745 tokens. The two copies of finding 5's text fell into different sub-parts. Its queue first hit finding 9 |
| C: many small parts | the 30 smallest `cadj-commits` files (71,999 bytes in all), 1 worker, alongside A2 | **Pass**: 30 of 30 done, 0 failed; a part every 7 to 10 s |
| B, A again | one medium part; A with #1963 | optional |

The finish's other steps are skipped by design in these runs: R2b and the reconcile steps with MinHash off, the S3
read-back with `"s3": null`. `verify_shards.py --final` passed on every sampled part (one per pack).

## Run A by stage

From `pidstat` every 5 s (`evidence/A/stages_from_pidstat.csv`, run A's own processes only; the part conversions for F
and G overlapped its last 8 minutes on other cores):

| Process | Wall | CPU | Peak memory |
|---|---|---|---|
| worker (`stream_v1 run`): download 4.84 GB at up to 129 MB/s, then waits | 69 min (download about 1.4 min) | 14 s | 34 MB |
| part stage (`hub_to_part_v1`) | 260 s | 268 s | 1.2 GB |
| clean stage (`clean_job`), stopped at row 2,080,179 of 2,910,000 | 3,805 s | 3,815 s | 0.7 GB |

One part keeps one core busy through download, convert and clean; the other 15 are idle until the shards stage. A
node is filled by running more workers, not by one worker (run E).

## Encoder threads (run D)

| Threads | Wall | CPU (user + sys) | Cores used | Tokens/s | Speed-up |
|---|---|---|---|---|---|
| 1 | 327 s | 231 s | 0.71 | 338,000 | 1.00x |
| 2 | 277 s | 230 s | 0.83 | 400,000 | 1.18x |
| 4 | 252 s | 230 s | 0.91 | 440,000 | 1.30x |
| 8 | 240 s | 229 s | 0.95 | 461,000 | 1.36x |
| 16 | 238 s | 229 s | 0.96 | 466,000 | 1.38x |

The stage costs about 230 CPU seconds (about 483,000 tokens per CPU-second) whatever the thread count, never uses more
than one core, and peaks at 1.7 GB. Threads buy at most 1.4x, as `teams/02-data-b/pipeline/RATES.md` measured on
another machine (1.5x at 8): plan one core per worker for this stage. `evidence/D/` holds the five `time -v` reports.

## Cost per lane (runs F and G)

One converted part per lane, cleaned with MinHash off and on and then sharded at one encoder thread
(`evidence/FG/lanes.csv`; each pack's `results.json`). Core-hours per 1T tokens = (clean + shards CPU seconds) / tokens
x 10^12 / 3600; the part stage is not included (run A: about 268 CPU seconds for 2.9M rows).

| Lane | Pack | Rows in / kept | Tokens | Clean CPU s, off / on | Slowdown | Shards CPU s | Core-h per 1T, off | on | Class table |
|---|---|---|---|---|---|---|---|---|---|
| English | en-fineweb-edu | 194,748 / 193,790 | 110,789,244 | 257 / 589 | 2.3x | 232 | 1,226 | 2,058 | 2,987 |
| Indic | ind-hi-fw2 | 247,985 / 241,380 | 98,692,988 | 413 / 740 | 1.8x | 225 | 1,795 | 2,714 | 3,314 |
| math | math-finemath | 104,679 / 95,782 | 66,562,747 | 308 / 473 | 1.5x | 110 | 1,745 | 2,432 | 3,430 |
| science | sci-pes2o (validation file) | 109,624 / 109,624 | 20,460,491 | 7 / 64 | 8.9x | 56 | 852 | 1,626 | 2,876 |
| code-adjacent | cadj-commits (small part) | 20,182 / 20,182 | 4,352,426 | 3 / 11 | 3.3x | 16 | 1,220 | 1,713 | 2,092 |
| code | code-stack-v3 | 231,643 / 231,643 | 155,763,438 | 29 / 2,033 | **69.6x** | 210 | 426 | **3,999** | 1,766 |

With MinHash off (the run of record) every lane is below the class table. With MinHash on, code is the most expensive
lane, at more than twice its class-table figure: signing code (the code tokens and their MinHash) costs 70 times its
cleaning (finding 7). The six benchmarks ran side by side on separate cores; the "peak MB" in `results.json` is the
benchmark's largest child so far, not a per-stage peak (use run A's `pidstat` for memory).

## Workers per node (run E)

`evidence/E/runs.csv` (from the done markers and the 5-second monitor), `evidence/E/workers.csv` (each worker's parts
and seconds). Wall is from the workers' start until every part was done, read every 60 s; CPU is the pipeline's own
processes (worker, part, clean, shards and its encoder).

| Workers | Parts | Tokens | Wall | Tokens/s | Per worker | CPU s | Cores, average | Cores, all workers busy | Peak memory |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 2 | 61,944,120 | 601 s | 103,000 | 103,000 | 475 | 0.79 | 1.17 | 2.2 GB |
| 4 | 8 | 195,109,543 | 721 s | 271,000 | 68,000 | 1,441 | 2.00 | 4.45 | 5.8 GB |
| 8 | 16 | 364,661,835 | 720 s | 506,000 | 63,000 | 2,772 | 3.85 | 9.47 | 11.7 GB |
| 16 | 32 | 729,905,954 | 961 s | 760,000 | 47,000 | 7,843 | 8.16 | 15.85 | 21.0 GB |

The cost of the same work at each worker count:

| Workers | Clean CPU ms per row | Shards CPU s per 1M tokens | Tokens per CPU-second |
|---|---|---|---|
| 1 | 2.92 | 2.86 | 130,000 |
| 4 | 2.92 | 2.53 | 135,000 |
| 8 | 2.96 | 2.68 | 132,000 |
| 16 | 4.53 | 3.35 | 93,000 |

- **A worker is about one core and 1.3 GB.** Peak memory grows with the workers (2.2, 5.8, 11.7, 21.0 GB); the largest
  processes are the shards stage's child and its encoder, about 1 GB each, then the part stage (0.6 GB).
- **Up to 8 workers on 16 vCPU, the work costs the same.** At 16 workers the machine is full (16.0 busy vCPU at the
  peak) and each row and token costs 1.3 to 1.55 times as much CPU, yet tokens/s still rises by half (506,000 to
  760,000). For the most tokens per node, run one worker per vCPU, with about 1.3 GB of memory per worker; for the
  most tokens per CPU-hour, one per two vCPU.
- **The tokens/s per worker understates a worker.** Wall is set by the last worker. `--split-bytes 134217728` cuts each
  `math-finemath` file into two parts of about 48,000 rows and a tail of 5,680 to 8,680 rows, and parts go to whoever
  claims first: one worker did 4 parts while another did 1 (`workers.csv`). Each run also starts with every worker
  downloading its first part (finding 8). The per-unit table above is the comparison to use.

## Whole file against 128 MB parts (runs A and A2)

`evidence/A2/summary.json` (A2's processes only, from the 5-second monitor; the store from the done markers):

| | A: whole file, 1 worker | A2: 37 sub-parts, 8 workers |
|---|---|---|
| Result | lost at a repeated text after 4,236 s (finding 5) | 37 of 37 parts in 1,981 s |
| Part stage CPU | 268 s | 263 s |
| Clean stage CPU | 3,815 s for 2,080,179 rows (1.83 ms a row) | 5,548 s for 2,910,000 rows (1.91 ms a row) |
| Shards stage CPU | not reached | 4,116 s for 1,270,590,745 tokens (3.24 s per 1M) |
| Peak memory of one process | part 1.2 GB, clean 0.67 GB | part 0.8 GB, clean 0.34 GB, shards 1.3 GB |
| Peak memory, all processes | (one worker) | 15.1 GB |
| Download | 4.84 GB at up to 129 MB/s | 5.26 GB at up to 8.6 MB/s (finding 8) |
| Disk | 19.3 GB more used when it stopped | 7.0 GB more used at the end, 5.36 GB of it the local store |
| Store | none | 334 objects, 5.36 GB (5.08 GB of token `.bin` files) |

The file costs the same CPU either way (about 10,100 CPU seconds, 2.8 core-hours, or about 2,200 core-hours per 1T
tokens with the part stage and the worker), but split it finishes in 33 minutes on 8 workers instead of about 3 hours
on one, each process needs less memory (the clean stage half), and one bad row loses 1/37 of the file, not all of
it. The price is about 9 store objects per part: 334 for this file.

## Fixed cost per part (run C)

The 30 smallest `cadj-commits` files are 478 bytes to a few KB (44 rows and 7,991 tokens in all), so a part's time is
nearly all fixed cost: one part every 7 to 10 s, 8.4 s on average, on one worker (`evidence/C/part_done_times.csv`).
The shards stage is most of it: 144 CPU seconds for 30 parts (about 5 a part, mostly starting the encoder and loading
the dictionary). At 128 MB parts (about 200 to 300 s of work, runs E and A2) that is about 3%. 213 of the source
list's 1,182 files are under 1 MB, nearly all of them `cadj-commits`; at 8.4 s each they cost about half an hour of
one worker.

## Findings

1. **The finish's store check fails every converted or split part.** The cleaner reads the file the part stage made
   (`hub_to_part_v1.py`), so the part manifest's `raw_input.sha256` is that file's, not the queued file's
   (`f9214443…` against the queue's `4faaa641…` for the E2E-1 part). The claim names the Hub path, revision and rows,
   not the queued file's sha256. A `--split-bytes` sub-part has the same gap. **Fix: #1949**; its before-and-after
   evidence on both stores is in `../2026-12-13-store-check-claim-link/`.
2. **`pins_v1.json` cannot be the finish's `expect_pins` as it is.** `part_invariants.py --expect-pins` accepts only its
   own pin names and refuses `dictionary_sha256` and `encoder_sha256` ("unknown pin(s)"). The runs used
   `cleaner_sha256` and `tokenizer_sha256` from `pins_v1.json`, and `script_commit`; every value matched the done
   markers. The runbook leaves `$PINS` to TSAI, so this is a note for whoever writes it, not a bug.
3. **`boto3` is not in `requirements_worker_top1m.txt`**, the file `WORKER_README_top1m.md` says to install, but
   preflight's `cpu-worker` role refuses without it (`stream_v1.py: needs boto3`); `registry/env/requirements-cpu-worker.txt`
   lists it. `stream_v1.py` imports it only for an `s3://` store, so a local run works without it.
4. **`worker_bootstrap_top1m.sh` does not fit TSAI's archive of 8 Dec.** It fetches three separate files from `s3://`
   URIs and expects the dictionary in `top1m-<version>/`; the archive holds `dictionary/`, `byte_table/` and
   `supertok_enc_v2_linux_x86_64` in one tar.gz. The same checks were run by hand.
5. **A repeated text loses a whole FineWeb-2 part.** `hub_to_part_v1.py` writes every row and sets `doc_id` from the
   text, and `clean_job.py` stops on a doc_id it has seen. In run A's file, row 2,080,179 repeats row 579,105 (one
   2,867-byte text), so the clean stage stopped after 63 minutes and the part was lost. The other three part
   converters already keep only the first copy. **Fix: #1963**; its evidence is in `../2026-12-13-hub-to-part-repeats/`.
6. **`bench_sign_cost.py` (#1803) cannot run its shards stage on main.** It rewrites the run of record's
   `cfg/clean.json` with `"workers": 1`, and `provenance.py` refuses a clean job whose config sha256 is not the run of
   record's ("the clean job ran with config 63693f3f…, not … (9694cc62…)"); the benchmark then exits with no
   `results.json`. F and G used a local copy whose MinHash-off config is the run of record's file byte for byte (with
   one part the clean job runs one process whatever `workers` says). Not fixed in the repository.
7. **Code with MinHash on costs about 70 times its cleaning** (`code-stack-v3`: 29 CPU seconds off, 2,033 on, for
   155.8M tokens); #1803 measured 8 to 12x on other code packs. If MinHash comes back, the code lane needs the faster
   signer #1803 proposes, or its own budget.
8. **A sub-part downloads at about 1 MB/s.** `extract_subpart` reads the selected row groups through `RangeFile`, one
   1 MiB HTTP Range request after another. Run E's one worker took 140 s to fetch its first 128 MB part, at 0.86 to
   1.3 MB/s (`evidence/E/download_n1.csv`), against up to 129 MB/s for run A's whole-file download on the same
   machine. The node's download rate grows with the workers (peaks of 1.3, 4.4, 9.2 and 16.6 MB/s for 1, 4, 8 and
   16), so the limit is the wait per request, not the network: from another machine, a 1 MiB Range request to the
   same url took 1.15 to 1.41 s, 0.73 to 0.98 s of it before the first byte (one redirect, then a new connection
   each time; `curl -r`, three requests). A worker downloads its next part while it processes
   the current one, so for `math-finemath` (about 200 s per part) only each worker's first part waits; a lane whose
   part is processed in under about 140 s would wait on every download. Not fixed yet.
9. **`select-queue` counts each sub-part at the whole file's size.** `select_parts` estimates a part's disk need as 9
   times its files' `bytes`, and a `--split-bytes` sub-part carries the whole file's `bytes` (its own size is
   `compressed_bytes`). For run A2's queue (one 4,841,503,429-byte file, 37 sub-parts) it estimated 43.6 GB per
   sub-part and kept 5 of 37 with 248.6 GB free ("parts that fit 5, estimated need 217.9 GB";
   `evidence/A2/queue_build.txt`). Without the bound, the 37 were estimated at 1,612.2 GB; A2 then used 7.0 GB, its
   local store included. Nothing fails: the queue is silently cut. Run E's math files (286 MB) were small enough not to
   show it. A2 ran without the disk bound (`FREE_KB` empty). Not fixed yet.

A note, not a finding: `start_workers.sh stop` prints "pid … is not the recorded worker (start time differs): not
signalled" for a worker that had already stopped itself (`IDLE_SHUTDOWN`), since an ended process has no start time to
compare. Nothing is wrong; the wording reads as a reused pid.

## Files

| File | What |
|---|---|
| `evidence/e2e1/stream_console.log`, `RESULT.json` | E2E-1's console output and `run_second_pack.sh`'s result (counts, wall time, the store's files) |
| `evidence/e2e2/e2e-w1.log`, `e2e-w2.log` | E2E-2's two worker logs (parts done, seconds) |
| `evidence/e2e2/composition_dry_run.txt` | the #1896 adapter's output on the E2E-2 store |
| `evidence/A/` | run A: `RESULT.json`, the worker log, the part and clean stage logs, and `stages_from_pidstat.csv` (wall, CPU and peak memory per process, from the 5-second monitor) |
| `evidence/D/D-t<threads>.time.txt` | run D: `time -v` of the shards stage at each thread count |
| `evidence/FG/lanes.csv`, `evidence/FG/<pack>/results.json` | runs F and G: the table above, and the benchmark's results per pack |
| `evidence/A2/summary.json`, `queue_build.txt` | run A2: counts, CPU, wall and peak memory per stage, store objects, download and disk; the two queue builds (finding 9) |
| `evidence/C/summary.json`, `part_done_times.csv` | run C: the same summary, and when each of the 30 parts was done |
| `evidence/E/runs.csv`, `workers.csv`, `download_n1.csv` | run E: the two tables above with the CPU per stage, each worker's parts and seconds, and the one-worker run's download rate every 5 s with the stage then running |

## Reproduce

From the repository root at `0863fad3`, with `DICT_DIR`, `ENCODER`, `BYTE_TABLE_DIR`, `BYTE_TABLE_SHA256`,
`DICTIONARY_SHA256`, `SCRIPT_COMMIT` and `PY` set:

```bash
# E2E-1: one pack, the supported path
RUN_ID=rh-e2e1-sa PACK=ind-sa-fw2 SOURCE_LIST=teams/02-data-b/supply/source_list_v1_files.csv \
  bash teams/02-data-b/pipeline/upload/run_second_pack.sh

# E2E-2: two packs, sub-parts, two workers
Q=out/rh/e2e2
$PY -I teams/02-data-b/pipeline/stream_v1.py make-queue --source-list teams/02-data-b/supply/source_list_v1_files.csv \
  --registry teams/02-data-b/registry/source_registry_v1.csv --lanes teams/02-data-b/supply/source_list_v1_caps_1t.csv \
  --pack ind-sa-fw2 --pack ind-or-fw2 --split-bytes 134217728 --pilot-ledger $HOME/v5bench/queue/pilot_ledger.json --out $Q/queue.jsonl
$PY -I teams/01-data-a/pipeline/verify_sample.py plan --queue $Q/queue.jsonl --out $Q/verify_sample.json
QUEUE=$Q/queue.jsonl VERIFY_SAMPLE=$Q/verify_sample.json STORE=$Q/corpus/shared WORK_ROOT=$Q/work \
  STAGES_TEMPLATE=teams/02-data-b/pipeline/stages_top1m_v14.json DATASET_VERSION=corpus-v1 \
  PILOT_LEDGER=$HOME/v5bench/queue/pilot_ledger.json PREFIX=e2e IDLE_SHUTDOWN=60 \
  bash teams/02-data-b/pipeline/start_workers.sh start 2

# E: N workers on 2N sub-parts of math-finemath (N = 1, 4, 8, 16), one queue and store per N
N=4; W=out/rh/E-n$N
PACK=math-finemath QUEUE=$W/queue.jsonl MAX_PARTS=$((2*N)) SPLIT_BYTES=134217728 FREE_KB=$(df -Pk . | awk 'NR==2{print $4}') \
  SOURCE_LIST=teams/02-data-b/supply/source_list_v1_files_math.csv PILOT_LEDGER=$HOME/v5bench/queue/pilot_ledger.json PY=$PY \
  bash teams/02-data-b/pipeline/second_pack_queue.sh
QUEUE=$W/queue.jsonl VERIFY_SAMPLE=$W/verify_sample.json STORE=$W/corpus/shared WORK_ROOT=$W/work \
  STAGES_TEMPLATE=teams/02-data-b/pipeline/stages_packs/stages_top1m_math-finemath.json DATASET_VERSION=corpus-v1 \
  PILOT_LEDGER=$HOME/v5bench/queue/pilot_ledger.json VCPU=$(nproc) PREFIX=e$N IDLE_SHUTDOWN=60 \
  bash teams/02-data-b/pipeline/start_workers.sh start $N

# each store: finish_data_a.py --config <store>/finish.json, with the store, its queue and verify_sample,
# run_of_record teams/01-data-a/jobs/2026-12-07-corpus-v1-stream-v14/run_of_record and "s3": null
```
