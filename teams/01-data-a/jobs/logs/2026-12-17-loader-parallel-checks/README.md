# T01 for T06: the loader's shard checks on several threads, measurements for #2280 (17 Dec 2026)

With `verify: full`, Team 6's mixture loader hashes every `.bin` at start, one after another, in every rank. #2280 checks
several shards at once (`runtime.verify_threads`), and ranks that share an index cache split the work.

Two kinds of measurement: the whole loader start, main against #2280, and the shard check alone on different numbers of
threads, made on main before the change (`hash_threads.py` calls the loader's own `read_shard` from several threads).

All shards are synthetic. No GPU, no network, no production data.

## Results: the whole loader start, main against #2280

75 synthetic full-size shards, 20.13 GB, in memory, `verify: full`, 32 vCPU. Main is `b4838a31`, #2280 is `a72f8d7f` with
`verify_threads: auto`, which is 4 threads per rank here and 32 with one rank. Seconds are the slowest rank's.

| Start, 8 ranks | Read and check the shards: main | #2280 | To the first batch: main | #2280 |
|---|---|---|---|---|
| **Empty index cache (the first start on a node)** | 21.53 s | **1.24 s** | 22.60 s | **2.29 s** |
| No index cache | 21.86 s | 7.80 s | 22.75 s | 8.73 s |
| Full index cache (a restart on the node) | 0.08 s | 0.08 s | 0.11 s | 0.11 s |
| Full index cache, 2,000 tiny shards | 0.85 s | 0.86 s | 0.89 s | 0.90 s |
| One rank, no cache | 19.88 s | 1.22 s | 20.70 s | 2.09 s |

- On an empty cache the node checks 16.3 GB/s instead of 0.94 GB/s (17 times faster), and the ranks use 40 s of CPU time in
  all instead of 181 s, because each shard is hashed once and not eight times.
- What is left of the 2.29 s is mostly the document tables and the epoch order (1.0 s), which #2280 does not change.
- The first version of #2280 also used threads when every shard had its mark, where there is nothing to hash, and they made that
  slower (0.10 s instead of 0.08 s here; about twice as long for 2,000 shards in a laptop test). Since `a72f8d7f` such a start uses none.

## Results: the shard check alone, by number of threads

| Shards read from | Machine | 1 thread (main) | 8 threads | 16 threads | 32 threads |
|---|---|---|---|---|---|
| Memory | 8 vCPU | 1.01 GB/s | 5.59 GB/s | | |
| Memory | 32 vCPU | 0.95 GB/s | 7.43 GB/s | 13.45 GB/s | 16.23 GB/s |
| A network disk at its default speed | 8 vCPU | 0.13 GB/s | 0.13 GB/s | | |

- Processes instead of threads are not faster (16.92 GB/s with 32).
- Every run gave the same shard list as main's code, and a shard with one changed byte was refused.
- Main against #2280 on the same shards: the same 40 batches, hashes and two-rank batches, and each side resumes a state that
  the other side saved (`scripts/compare_checkouts.py`).
- Two ranks killed during the check, then started again: with an index cache only the 8 of 12 shards without a mark are checked
  again; without a cache, each rank checks all 12 again (`scripts/kill_and_rerun.py`).

## Run it

From the repository root, in a Python with torch (CPU), numpy and pyyaml:

```bash
L=teams/01-data-a/jobs/logs/2026-12-17-loader-parallel-checks/scripts
python -I $L/loader_startup.py --ranks 4 --bytes-gb 5 --out <folder>                       # the loader's start on main, 8 vCPU
python -I $L/loader_startup.py --only bytes --bytes-gb 20 --ranks 8 --work /dev/shm --out <folder>                          # main, 32 vCPU
python -I $L/loader_startup.py --only bytes --bytes-gb 20 --ranks 8 --work /dev/shm --verify-threads auto --out <folder>    # #2280, 32 vCPU
                                                                                            # --only bytes shards adds the tiny shards
python -I $L/hash_threads.py --out <folder>                                                # 8 vCPU, from memory and from disk
python -I $L/hash_threads.py --no-disk --work /dev/shm --shards 96 --threads 8 16 32 --processes 16 32 --out <folder>   # 32 vCPU
```

`compare_checkouts.py` and `kill_and_rerun.py` have their commands at the top.

## Files

| File | What |
|---|---|
| `scripts/loader_startup.py` | Times the whole loader start on several ranks. `--verify-threads` (for #2280) was added after the 8 vCPU run |
| `scripts/hash_threads.py` | Times `read_shard` on several threads or processes; needs `loader_startup.py` next to it |
| `scripts/compare_checkouts.py`, `scripts/kill_and_rerun.py` | Main against #2280; killed ranks and a rerun |
| `evidence/loader_start.md` | The whole start: main and #2280 on 32 vCPU, main on tiny shards, main on 8 vCPU |
| `evidence/threads.md` | The shard check alone on 1 to 32 threads or processes, 32 and 8 vCPU |

## Tests

At `a72f8d7f`, CPU: the new `test_mixture_verify_threads.py` and the 36 test files that use the loader most give 549 passed, 3
skipped. The 53 other test files in any team that name the loader give no failure that main's loader does not give too. Four
files fail with both: `test_wrapper.py` (Python 3.9 on the test machine), `test_growth_mixture_budget.py` (passes with the harness
on the path), `test_pause_resume.py` (passes on both with #2253's fix) and one test of `test_week2_heldout_shards.py`
(`run.head_chunk` is required now).

## Limits

- The speeds are from memory. A real start is limited by the disk as soon as it is slower than the hashing.
- Very small shards that are not marked yet are slower on 32 threads (2,000 shards of 80 KB: 1.91 s instead of 0.91 s), because there is
  little to hash. Production shards are up to 268 MB.
- One machine family, synthetic shards that all hold the same bytes.
- The projections to 29.1 TB in the evidence files are arithmetic, not measurements.
