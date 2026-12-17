# T01 for T06: the loader's shard checks on several threads, measurements for #2280 (17 Dec 2026)

With `verify: full`, Team 6's mixture loader hashes every `.bin` at start, one after another, in every rank. #2280 checks
several shards at once (`runtime.verify_threads`), and ranks that share an index cache split the work.

**The speeds below were measured before the change**, on main `b4838a31`: `hash_threads.py` calls the loader's own
`read_shard` from several threads. The whole loader start with #2280 on several ranks is not measured yet.

All shards are synthetic. No GPU, no network, no production data.

## Results

| Shards read from | Machine | 1 thread (main) | 8 threads | 16 threads | 32 threads |
|---|---|---|---|---|---|
| Memory | 8 vCPU | 1.01 GB/s | 5.59 GB/s | | |
| Memory | 32 vCPU | 0.95 GB/s | 7.43 GB/s | 13.45 GB/s | 16.23 GB/s |
| A network disk at its default speed | 8 vCPU | 0.13 GB/s | 0.13 GB/s | | |

- Processes instead of threads are not faster (16.92 GB/s with 32).
- Every run gave the same shard list as main's code, and a shard with one changed byte was refused.
- Main against #2280 on the same shards: the same 40 batches, hashes and two-rank batches, and each side resumes a state that
  the other side saved (`evidence/compare_checkouts.txt`).
- Two ranks killed during the check, then started again: with an index cache only the 8 of 12 shards without a mark are checked
  again; without a cache, each rank checks all 12 again (`evidence/kill_and_rerun.txt`).

## Run it

From the repository root, in a Python with torch (CPU), numpy and pyyaml:

```bash
L=teams/06-performance/jobs/2026-12-17-loader-parallel-checks/scripts
python -I $L/loader_startup.py --ranks 4 --bytes-gb 5 --out <folder>                       # the loader's start on main
python -I $L/hash_threads.py --out <folder>                                                # 8 vCPU, from memory and from disk
python -I $L/hash_threads.py --no-disk --work /dev/shm --shards 96 --threads 8 16 32 --processes 16 32 --out <folder>   # 32 vCPU
```

`compare_checkouts.py` and `kill_and_rerun.py` have their commands at the top.

## Files

| File | What |
|---|---|
| `scripts/loader_startup.py` | Times the whole loader start on several ranks. `--verify-threads` (for #2280) was added after the run on main |
| `scripts/hash_threads.py` | Times `read_shard` on several threads or processes; needs `loader_startup.py` next to it |
| `scripts/compare_checkouts.py`, `scripts/kill_and_rerun.py` | Main against #2280; killed ranks and a rerun |
| `evidence/loader_start_main_8vcpu.md` | The loader's start on main, 16 Dec |
| `evidence/threads_8vcpu.md`, `evidence/threads_32vcpu.md` | The two thread runs |
| `evidence/compare_checkouts.txt`, `evidence/kill_and_rerun.txt`, `evidence/tests.txt` | Output of the two checks; the test results |

## Limits

- The speeds are from memory. A real start is limited by the disk as soon as it is slower than the hashing.
- One machine family, synthetic shards that all hold the same bytes.
- The projections to 29.1 TB in the evidence files are arithmetic, not measurements.
