# The shard check alone: output of hash_threads.py (main's read_shard)

## 32 vCPU

Commit `b4838a3`, 32 vCPU, 96 synthetic shards, 25.77 GB, `verify: full`, no index cache.

| Shards read from | How | Time | Rate | Against today | 29.1 TB at this rate (a projection) |
|---|---|---|---|---|---|
| memory | today | 27.13 s | 0.95 GB/s | 1.0x | 8.5 h |
| memory | 8 threads | 3.47 s | 7.43 GB/s | 7.8x | 1.1 h |
| memory | 16 threads | 1.92 s | 13.45 GB/s | 14.2x | 36.1 min |
| memory | 32 threads | 1.59 s | 16.23 GB/s | 17.1x | 29.9 min |
| memory | 16 processes | 1.98 s | 13.01 GB/s | 13.7x | 37.3 min |
| memory | 32 processes | 1.52 s | 16.92 GB/s | 17.8x | 28.7 min |

From memory: the median of 3 runs. Not measured from disk.
Every side-by-side run returned the same shard list as today's code.
A shard with one changed byte is refused in every mode: yes.

## 8 vCPU

Commit `b4838a3`, 8 vCPU, 16 synthetic shards, 4.29 GB, `verify: full`, no index cache.

| Shards read from | How | Time | Rate | Against today | 29.1 TB at this rate (a projection) |
|---|---|---|---|---|---|
| memory | today | 4.26 s | 1.01 GB/s | 1.0x | 8.0 h |
| memory | 2 threads | 2.07 s | 2.07 GB/s | 2.1x | 3.9 h |
| memory | 4 threads | 1.06 s | 4.07 GB/s | 4.0x | 2.0 h |
| memory | 8 threads | 0.77 s | 5.59 GB/s | 5.5x | 1.4 h |
| disk | today | 31.84 s | 0.13 GB/s | 1.0x | 59.9 h |
| disk | 2 threads | 32.82 s | 0.13 GB/s | 1.0x | 61.8 h |
| disk | 4 threads | 32.80 s | 0.13 GB/s | 1.0x | 61.7 h |
| disk | 8 threads | 32.80 s | 0.13 GB/s | 1.0x | 61.7 h |

From memory: the median of 3 runs. From disk: one run, 4.30 GB or more of the 4.29 GB came from the disk.
Every threaded run returned the same shard list as today's code.
A shard with one changed byte is refused in every mode: yes.
