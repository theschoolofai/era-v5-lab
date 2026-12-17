# Checking the loader's shards on several threads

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
