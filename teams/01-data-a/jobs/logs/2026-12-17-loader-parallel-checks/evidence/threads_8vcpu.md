# Checking the loader's shards on several threads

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
