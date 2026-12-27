# The whole loader start: output of loader_startup.py

## main, 32 vCPU, 8 ranks

Commit `b4838a3`, 32 CPUs, 66 GB RAM, 8 ranks.

Seconds are the slowest rank's. Peak memory is the fall in the machine's available memory, all ranks together.

| Set | Shards | Documents | Payload | Start | Ranks | To first batch | Read and check shards | Document tables | Epoch order | Batch | Read from disk | Peak memory |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bytes | 75 | 5.03M | 20.13 GB | no-cache, from disk | 1 | 20.93 s | 20.06 s | 0.09 s | 0.75 s | 4.5 ms | 0.01 GB | 0.19 GB |
| bytes | 75 | 5.03M | 20.13 GB | no-cache | 1 | 20.70 s | 19.88 s | 0.09 s | 0.71 s | 4.5 ms | 0.00 GB | 0.23 GB |
| bytes | 75 | 5.03M | 20.13 GB | no-cache | 8 | 22.75 s | 21.86 s | 0.11 s | 0.83 s | 2.8 ms | 0.00 GB | 2.31 GB |
| bytes | 75 | 5.03M | 20.13 GB | empty-cache | 8 | 22.60 s | 21.53 s | 0.18 s | 0.88 s | 2.9 ms | 0.00 GB | 1.88 GB |
| bytes | 75 | 5.03M | 20.13 GB | full-cache | 8 | 0.11 s | 0.08 s | 0.01 s | 0.01 s | 2.9 ms | 0.00 GB | 0.07 GB |

### Straight-line projection to the full data

7.29T tokens = 29.1 TB in 108,567 shards; 7.3B documents at an ASSUMED 1,000 tokens each; 8 ranks on one node. Arithmetic, not a measurement: it takes every cost as a straight line, and this machine's disk and CPU.

- **Hash every shard, every rank** (no cache, each start): 8.8 h at 0.92 GB/s per rank from memory. A disk must deliver that to every rank, or it takes longer.
- **One pass from this machine's disk:** 8.1 h at 1.00 GB/s (0.01 GB came from disk of 20.13 GB; if it is much less, the read was partly from memory).

Not covered: the download from S3, a store with `done/` markers (the loader also checks each marker's outputs), several packs, NVMe speed of the training node.

## #2280, 32 vCPU, 8 ranks

Commit `a72f8d7`, 32 CPUs, 66 GB RAM, 8 ranks.

Seconds are the slowest rank's. Peak memory is the fall in the machine's available memory, all ranks together.

| Set | Shards | Documents | Payload | Start | Ranks | To first batch | Read and check shards | Document tables | Epoch order | Batch | Read from disk | Peak memory |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bytes | 75 | 5.03M | 20.13 GB | no-cache, from disk | 1 | 2.16 s | 1.27 s | 0.09 s | 0.76 s | 4.7 ms | 0.00 GB | 1.36 GB |
| bytes | 75 | 5.03M | 20.13 GB | no-cache | 1 | 2.09 s | 1.22 s | 0.09 s | 0.75 s | 4.6 ms | 0.00 GB | 0.45 GB |
| bytes | 75 | 5.03M | 20.13 GB | no-cache | 8 | 8.73 s | 7.80 s | 0.12 s | 0.83 s | 2.9 ms | 0.00 GB | 2.23 GB |
| bytes | 75 | 5.03M | 20.13 GB | empty-cache | 8 | 2.29 s | 1.24 s | 0.18 s | 0.89 s | 3.0 ms | 0.00 GB | 2.52 GB |
| bytes | 75 | 5.03M | 20.13 GB | full-cache | 8 | 0.11 s | 0.08 s | 0.01 s | 0.01 s | 2.9 ms | 0.00 GB | 0.05 GB |
| shards | 500 | 0.01M | 0.04 GB | no-cache | 1 | 0.52 s | 0.47 s | 0.03 s | 0.01 s | 3.6 ms | 0.00 GB | 0.00 GB |
| shards | 500 | 0.01M | 0.04 GB | empty-cache | 1 | 0.64 s | 0.59 s | 0.03 s | 0.01 s | 3.7 ms | 0.00 GB | 0.01 GB |
| shards | 500 | 0.01M | 0.04 GB | full-cache | 8 | 0.22 s | 0.21 s | 0.00 s | 0.00 s | 1.1 ms | 0.00 GB | 0.03 GB |
| shards | 2,000 | 0.04M | 0.16 GB | no-cache | 1 | 2.07 s | 1.91 s | 0.13 s | 0.01 s | 4.1 ms | 0.00 GB | 0.00 GB |
| shards | 2,000 | 0.04M | 0.16 GB | empty-cache | 1 | 2.59 s | 2.43 s | 0.13 s | 0.01 s | 4.1 ms | 0.00 GB | 0.00 GB |
| shards | 2,000 | 0.04M | 0.16 GB | full-cache | 8 | 0.90 s | 0.86 s | 0.00 s | 0.00 s | 1.1 ms | 0.00 GB | 0.11 GB |

### Straight-line projection to the full data

7.29T tokens = 29.1 TB in 108,567 shards; 7.3B documents at an ASSUMED 1,000 tokens each; 8 ranks on one node. Arithmetic, not a measurement: it takes every cost as a straight line, and this machine's disk and CPU.

- **Hash every shard, every rank** (no cache, each start): 3.1 h at 2.58 GB/s per rank from memory. A disk must deliver that to every rank, or it takes longer.
- **One pass from this machine's disk:** 30.6 min at 15.90 GB/s (0.00 GB came from disk of 20.13 GB; if it is much less, the read was partly from memory).

Not covered: the download from S3, a store with `done/` markers (the loader also checks each marker's outputs), several packs, NVMe speed of the training node.

## main, 32 vCPU, tiny shards

Commit `b4838a3`, 32 CPUs, 66 GB RAM, 8 ranks.

Seconds are the slowest rank's. Peak memory is the fall in the machine's available memory, all ranks together.

| Set | Shards | Documents | Payload | Start | Ranks | To first batch | Read and check shards | Document tables | Epoch order | Batch | Read from disk | Peak memory |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| shards | 500 | 0.01M | 0.04 GB | no-cache | 1 | 0.28 s | 0.22 s | 0.03 s | 0.01 s | 3.9 ms | 0.00 GB | 0.00 GB |
| shards | 500 | 0.01M | 0.04 GB | empty-cache | 1 | 0.33 s | 0.28 s | 0.03 s | 0.01 s | 4.0 ms | 0.00 GB | 0.01 GB |
| shards | 500 | 0.01M | 0.04 GB | full-cache | 8 | 0.21 s | 0.20 s | 0.00 s | 0.00 s | 1.1 ms | 0.00 GB | 0.06 GB |
| shards | 2,000 | 0.04M | 0.16 GB | no-cache | 1 | 1.07 s | 0.91 s | 0.13 s | 0.01 s | 4.0 ms | 0.00 GB | 0.00 GB |
| shards | 2,000 | 0.04M | 0.16 GB | empty-cache | 1 | 1.31 s | 1.14 s | 0.13 s | 0.01 s | 4.1 ms | 0.00 GB | 0.02 GB |
| shards | 2,000 | 0.04M | 0.16 GB | full-cache | 8 | 0.89 s | 0.85 s | 0.00 s | 0.00 s | 1.1 ms | 0.00 GB | 0.10 GB |

### Straight-line projection to the full data

7.29T tokens = 29.1 TB in 108,567 shards; 7.3B documents at an ASSUMED 1,000 tokens each; 8 ranks on one node. Arithmetic, not a measurement: it takes every cost as a straight line, and this machine's disk and CPU.


Not covered: the download from S3, a store with `done/` markers (the loader also checks each marker's outputs), several packs, NVMe speed of the training node.

## main, 8 vCPU, 4 ranks (16 Dec)

Commit `b4838a3`, 8 CPUs, 16 GB RAM, 4 ranks.

Seconds are the slowest rank's. Peak memory is the fall in the machine's available memory, all ranks together.

| Set | Shards | Documents | Payload | Start | Ranks | To first batch | Read and check shards | Document tables | Epoch order | Batch | Read from disk | Peak memory |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bytes | 19 | 1.28M | 5.10 GB | no-cache, from disk | 1 | 38.21 s | 38.01 s | 0.02 s | 0.16 s | 2.3 ms | 5.11 GB | 0.07 GB |
| bytes | 19 | 1.28M | 5.10 GB | no-cache | 1 | 5.17 s | 4.97 s | 0.02 s | 0.17 s | 2.3 ms | 0.00 GB | 0.08 GB |
| bytes | 19 | 1.28M | 5.10 GB | no-cache | 4 | 5.26 s | 5.06 s | 0.02 s | 0.17 s | 1.5 ms | 0.00 GB | 0.32 GB |
| bytes | 19 | 1.28M | 5.10 GB | empty-cache | 4 | 5.39 s | 5.05 s | 0.14 s | 0.19 s | 1.6 ms | 0.00 GB | 0.26 GB |
| bytes | 19 | 1.28M | 5.10 GB | full-cache | 4 | 0.03 s | 0.02 s | 0.00 s | 0.00 s | 1.5 ms | 0.00 GB | 0.03 GB |
| docs | 1 | 5.00M | 0.10 GB | no-cache | 1 | 1.04 s | 0.21 s | 0.06 s | 0.75 s | 4.6 ms | 0.00 GB | 0.24 GB |
| docs | 1 | 5.00M | 0.10 GB | no-cache | 4 | 1.11 s | 0.22 s | 0.08 s | 0.80 s | 3.6 ms | 0.00 GB | 0.97 GB |
| docs | 1 | 5.00M | 0.10 GB | empty-cache | 1 | 1.08 s | 0.21 s | 0.09 s | 0.77 s | 4.8 ms | 0.00 GB | 0.17 GB |
| docs | 1 | 5.00M | 0.10 GB | full-cache | 4 | 0.11 s | 0.08 s | 0.01 s | 0.01 s | 3.6 ms | 0.00 GB | 0.31 GB |
| docs | 1 | 5.00M | 0.10 GB | empty-cache | 4 | 1.17 s | 0.22 s | 0.11 s | 0.83 s | 3.8 ms | 0.00 GB | 0.72 GB |
| docs | 2 | 20.00M | 0.40 GB | no-cache | 1 | 4.53 s | 0.78 s | 0.24 s | 3.48 s | 4.7 ms | 0.00 GB | 0.91 GB |
| docs | 2 | 20.00M | 0.40 GB | no-cache | 4 | 4.86 s | 0.82 s | 0.30 s | 3.71 s | 3.6 ms | 0.00 GB | 3.32 GB |
| docs | 2 | 20.00M | 0.40 GB | empty-cache | 1 | 4.77 s | 0.78 s | 0.36 s | 3.60 s | 5.1 ms | 0.00 GB | 0.87 GB |
| docs | 2 | 20.00M | 0.40 GB | full-cache | 4 | 0.41 s | 0.31 s | 0.04 s | 0.03 s | 3.7 ms | 0.00 GB | 0.81 GB |
| docs | 2 | 20.00M | 0.40 GB | empty-cache | 4 | 5.12 s | 0.82 s | 0.45 s | 3.82 s | 3.8 ms | 0.00 GB | 3.74 GB |
| docs | 5 | 60.00M | 1.20 GB | no-cache | 1 | 14.70 s | 2.29 s | 0.72 s | 11.61 s | 4.9 ms | 0.00 GB | 2.72 GB |
| docs | 5 | 60.00M | 1.20 GB | no-cache | 4 | skipped: 4 ranks x 60M documents may not fit 16 GB of free memory | | | | | | |
| docs | 5 | 60.00M | 1.20 GB | empty-cache | 1 | 15.25 s | 2.27 s | 1.05 s | 11.85 s | 5.1 ms | 0.00 GB | 2.70 GB |
| docs | 5 | 60.00M | 1.20 GB | full-cache | 4 | 1.18 s | 0.90 s | 0.11 s | 0.10 s | 3.8 ms | 0.00 GB | 0.98 GB |
| docs | 5 | 60.00M | 1.20 GB | empty-cache | 4 | skipped: 4 ranks x 60M documents may not fit 15 GB of free memory | | | | | | |
| shards | 500 | 0.01M | 0.04 GB | no-cache | 1 | 0.27 s | 0.23 s | 0.03 s | 0.01 s | 2.0 ms | 0.00 GB | 0.00 GB |
| shards | 500 | 0.01M | 0.04 GB | empty-cache | 1 | 0.33 s | 0.28 s | 0.03 s | 0.01 s | 2.0 ms | 0.00 GB | 0.00 GB |
| shards | 500 | 0.01M | 0.04 GB | full-cache | 4 | 0.21 s | 0.20 s | 0.00 s | 0.00 s | 0.8 ms | 0.00 GB | 0.03 GB |
| shards | 2,000 | 0.04M | 0.16 GB | no-cache | 1 | 1.14 s | 0.98 s | 0.13 s | 0.01 s | 2.1 ms | 0.00 GB | 0.01 GB |
| shards | 2,000 | 0.04M | 0.16 GB | empty-cache | 1 | 1.34 s | 1.18 s | 0.13 s | 0.01 s | 2.1 ms | 0.00 GB | 0.01 GB |
| shards | 2,000 | 0.04M | 0.16 GB | full-cache | 4 | 0.93 s | 0.90 s | 0.00 s | 0.00 s | 0.9 ms | 0.00 GB | 0.08 GB |

### Straight-line projection to the full data

7.29T tokens = 29.1 TB in 108,567 shards; 7.3B documents at an ASSUMED 1,000 tokens each; 4 ranks on one node. Arithmetic, not a measurement: it takes every cost as a straight line, and this machine's disk and CPU.

- **Hash every shard, every rank** (no cache, each start): 8.0 h at 1.01 GB/s per rank from memory. A disk must deliver that to every rank, or it takes longer.
- **One pass from this machine's disk:** 60.3 h at 0.13 GB/s (5.11 GB came from disk of 5.10 GB; if it is much less, the read was partly from memory).
- **Restart with a full cache:** 3.2 min (0.48 ms per shard file and 19 ns per document).
- **Build the tables and the first epoch order:** 25.4 min per rank (209 ns per document, as one pack; sorting grows a little faster than a straight line).
- **Peak memory without a cache:** 328 GB per rank, 1,312 GB for 4 ranks (45 bytes per document and rank, if every pack were held at its peak at once).
- **Memory held after the start, without a cache:** 259 GB per rank, 1,037 GB for 4 ranks (36 bytes per document and rank).

Not covered: the download from S3, a store with `done/` markers (the loader also checks each marker's outputs), several packs, NVMe speed of the training node.
