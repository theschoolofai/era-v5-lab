# fp8 expert-matmul sweep

Environment: `{"python": "3.13.16", "torch": "2.14.1+cu130", "device": "cpu", "platform": "Linux-6.6.159+-x86_64-with-glibc2.39", "torchao": "0.10.0", "git_commit": "73c7283d83f4b5f12d5d78287c8230b58fcb480c"}`

Settings: `{"mode": "accuracy-only"}`

Measured on the device above. Speedup = baseline median ms / arm median ms (event time, L2 flushed); kernel speedup uses profiler GPU kernel time. single = one expert, grouped = experts/8 experts in one grouped GEMM.

## Crossover (smallest M from which the arm beats its baseline by > 2% at every larger M)

| design | arm | crossover M | note |
|---|---|---:|---|

## Rows

| design | family | M | arm | status | median ms (p10-p90) | speedup | kernel speedup | TFLOP/s | peak MiB | rel err Y | rel err dW | non-finite | uncovered |
|---|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|

## Simulated fp8 rounding error of X @ W.T (synthetic outlier activations; accuracy only)

| design | seed | M | d | h | recipe | rel error Y |
|---|---:|---:|---:|---:|---|---:|
| dryrun2 | 1234 | 1024 | 512 | 768 | tensorwise | 3.659e-02 |
| dryrun2 | 1234 | 1024 | 512 | 768 | rowwise | 2.803e-02 |
| dryrun2 | 1234 | 1024 | 512 | 768 | blockwise_1x128_128x128 | 2.801e-02 |
| dryrun2 | 1235 | 1024 | 512 | 768 | tensorwise | 3.772e-02 |
| dryrun2 | 1235 | 1024 | 512 | 768 | rowwise | 2.924e-02 |
| dryrun2 | 1235 | 1024 | 512 | 768 | blockwise_1x128_128x128 | 2.765e-02 |
| A1 | 1234 | 1024 | 3072 | 768 | tensorwise | 3.729e-02 |
| A1 | 1234 | 1024 | 3072 | 768 | rowwise | 3.322e-02 |
| A1 | 1234 | 1024 | 3072 | 768 | blockwise_1x128_128x128 | 2.855e-02 |
| A1 | 1235 | 1024 | 3072 | 768 | tensorwise | 3.743e-02 |
| A1 | 1235 | 1024 | 3072 | 768 | rowwise | 3.354e-02 |
| A1 | 1235 | 1024 | 3072 | 768 | blockwise_1x128_128x128 | 2.842e-02 |
| B3 | 1234 | 1024 | 4096 | 768 | tensorwise | 3.721e-02 |
| B3 | 1234 | 1024 | 4096 | 768 | rowwise | 3.416e-02 |
| B3 | 1234 | 1024 | 4096 | 768 | blockwise_1x128_128x128 | 2.886e-02 |
| B3 | 1235 | 1024 | 4096 | 768 | tensorwise | 3.691e-02 |
| B3 | 1235 | 1024 | 4096 | 768 | rowwise | 3.391e-02 |
| B3 | 1235 | 1024 | 4096 | 768 | blockwise_1x128_128x128 | 2.914e-02 |
| qwen3_30b | 1234 | 1024 | 2048 | 768 | tensorwise | 3.732e-02 |
| qwen3_30b | 1234 | 1024 | 2048 | 768 | rowwise | 3.228e-02 |
| qwen3_30b | 1234 | 1024 | 2048 | 768 | blockwise_1x128_128x128 | 2.877e-02 |
| qwen3_30b | 1235 | 1024 | 2048 | 768 | tensorwise | 3.726e-02 |
| qwen3_30b | 1235 | 1024 | 2048 | 768 | rowwise | 3.194e-02 |
| qwen3_30b | 1235 | 1024 | 2048 | 768 | blockwise_1x128_128x128 | 2.978e-02 |
| dsv3 | 1234 | 1024 | 7168 | 2048 | tensorwise | 3.746e-02 |
| dsv3 | 1234 | 1024 | 7168 | 2048 | rowwise | 3.487e-02 |
| dsv3 | 1234 | 1024 | 7168 | 2048 | blockwise_1x128_128x128 | 2.878e-02 |
| dsv3 | 1235 | 1024 | 7168 | 2048 | tensorwise | 3.729e-02 |
| dsv3 | 1235 | 1024 | 7168 | 2048 | rowwise | 3.482e-02 |
| dsv3 | 1235 | 1024 | 7168 | 2048 | blockwise_1x128_128x128 | 2.886e-02 |
