# fp8 expert-matmul sweep

Environment: `{"python": "3.13.16", "torch": "2.14.1+cu130", "device": "cpu", "platform": "Linux-6.6.159+-x86_64-with-glibc2.39", "torchao": "0.10.0", "git_commit": "73c7283d83f4b5f12d5d78287c8230b58fcb480c"}`

Settings: `{"warmup": 1, "reps": 3, "rounds": 1, "compile": true, "l2_flush": true, "win_margin": 0.02, "seed": 1234, "ep": 8}`

Measured on the device above. Speedup = baseline median ms / arm median ms (event time, L2 flushed); kernel speedup uses profiler GPU kernel time. single = one expert, grouped = experts/8 experts in one grouped GEMM.

## Crossover (smallest M from which the arm beats its baseline by > 2% at every larger M)

| design | arm | crossover M | note |
|---|---|---:|---|
| smoke | fp8_blockwise | - | not run: no CUDA device |
| smoke | fp8_rowwise | - | not run: no CUDA device |
| smoke | fp8_rowwise_gw_hp | - | not run: no CUDA device |
| smoke | fp8_tensorwise | - | not run: no CUDA device |
| smoke | grouped_fp8 | - | not run: no CUDA device |

## Rows

| design | family | M | arm | status | median ms (p10-p90) | speedup | kernel speedup | TFLOP/s | peak MiB | rel err Y | rel err dW | non-finite | uncovered |
|---|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| smoke | single | 64 | fp8_tensorwise | skipped: no CUDA device | | | | | | | | | |
| smoke | single | 64 | fp8_rowwise | skipped: no CUDA device | | | | | | | | | |
| smoke | single | 64 | fp8_rowwise_gw_hp | skipped: no CUDA device | | | | | | | | | |
| smoke | single | 64 | fp8_blockwise | skipped: no CUDA device | | | | | | | | | |
| smoke | single | 64 | bf16 | ok | 1.135 (1.108-1.341) | 1.00 | - | 0.0 | - | 5.28e-03 | 5.50e-03 | 0 | - |
| smoke | grouped | 64 | grouped_bf16 | skipped: no CUDA device | | | | | | | | | |
| smoke | grouped | 64 | grouped_fp8 | skipped: no CUDA device | | | | | | | | | |
| smoke | single | 256 | fp8_tensorwise | skipped: no CUDA device | | | | | | | | | |
| smoke | single | 256 | fp8_rowwise | skipped: no CUDA device | | | | | | | | | |
| smoke | single | 256 | fp8_rowwise_gw_hp | skipped: no CUDA device | | | | | | | | | |
| smoke | single | 256 | fp8_blockwise | skipped: no CUDA device | | | | | | | | | |
| smoke | single | 256 | bf16 | ok | 1.673 (1.618-1.688) | 1.00 | - | 0.0 | - | 5.37e-03 | 5.48e-03 | 0 | - |
| smoke | grouped | 256 | grouped_bf16 | skipped: no CUDA device | | | | | | | | | |
| smoke | grouped | 256 | grouped_fp8 | skipped: no CUDA device | | | | | | | | | |

## Simulated fp8 rounding error of X @ W.T (synthetic outlier activations; accuracy only)

| design | seed | M | d | h | recipe | rel error Y |
|---|---:|---:|---:|---:|---|---:|
| smoke | 1234 | 64 | 128 | 128 | tensorwise | 3.593e-02 |
| smoke | 1234 | 64 | 128 | 128 | rowwise | 2.768e-02 |
| smoke | 1234 | 64 | 128 | 128 | blockwise_1x128_128x128 | 2.597e-02 |
