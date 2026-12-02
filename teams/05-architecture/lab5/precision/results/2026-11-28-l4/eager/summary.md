# fp8 expert-matmul sweep

Environment: `{"python": "3.13.16", "torch": "2.14.1+cu130", "device": "cuda", "platform": "Linux-6.6.159+-x86_64-with-glibc2.39", "torchao": "0.10.0", "gpu": "NVIDIA L4", "capability": "8.9", "cuda": "13.0", "arch_list": ["sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120"], "nvidia_smi": "NVIDIA L4, 72.00 W, 2040 MHz, 580.82.07", "git_commit": "73c7283d83f4b5f12d5d78287c8230b58fcb480c"}`

Settings: `{"warmup": 10, "reps": 20, "rounds": 3, "compile": false, "l2_flush": true, "win_margin": 0.02, "seed": 1234, "ep": 8}`

Measured on the device above. Speedup = baseline median ms / arm median ms (event time, L2 flushed); kernel speedup uses profiler GPU kernel time. single = one expert, grouped = experts/8 experts in one grouped GEMM.

## Crossover (smallest M from which the arm beats its baseline by > 2% at every larger M)

| design | arm | crossover M | note |
|---|---|---:|---|
| A1 | fp8_blockwise | - | not run: ModuleNotFoundError: No module named 'torchao.prototype.blockwise_fp8_training' |
| A1 | fp8_rowwise | - | not run: AssertionError: aten._to_copy.default with axiswise scaling is not supported yet |
| A1 | fp8_rowwise_gw_hp | - | not run: AssertionError: aten._to_copy.default with axiswise scaling is not supported yet |
| A1 | fp8_tensorwise | - | best 0.28x at M=4096 |
| A1 | grouped_fp8 | - | not run: grouped GEMM needs compute capability 9.0, this GPU is 8.9 |

## Rows

| design | family | M | arm | status | median ms (p10-p90) | speedup | kernel speedup | TFLOP/s | peak MiB | rel err Y | rel err dW | non-finite | uncovered |
|---|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| A1 | single | 1024 | fp8_rowwise | skipped: AssertionError: aten._to_copy.default with axiswise scaling is not supported yet | | | | | | | | | |
| A1 | single | 1024 | fp8_rowwise_gw_hp | skipped: AssertionError: aten._to_copy.default with axiswise scaling is not supported yet | | | | | | | | | |
| A1 | single | 1024 | fp8_blockwise | skipped: ModuleNotFoundError: No module named 'torchao.prototype.blockwise_fp8_training' | | | | | | | | | |
| A1 | single | 1024 | bf16 | ok | 1.151 (1.133-1.170) | 1.00 | 1.00 | 37.8 | 14 | 5.40e-03 | 5.51e-03 | 0 | - |
| A1 | single | 1024 | fp8_tensorwise | ok | 5.985 (5.926-6.140) | 0.19 | 0.47 | 7.3 | 42 | 6.39e-02 | 9.17e-02 | 0 | - |
| A1 | grouped | 1024 | grouped_bf16 | skipped: grouped GEMM needs compute capability 9.0, this GPU is 8.9 | | | | | | | | | |
| A1 | grouped | 1024 | grouped_fp8 | skipped: grouped GEMM needs compute capability 9.0, this GPU is 8.9 | | | | | | | | | |
| A1 | single | 4096 | fp8_rowwise | skipped: AssertionError: aten._to_copy.default with axiswise scaling is not supported yet | | | | | | | | | |
| A1 | single | 4096 | fp8_rowwise_gw_hp | skipped: AssertionError: aten._to_copy.default with axiswise scaling is not supported yet | | | | | | | | | |
| A1 | single | 4096 | fp8_blockwise | skipped: ModuleNotFoundError: No module named 'torchao.prototype.blockwise_fp8_training' | | | | | | | | | |
| A1 | single | 4096 | bf16 | ok | 4.382 (3.880-4.699) | 1.00 | 1.00 | 39.7 | 54 | 5.95e-03 | 6.05e-03 | 0 | - |
| A1 | single | 4096 | fp8_tensorwise | ok | 15.895 (15.833-16.116) | 0.28 | 0.27 | 10.9 | 186 | 6.38e-02 | 9.23e-02 | 0 | - |
| A1 | grouped | 4096 | grouped_bf16 | skipped: grouped GEMM needs compute capability 9.0, this GPU is 8.9 | | | | | | | | | |
| A1 | grouped | 4096 | grouped_fp8 | skipped: grouped GEMM needs compute capability 9.0, this GPU is 8.9 | | | | | | | | | |
| A1 | single | 16384 | fp8_rowwise | skipped: AssertionError: aten._to_copy.default with axiswise scaling is not supported yet | | | | | | | | | |
| A1 | single | 16384 | fp8_rowwise_gw_hp | skipped: AssertionError: aten._to_copy.default with axiswise scaling is not supported yet | | | | | | | | | |
| A1 | single | 16384 | fp8_blockwise | skipped: ModuleNotFoundError: No module named 'torchao.prototype.blockwise_fp8_training' | | | | | | | | | |
| A1 | single | 16384 | bf16 | ok | 18.799 (16.824-19.730) | 1.00 | 1.00 | 37.0 | 216 | 5.44e-03 | 5.55e-03 | 0 | - |
| A1 | single | 16384 | fp8_tensorwise | ok | 72.494 (72.350-72.759) | 0.26 | 0.26 | 9.6 | 762 | 6.42e-02 | 9.26e-02 | 0 | - |
| A1 | grouped | 16384 | grouped_bf16 | skipped: grouped GEMM needs compute capability 9.0, this GPU is 8.9 | | | | | | | | | |
| A1 | grouped | 16384 | grouped_fp8 | skipped: grouped GEMM needs compute capability 9.0, this GPU is 8.9 | | | | | | | | | |

## Simulated fp8 rounding error of X @ W.T (synthetic outlier activations; accuracy only)

| design | seed | M | d | h | recipe | rel error Y |
|---|---:|---:|---:|---:|---|---:|
| A1 | 1234 | 512 | 3072 | 768 | tensorwise | 3.721e-02 |
| A1 | 1234 | 512 | 3072 | 768 | rowwise | 3.334e-02 |
| A1 | 1234 | 512 | 3072 | 768 | blockwise_1x128_128x128 | 2.850e-02 |
