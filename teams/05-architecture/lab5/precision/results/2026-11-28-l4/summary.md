# fp8 expert-matmul sweep

Environment: `{"python": "3.13.16", "torch": "2.14.1+cu130", "device": "cuda", "platform": "Linux-6.6.159+-x86_64-with-glibc2.39", "torchao": "0.10.0", "gpu": "NVIDIA L4", "capability": "8.9", "cuda": "13.0", "arch_list": ["sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120"], "nvidia_smi": "NVIDIA L4, 72.00 W, 2040 MHz, 580.82.07", "git_commit": "73c7283d83f4b5f12d5d78287c8230b58fcb480c", "merged_from": ["l4_dryrun2", "l4_A1", "l4_B3", "l4_qwen3_30b", "l4_fill", "l4_dsv3"]}`

Settings: `{"warmup": 10, "reps": 20, "rounds": 3, "compile": true, "l2_flush": true, "win_margin": 0.02, "seed": 1234, "ep": 8}`

Measured on the device above. Speedup = baseline median ms / arm median ms (event time, L2 flushed); kernel speedup uses profiler GPU kernel time. single = one expert, grouped = experts/8 experts in one grouped GEMM.

## Crossover (smallest M from which the arm beats its baseline by > 2% at every larger M)

| design | arm | crossover M | note |
|---|---|---:|---|
| A1 | fp8_blockwise | - | not run: ModuleNotFoundError: No module named 'torchao.prototype.blockwise_fp8_training' |
| A1 | fp8_rowwise | - | not run: TorchRuntimeError: RuntimeError when making fake tensor call |
| A1 | fp8_rowwise_gw_hp | - | not run: TorchRuntimeError: RuntimeError when making fake tensor call |
| A1 | fp8_tensorwise | 4096 | wins from M=4096; best 1.25x at M=8192 |
| A1 | grouped_fp8 | - | not run: grouped GEMM needs compute capability 9.0, this GPU is 8.9 |
| B3 | fp8_blockwise | - | not run: ModuleNotFoundError: No module named 'torchao.prototype.blockwise_fp8_training' |
| B3 | fp8_rowwise | - | not run: TorchRuntimeError: RuntimeError when making fake tensor call |
| B3 | fp8_rowwise_gw_hp | - | not run: TorchRuntimeError: RuntimeError when making fake tensor call |
| B3 | fp8_tensorwise | 4096 | wins from M=4096; best 1.24x at M=8192 |
| B3 | grouped_fp8 | - | not run: grouped GEMM needs compute capability 9.0, this GPU is 8.9 |
| dryrun2 | fp8_blockwise | - | not run: ModuleNotFoundError: No module named 'torchao.prototype.blockwise_fp8_training' |
| dryrun2 | fp8_rowwise | - | not run: TorchRuntimeError: RuntimeError when making fake tensor call |
| dryrun2 | fp8_rowwise_gw_hp | - | not run: TorchRuntimeError: RuntimeError when making fake tensor call |
| dryrun2 | fp8_tensorwise | - | best 1.01x at M=16384; non-finite at M=256 (excluded) |
| dryrun2 | grouped_fp8 | - | not run: grouped GEMM needs compute capability 9.0, this GPU is 8.9 |
| dsv3 | fp8_blockwise | - | not run: ModuleNotFoundError: No module named 'torchao.prototype.blockwise_fp8_training' |
| dsv3 | fp8_rowwise | - | not run: TorchRuntimeError: RuntimeError when making fake tensor call |
| dsv3 | fp8_rowwise_gw_hp | - | not run: TorchRuntimeError: RuntimeError when making fake tensor call |
| dsv3 | fp8_tensorwise | 4096 | wins from M=4096; best 1.47x at M=4096 |
| dsv3 | grouped_fp8 | - | not run: grouped GEMM needs compute capability 9.0, this GPU is 8.9 |
| qwen3_30b | fp8_blockwise | - | not run: ModuleNotFoundError: No module named 'torchao.prototype.blockwise_fp8_training' |
| qwen3_30b | fp8_rowwise | - | not run: TorchRuntimeError: RuntimeError when making fake tensor call |
| qwen3_30b | fp8_rowwise_gw_hp | - | not run: TorchRuntimeError: RuntimeError when making fake tensor call |
| qwen3_30b | fp8_tensorwise | 4096 | wins from M=4096; best 1.28x at M=16384 |
| qwen3_30b | grouped_fp8 | - | not run: grouped GEMM needs compute capability 9.0, this GPU is 8.9 |

## Rows

| design | family | M | arm | status | median ms (p10-p90) | speedup | kernel speedup | TFLOP/s | peak MiB | rel err Y | rel err dW | non-finite | uncovered |
|---|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| A1 | grouped | 256 | grouped_bf16 | skipped: grouped GEMM needs compute capability 9.0, this GPU is 8.9 | | | | | | | | | |
| A1 | grouped | 256 | grouped_fp8 | skipped: grouped GEMM needs compute capability 9.0, this GPU is 8.9 | | | | | | | | | |
| A1 | grouped | 1024 | grouped_bf16 | skipped: grouped GEMM needs compute capability 9.0, this GPU is 8.9 | | | | | | | | | |
| A1 | grouped | 1024 | grouped_fp8 | skipped: grouped GEMM needs compute capability 9.0, this GPU is 8.9 | | | | | | | | | |
| A1 | grouped | 2048 | grouped_bf16 | skipped: grouped GEMM needs compute capability 9.0, this GPU is 8.9 | | | | | | | | | |
| A1 | grouped | 2048 | grouped_fp8 | skipped: grouped GEMM needs compute capability 9.0, this GPU is 8.9 | | | | | | | | | |
| A1 | grouped | 4096 | grouped_bf16 | skipped: grouped GEMM needs compute capability 9.0, this GPU is 8.9 | | | | | | | | | |
| A1 | grouped | 4096 | grouped_fp8 | skipped: grouped GEMM needs compute capability 9.0, this GPU is 8.9 | | | | | | | | | |
| A1 | grouped | 8192 | grouped_bf16 | skipped: grouped GEMM needs compute capability 9.0, this GPU is 8.9 | | | | | | | | | |
| A1 | grouped | 8192 | grouped_fp8 | skipped: grouped GEMM needs compute capability 9.0, this GPU is 8.9 | | | | | | | | | |
| A1 | grouped | 16384 | grouped_bf16 | skipped: grouped GEMM needs compute capability 9.0, this GPU is 8.9 | | | | | | | | | |
| A1 | grouped | 16384 | grouped_fp8 | skipped: grouped GEMM needs compute capability 9.0, this GPU is 8.9 | | | | | | | | | |
| A1 | grouped | 32768 | grouped_bf16 | skipped: G x M = 524288 > 262144 rows cap | | | | | | | | | |
| A1 | grouped | 32768 | grouped_fp8 | skipped: G x M = 524288 > 262144 rows cap | | | | | | | | | |
| A1 | single | 256 | bf16 | ok | 0.493 (0.482-0.497) | 1.00 | 1.00 | 22.1 | 6 | 5.46e-03 | 5.33e-03 | 0 | - |
| A1 | single | 256 | fp8_blockwise | skipped: ModuleNotFoundError: No module named 'torchao.prototype.blockwise_fp8_training' | | | | | | | | | |
| A1 | single | 256 | fp8_rowwise | skipped: TorchRuntimeError: RuntimeError when making fake tensor call | | | | | | | | | |
| A1 | single | 256 | fp8_rowwise_gw_hp | skipped: TorchRuntimeError: RuntimeError when making fake tensor call | | | | | | | | | |
| A1 | single | 256 | fp8_tensorwise | ok | 0.633 (0.630-0.640) | 0.78 | 0.85 | 17.2 | 8 | 6.41e-02 | 9.18e-02 | 0 | - |
| A1 | single | 1024 | bf16 | ok | 1.092 (1.057-1.101) | 1.00 | 1.00 | 39.8 | 10 | 5.10e-03 | 5.23e-03 | 0 | - |
| A1 | single | 1024 | fp8_blockwise | skipped: ModuleNotFoundError: No module named 'torchao.prototype.blockwise_fp8_training' | | | | | | | | | |
| A1 | single | 1024 | fp8_rowwise | skipped: TorchRuntimeError: RuntimeError when making fake tensor call | | | | | | | | | |
| A1 | single | 1024 | fp8_rowwise_gw_hp | skipped: TorchRuntimeError: RuntimeError when making fake tensor call | | | | | | | | | |
| A1 | single | 1024 | fp8_tensorwise | ok | 1.179 (1.172-1.191) | 0.93 | 1.00 | 36.9 | 18 | 6.40e-02 | 9.15e-02 | 0 | - |
| A1 | single | 2048 | bf16 | ok | 2.028 (1.969-2.116) | 1.00 | 1.00 | 42.9 | 32 | 5.64e-03 | 5.74e-03 | 0 | - |
| A1 | single | 2048 | fp8_blockwise | skipped: ModuleNotFoundError: No module named 'torchao.prototype.blockwise_fp8_training' | | | | | | | | | |
| A1 | single | 2048 | fp8_rowwise | skipped: TorchRuntimeError: RuntimeError when making fake tensor call | | | | | | | | | |
| A1 | single | 2048 | fp8_rowwise_gw_hp | skipped: TorchRuntimeError: RuntimeError when making fake tensor call | | | | | | | | | |
| A1 | single | 2048 | fp8_tensorwise | ok | 2.130 (2.095-2.157) | 0.95 | 0.95 | 40.8 | 22 | 6.35e-02 | 9.14e-02 | 0 | - |
| A1 | single | 4096 | bf16 | ok | 4.033 (3.839-4.085) | 1.00 | 1.00 | 43.1 | 68 | 5.68e-03 | 5.81e-03 | 0 | - |
| A1 | single | 4096 | fp8_blockwise | skipped: ModuleNotFoundError: No module named 'torchao.prototype.blockwise_fp8_training' | | | | | | | | | |
| A1 | single | 4096 | fp8_rowwise | skipped: TorchRuntimeError: RuntimeError when making fake tensor call | | | | | | | | | |
| A1 | single | 4096 | fp8_rowwise_gw_hp | skipped: TorchRuntimeError: RuntimeError when making fake tensor call | | | | | | | | | |
| A1 | single | 4096 | fp8_tensorwise | ok | 3.666 (3.652-3.758) | 1.10 | 1.14 | 47.4 | 59 | 6.38e-02 | 9.24e-02 | 0 | - |
| A1 | single | 8192 | bf16 | ok | 8.865 (8.339-9.902) | 1.00 | 1.00 | 39.2 | 140 | 5.14e-03 | 5.41e-03 | 0 | - |
| A1 | single | 8192 | fp8_blockwise | skipped: ModuleNotFoundError: No module named 'torchao.prototype.blockwise_fp8_training' | | | | | | | | | |
| A1 | single | 8192 | fp8_rowwise | skipped: TorchRuntimeError: RuntimeError when making fake tensor call | | | | | | | | | |
| A1 | single | 8192 | fp8_rowwise_gw_hp | skipped: TorchRuntimeError: RuntimeError when making fake tensor call | | | | | | | | | |
| A1 | single | 8192 | fp8_tensorwise | ok | 7.103 (6.969-7.963) | 1.25 | 1.34 | 49.0 | 130 | 6.41e-02 | 9.23e-02 | 0 | - |
| A1 | single | 16384 | bf16 | ok | 17.149 (16.091-18.434) | 1.00 | 1.00 | 40.6 | 284 | 5.15e-03 | 5.30e-03 | 0 | - |
| A1 | single | 16384 | fp8_blockwise | skipped: ModuleNotFoundError: No module named 'torchao.prototype.blockwise_fp8_training' | | | | | | | | | |
| A1 | single | 16384 | fp8_rowwise | skipped: TorchRuntimeError: RuntimeError when making fake tensor call | | | | | | | | | |
| A1 | single | 16384 | fp8_rowwise_gw_hp | skipped: TorchRuntimeError: RuntimeError when making fake tensor call | | | | | | | | | |
| A1 | single | 16384 | fp8_tensorwise | ok | 14.845 (13.953-15.583) | 1.16 | 1.23 | 46.9 | 274 | 6.42e-02 | 9.25e-02 | 0 | - |
| A1 | single | 32768 | bf16 | ok | 37.491 (35.448-38.514) | 1.00 | 1.00 | 37.1 | 572 | 5.16e-03 | 5.30e-03 | 0 | - |
| A1 | single | 32768 | fp8_blockwise | skipped: ModuleNotFoundError: No module named 'torchao.prototype.blockwise_fp8_training' | | | | | | | | | |
| A1 | single | 32768 | fp8_rowwise | skipped: TorchRuntimeError: RuntimeError when making fake tensor call | | | | | | | | | |
| A1 | single | 32768 | fp8_rowwise_gw_hp | skipped: TorchRuntimeError: RuntimeError when making fake tensor call | | | | | | | | | |
| A1 | single | 32768 | fp8_tensorwise | ok | 30.890 (29.658-32.752) | 1.21 | 1.23 | 45.0 | 562 | 6.42e-02 | 9.25e-02 | 0 | - |
| B3 | grouped | 256 | grouped_bf16 | skipped: grouped GEMM needs compute capability 9.0, this GPU is 8.9 | | | | | | | | | |
| B3 | grouped | 256 | grouped_fp8 | skipped: grouped GEMM needs compute capability 9.0, this GPU is 8.9 | | | | | | | | | |
| B3 | grouped | 1024 | grouped_bf16 | skipped: grouped GEMM needs compute capability 9.0, this GPU is 8.9 | | | | | | | | | |
| B3 | grouped | 1024 | grouped_fp8 | skipped: grouped GEMM needs compute capability 9.0, this GPU is 8.9 | | | | | | | | | |
| B3 | grouped | 2048 | grouped_bf16 | skipped: grouped GEMM needs compute capability 9.0, this GPU is 8.9 | | | | | | | | | |
| B3 | grouped | 2048 | grouped_fp8 | skipped: grouped GEMM needs compute capability 9.0, this GPU is 8.9 | | | | | | | | | |
| B3 | grouped | 4096 | grouped_bf16 | skipped: grouped GEMM needs compute capability 9.0, this GPU is 8.9 | | | | | | | | | |
| B3 | grouped | 4096 | grouped_fp8 | skipped: grouped GEMM needs compute capability 9.0, this GPU is 8.9 | | | | | | | | | |
| B3 | grouped | 8192 | grouped_bf16 | skipped: grouped GEMM needs compute capability 9.0, this GPU is 8.9 | | | | | | | | | |
| B3 | grouped | 8192 | grouped_fp8 | skipped: grouped GEMM needs compute capability 9.0, this GPU is 8.9 | | | | | | | | | |
| B3 | grouped | 16384 | grouped_bf16 | skipped: G x M = 524288 > 262144 rows cap | | | | | | | | | |
| B3 | grouped | 16384 | grouped_fp8 | skipped: G x M = 524288 > 262144 rows cap | | | | | | | | | |
| B3 | grouped | 32768 | grouped_bf16 | skipped: G x M = 1048576 > 262144 rows cap | | | | | | | | | |
| B3 | grouped | 32768 | grouped_fp8 | skipped: G x M = 1048576 > 262144 rows cap | | | | | | | | | |
| B3 | single | 256 | bf16 | ok | 0.706 (0.684-0.712) | 1.00 | 1.00 | 20.5 | 8 | 5.29e-03 | 5.34e-03 | 0 | - |
| B3 | single | 256 | fp8_blockwise | skipped: ModuleNotFoundError: No module named 'torchao.prototype.blockwise_fp8_training' | | | | | | | | | |
| B3 | single | 256 | fp8_rowwise | skipped: TorchRuntimeError: RuntimeError when making fake tensor call | | | | | | | | | |
| B3 | single | 256 | fp8_rowwise_gw_hp | skipped: TorchRuntimeError: RuntimeError when making fake tensor call | | | | | | | | | |
| B3 | single | 256 | fp8_tensorwise | ok | 0.881 (0.879-0.884) | 0.80 | 0.85 | 16.5 | 8 | 6.42e-02 | 9.18e-02 | 0 | - |
| B3 | single | 1024 | bf16 | ok | 1.503 (1.491-1.523) | 1.00 | 1.00 | 38.6 | 14 | 4.91e-03 | 4.99e-03 | 0 | - |
| B3 | single | 1024 | fp8_blockwise | skipped: ModuleNotFoundError: No module named 'torchao.prototype.blockwise_fp8_training' | | | | | | | | | |
| B3 | single | 1024 | fp8_rowwise | skipped: TorchRuntimeError: RuntimeError when making fake tensor call | | | | | | | | | |
| B3 | single | 1024 | fp8_rowwise_gw_hp | skipped: TorchRuntimeError: RuntimeError when making fake tensor call | | | | | | | | | |
| B3 | single | 1024 | fp8_tensorwise | ok | 1.558 (1.546-1.576) | 0.96 | 1.03 | 37.2 | 24 | 6.40e-02 | 9.12e-02 | 0 | - |
| B3 | single | 2048 | bf16 | ok | 2.756 (2.644-2.829) | 1.00 | 1.00 | 42.1 | 42 | 5.48e-03 | 5.69e-03 | 0 | - |
| B3 | single | 2048 | fp8_blockwise | skipped: ModuleNotFoundError: No module named 'torchao.prototype.blockwise_fp8_training' | | | | | | | | | |
| B3 | single | 2048 | fp8_rowwise | skipped: TorchRuntimeError: RuntimeError when making fake tensor call | | | | | | | | | |
| B3 | single | 2048 | fp8_rowwise_gw_hp | skipped: TorchRuntimeError: RuntimeError when making fake tensor call | | | | | | | | | |
| B3 | single | 2048 | fp8_tensorwise | ok | 2.816 (2.777-2.879) | 0.98 | 1.01 | 41.2 | 31 | 6.39e-02 | 9.26e-02 | 0 | - |
| B3 | single | 4096 | bf16 | ok | 5.803 (5.332-6.239) | 1.00 | 1.00 | 40.0 | 90 | 5.54e-03 | 5.83e-03 | 0 | - |
| B3 | single | 4096 | fp8_blockwise | skipped: ModuleNotFoundError: No module named 'torchao.prototype.blockwise_fp8_training' | | | | | | | | | |
| B3 | single | 4096 | fp8_rowwise | skipped: TorchRuntimeError: RuntimeError when making fake tensor call | | | | | | | | | |
| B3 | single | 4096 | fp8_rowwise_gw_hp | skipped: TorchRuntimeError: RuntimeError when making fake tensor call | | | | | | | | | |
| B3 | single | 4096 | fp8_tensorwise | ok | 4.850 (4.809-5.053) | 1.20 | 1.25 | 47.8 | 78 | 6.42e-02 | 9.17e-02 | 0 | - |
| B3 | single | 8192 | bf16 | ok | 11.635 (11.231-12.717) | 1.00 | 1.00 | 39.9 | 186 | 5.57e-03 | 5.87e-03 | 0 | - |
| B3 | single | 8192 | fp8_blockwise | skipped: ModuleNotFoundError: No module named 'torchao.prototype.blockwise_fp8_training' | | | | | | | | | |
| B3 | single | 8192 | fp8_rowwise | skipped: TorchRuntimeError: RuntimeError when making fake tensor call | | | | | | | | | |
| B3 | single | 8192 | fp8_rowwise_gw_hp | skipped: TorchRuntimeError: RuntimeError when making fake tensor call | | | | | | | | | |
| B3 | single | 8192 | fp8_tensorwise | ok | 9.409 (9.050-9.761) | 1.24 | 1.26 | 49.3 | 175 | 6.43e-02 | 9.24e-02 | 0 | - |
| B3 | single | 16384 | bf16 | ok | 23.333 (21.497-25.169) | 1.00 | 1.00 | 39.8 | 378 | 5.00e-03 | 5.33e-03 | 0 | - |
| B3 | single | 16384 | fp8_blockwise | skipped: ModuleNotFoundError: No module named 'torchao.prototype.blockwise_fp8_training' | | | | | | | | | |
| B3 | single | 16384 | fp8_rowwise | skipped: TorchRuntimeError: RuntimeError when making fake tensor call | | | | | | | | | |
| B3 | single | 16384 | fp8_rowwise_gw_hp | skipped: TorchRuntimeError: RuntimeError when making fake tensor call | | | | | | | | | |
| B3 | single | 16384 | fp8_tensorwise | ok | 18.962 (18.170-20.663) | 1.23 | 1.21 | 48.9 | 366 | 6.43e-02 | 9.24e-02 | 0 | - |
| B3 | single | 32768 | bf16 | ok | 47.349 (45.709-48.871) | 1.00 | 1.00 | 39.2 | 762 | 5.01e-03 | 5.34e-03 | 0 | - |
| B3 | single | 32768 | fp8_blockwise | skipped: ModuleNotFoundError: No module named 'torchao.prototype.blockwise_fp8_training' | | | | | | | | | |
| B3 | single | 32768 | fp8_rowwise | skipped: TorchRuntimeError: RuntimeError when making fake tensor call | | | | | | | | | |
| B3 | single | 32768 | fp8_rowwise_gw_hp | skipped: TorchRuntimeError: RuntimeError when making fake tensor call | | | | | | | | | |
| B3 | single | 32768 | fp8_tensorwise | ok | 38.941 (38.081-40.483) | 1.22 | 1.19 | 47.6 | 750 | 6.44e-02 | 9.26e-02 | 0 | - |
| dryrun2 | grouped | 256 | grouped_bf16 | skipped: grouped GEMM needs compute capability 9.0, this GPU is 8.9 | | | | | | | | | |
| dryrun2 | grouped | 256 | grouped_fp8 | skipped: grouped GEMM needs compute capability 9.0, this GPU is 8.9 | | | | | | | | | |
| dryrun2 | grouped | 1024 | grouped_bf16 | skipped: grouped GEMM needs compute capability 9.0, this GPU is 8.9 | | | | | | | | | |
| dryrun2 | grouped | 1024 | grouped_fp8 | skipped: grouped GEMM needs compute capability 9.0, this GPU is 8.9 | | | | | | | | | |
| dryrun2 | grouped | 4096 | grouped_bf16 | skipped: grouped GEMM needs compute capability 9.0, this GPU is 8.9 | | | | | | | | | |
| dryrun2 | grouped | 4096 | grouped_fp8 | skipped: grouped GEMM needs compute capability 9.0, this GPU is 8.9 | | | | | | | | | |
| dryrun2 | grouped | 16384 | grouped_bf16 | skipped: grouped GEMM needs compute capability 9.0, this GPU is 8.9 | | | | | | | | | |
| dryrun2 | grouped | 16384 | grouped_fp8 | skipped: grouped GEMM needs compute capability 9.0, this GPU is 8.9 | | | | | | | | | |
| dryrun2 | single | 256 | bf16 | ok | 0.125 (0.123-0.127) | 1.00 | 1.00 | 14.5 | 1 | 5.19e-03 | 5.16e-03 | 0 | - |
| dryrun2 | single | 256 | fp8_blockwise | skipped: ModuleNotFoundError: No module named 'torchao.prototype.blockwise_fp8_training' | | | | | | | | | |
| dryrun2 | single | 256 | fp8_rowwise | skipped: TorchRuntimeError: RuntimeError when making fake tensor call | | | | | | | | | |
| dryrun2 | single | 256 | fp8_rowwise_gw_hp | skipped: TorchRuntimeError: RuntimeError when making fake tensor call | | | | | | | | | |
| dryrun2 | single | 256 | fp8_tensorwise | invalid_nonfinite | 0.509 (0.472-0.560) | 0.25 | 0.64 | 3.6 | 1 | 6.50e-02 | - | 258048 | - |
| dryrun2 | single | 1024 | bf16 | ok | 0.224 (0.222-0.228) | 1.00 | 1.00 | 32.3 | 4 | 5.15e-03 | 5.17e-03 | 0 | - |
| dryrun2 | single | 1024 | fp8_blockwise | skipped: ModuleNotFoundError: No module named 'torchao.prototype.blockwise_fp8_training' | | | | | | | | | |
| dryrun2 | single | 1024 | fp8_rowwise | skipped: TorchRuntimeError: RuntimeError when making fake tensor call | | | | | | | | | |
| dryrun2 | single | 1024 | fp8_rowwise_gw_hp | skipped: TorchRuntimeError: RuntimeError when making fake tensor call | | | | | | | | | |
| dryrun2 | single | 1024 | fp8_tensorwise | ok | 0.741 (0.700-0.799) | 0.30 | 0.84 | 9.8 | 4 | 6.44e-02 | 9.19e-02 | 0 | - |
| dryrun2 | single | 4096 | bf16 | ok | 0.697 (0.660-0.704) | 1.00 | 1.00 | 41.6 | 21 | 5.17e-03 | 5.17e-03 | 0 | - |
| dryrun2 | single | 4096 | fp8_blockwise | skipped: ModuleNotFoundError: No module named 'torchao.prototype.blockwise_fp8_training' | | | | | | | | | |
| dryrun2 | single | 4096 | fp8_rowwise | skipped: TorchRuntimeError: RuntimeError when making fake tensor call | | | | | | | | | |
| dryrun2 | single | 4096 | fp8_rowwise_gw_hp | skipped: TorchRuntimeError: RuntimeError when making fake tensor call | | | | | | | | | |
| dryrun2 | single | 4096 | fp8_tensorwise | ok | 0.759 (0.720-0.989) | 0.92 | 0.95 | 38.2 | 28 | 6.43e-02 | 9.23e-02 | 0 | - |
| dryrun2 | single | 16384 | bf16 | ok | 3.314 (3.267-3.417) | 1.00 | 1.00 | 35.0 | 94 | 5.18e-03 | 6.71e-03 | 0 | - |
| dryrun2 | single | 16384 | fp8_blockwise | skipped: ModuleNotFoundError: No module named 'torchao.prototype.blockwise_fp8_training' | | | | | | | | | |
| dryrun2 | single | 16384 | fp8_rowwise | skipped: TorchRuntimeError: RuntimeError when making fake tensor call | | | | | | | | | |
| dryrun2 | single | 16384 | fp8_rowwise_gw_hp | skipped: TorchRuntimeError: RuntimeError when making fake tensor call | | | | | | | | | |
| dryrun2 | single | 16384 | fp8_tensorwise | ok | 3.269 (3.251-3.297) | 1.01 | 1.04 | 35.5 | 128 | 6.46e-02 | 9.23e-02 | 0 | - |
| dsv3 | grouped | 1024 | grouped_bf16 | skipped: grouped GEMM needs compute capability 9.0, this GPU is 8.9 | | | | | | | | | |
| dsv3 | grouped | 1024 | grouped_fp8 | skipped: grouped GEMM needs compute capability 9.0, this GPU is 8.9 | | | | | | | | | |
| dsv3 | grouped | 4096 | grouped_bf16 | skipped: grouped GEMM needs compute capability 9.0, this GPU is 8.9 | | | | | | | | | |
| dsv3 | grouped | 4096 | grouped_fp8 | skipped: grouped GEMM needs compute capability 9.0, this GPU is 8.9 | | | | | | | | | |
| dsv3 | grouped | 16384 | grouped_bf16 | skipped: G x M = 524288 > 262144 rows cap | | | | | | | | | |
| dsv3 | grouped | 16384 | grouped_fp8 | skipped: G x M = 524288 > 262144 rows cap | | | | | | | | | |
| dsv3 | single | 1024 | bf16 | ok | 6.963 (6.783-7.540) | 1.00 | 1.00 | 38.9 | 42 | 5.74e-03 | 5.72e-03 | 0 | - |
| dsv3 | single | 1024 | fp8_blockwise | skipped: ModuleNotFoundError: No module named 'torchao.prototype.blockwise_fp8_training' | | | | | | | | | |
| dsv3 | single | 1024 | fp8_rowwise | skipped: TorchRuntimeError: RuntimeError when making fake tensor call | | | | | | | | | |
| dsv3 | single | 1024 | fp8_rowwise_gw_hp | skipped: TorchRuntimeError: RuntimeError when making fake tensor call | | | | | | | | | |
| dsv3 | single | 1024 | fp8_tensorwise | ok | 7.156 (7.063-7.391) | 0.97 | 0.90 | 37.8 | 42 | 6.46e-02 | 9.25e-02 | 0 | - |
| dsv3 | single | 4096 | bf16 | ok | 25.859 (24.624-27.482) | 1.00 | 1.00 | 41.9 | 140 | 5.12e-03 | 5.36e-03 | 0 | - |
| dsv3 | single | 4096 | fp8_blockwise | skipped: ModuleNotFoundError: No module named 'torchao.prototype.blockwise_fp8_training' | | | | | | | | | |
| dsv3 | single | 4096 | fp8_rowwise | skipped: TorchRuntimeError: RuntimeError when making fake tensor call | | | | | | | | | |
| dsv3 | single | 4096 | fp8_rowwise_gw_hp | skipped: TorchRuntimeError: RuntimeError when making fake tensor call | | | | | | | | | |
| dsv3 | single | 4096 | fp8_tensorwise | ok | 17.647 (17.049-18.534) | 1.47 | 1.52 | 61.3 | 140 | 6.71e-02 | 9.46e-02 | 0 | - |
| dsv3 | single | 16384 | bf16 | ok | 91.358 (89.690-93.357) | 1.00 | 1.00 | 47.4 | 644 | 5.15e-03 | 5.68e-03 | 0 | - |
| dsv3 | single | 16384 | fp8_blockwise | skipped: ModuleNotFoundError: No module named 'torchao.prototype.blockwise_fp8_training' | | | | | | | | | |
| dsv3 | single | 16384 | fp8_rowwise | skipped: TorchRuntimeError: RuntimeError when making fake tensor call | | | | | | | | | |
| dsv3 | single | 16384 | fp8_rowwise_gw_hp | skipped: TorchRuntimeError: RuntimeError when making fake tensor call | | | | | | | | | |
| dsv3 | single | 16384 | fp8_tensorwise | ok | 64.706 (63.117-66.819) | 1.41 | 1.43 | 66.9 | 588 | 6.53e-02 | 9.32e-02 | 0 | - |
| qwen3_30b | grouped | 256 | grouped_bf16 | skipped: grouped GEMM needs compute capability 9.0, this GPU is 8.9 | | | | | | | | | |
| qwen3_30b | grouped | 256 | grouped_fp8 | skipped: grouped GEMM needs compute capability 9.0, this GPU is 8.9 | | | | | | | | | |
| qwen3_30b | grouped | 1024 | grouped_bf16 | skipped: grouped GEMM needs compute capability 9.0, this GPU is 8.9 | | | | | | | | | |
| qwen3_30b | grouped | 1024 | grouped_fp8 | skipped: grouped GEMM needs compute capability 9.0, this GPU is 8.9 | | | | | | | | | |
| qwen3_30b | grouped | 4096 | grouped_bf16 | skipped: grouped GEMM needs compute capability 9.0, this GPU is 8.9 | | | | | | | | | |
| qwen3_30b | grouped | 4096 | grouped_fp8 | skipped: grouped GEMM needs compute capability 9.0, this GPU is 8.9 | | | | | | | | | |
| qwen3_30b | grouped | 16384 | grouped_bf16 | skipped: grouped GEMM needs compute capability 9.0, this GPU is 8.9 | | | | | | | | | |
| qwen3_30b | grouped | 16384 | grouped_fp8 | skipped: grouped GEMM needs compute capability 9.0, this GPU is 8.9 | | | | | | | | | |
| qwen3_30b | single | 256 | bf16 | ok | 0.336 (0.334-0.340) | 1.00 | 1.00 | 21.6 | 4 | 5.16e-03 | 5.20e-03 | 0 | - |
| qwen3_30b | single | 256 | fp8_blockwise | skipped: ModuleNotFoundError: No module named 'torchao.prototype.blockwise_fp8_training' | | | | | | | | | |
| qwen3_30b | single | 256 | fp8_rowwise | skipped: TorchRuntimeError: RuntimeError when making fake tensor call | | | | | | | | | |
| qwen3_30b | single | 256 | fp8_rowwise_gw_hp | skipped: TorchRuntimeError: RuntimeError when making fake tensor call | | | | | | | | | |
| qwen3_30b | single | 256 | fp8_tensorwise | ok | 0.504 (0.465-0.555) | 0.67 | 0.88 | 14.4 | 4 | 6.44e-02 | 9.24e-02 | 0 | - |
| qwen3_30b | single | 1024 | bf16 | ok | 0.730 (0.694-0.739) | 1.00 | 1.00 | 39.7 | 8 | 5.17e-03 | 5.13e-03 | 0 | - |
| qwen3_30b | single | 1024 | fp8_blockwise | skipped: ModuleNotFoundError: No module named 'torchao.prototype.blockwise_fp8_training' | | | | | | | | | |
| qwen3_30b | single | 1024 | fp8_rowwise | skipped: TorchRuntimeError: RuntimeError when making fake tensor call | | | | | | | | | |
| qwen3_30b | single | 1024 | fp8_rowwise_gw_hp | skipped: TorchRuntimeError: RuntimeError when making fake tensor call | | | | | | | | | |
| qwen3_30b | single | 1024 | fp8_tensorwise | ok | 0.769 (0.763-0.869) | 0.95 | 1.07 | 37.7 | 12 | 6.37e-02 | 9.11e-02 | 0 | - |
| qwen3_30b | single | 4096 | bf16 | ok | 2.698 (2.543-2.749) | 1.00 | 1.00 | 43.0 | 46 | 5.44e-03 | 5.81e-03 | 0 | - |
| qwen3_30b | single | 4096 | fp8_blockwise | skipped: ModuleNotFoundError: No module named 'torchao.prototype.blockwise_fp8_training' | | | | | | | | | |
| qwen3_30b | single | 4096 | fp8_rowwise | skipped: TorchRuntimeError: RuntimeError when making fake tensor call | | | | | | | | | |
| qwen3_30b | single | 4096 | fp8_rowwise_gw_hp | skipped: TorchRuntimeError: RuntimeError when making fake tensor call | | | | | | | | | |
| qwen3_30b | single | 4096 | fp8_tensorwise | ok | 2.477 (2.440-2.546) | 1.09 | 1.17 | 46.8 | 41 | 6.40e-02 | 9.22e-02 | 0 | - |
| qwen3_30b | single | 16384 | bf16 | ok | 12.713 (11.979-13.504) | 1.00 | 1.00 | 36.5 | 189 | 5.18e-03 | 5.80e-03 | 0 | - |
| qwen3_30b | single | 16384 | fp8_blockwise | skipped: ModuleNotFoundError: No module named 'torchao.prototype.blockwise_fp8_training' | | | | | | | | | |
| qwen3_30b | single | 16384 | fp8_rowwise | skipped: TorchRuntimeError: RuntimeError when making fake tensor call | | | | | | | | | |
| qwen3_30b | single | 16384 | fp8_rowwise_gw_hp | skipped: TorchRuntimeError: RuntimeError when making fake tensor call | | | | | | | | | |
| qwen3_30b | single | 16384 | fp8_tensorwise | ok | 9.948 (9.547-10.673) | 1.28 | 1.34 | 46.6 | 186 | 6.41e-02 | 9.23e-02 | 0 | - |

## Simulated fp8 rounding error of X @ W.T (synthetic outlier activations; accuracy only)

| design | seed | M | d | h | recipe | rel error Y |
|---|---:|---:|---:|---:|---|---:|
| dryrun2 | 1234 | 512 | 512 | 768 | tensorwise | 3.719e-02 |
| dryrun2 | 1234 | 512 | 512 | 768 | rowwise | 2.844e-02 |
| dryrun2 | 1234 | 512 | 512 | 768 | blockwise_1x128_128x128 | 2.800e-02 |
| A1 | 1234 | 512 | 3072 | 768 | tensorwise | 3.721e-02 |
| A1 | 1234 | 512 | 3072 | 768 | rowwise | 3.334e-02 |
| A1 | 1234 | 512 | 3072 | 768 | blockwise_1x128_128x128 | 2.850e-02 |
| B3 | 1234 | 512 | 4096 | 768 | tensorwise | 3.745e-02 |
| B3 | 1234 | 512 | 4096 | 768 | rowwise | 3.393e-02 |
| B3 | 1234 | 512 | 4096 | 768 | blockwise_1x128_128x128 | 2.867e-02 |
| qwen3_30b | 1234 | 512 | 2048 | 768 | tensorwise | 3.765e-02 |
| qwen3_30b | 1234 | 512 | 2048 | 768 | rowwise | 3.249e-02 |
| qwen3_30b | 1234 | 512 | 2048 | 768 | blockwise_1x128_128x128 | 2.895e-02 |
| A1 | 1234 | 512 | 3072 | 768 | tensorwise | 3.721e-02 |
| A1 | 1234 | 512 | 3072 | 768 | rowwise | 3.334e-02 |
| A1 | 1234 | 512 | 3072 | 768 | blockwise_1x128_128x128 | 2.850e-02 |
| B3 | 1234 | 512 | 4096 | 768 | tensorwise | 3.745e-02 |
| B3 | 1234 | 512 | 4096 | 768 | rowwise | 3.393e-02 |
| B3 | 1234 | 512 | 4096 | 768 | blockwise_1x128_128x128 | 2.867e-02 |
| dsv3 | 1234 | 512 | 7168 | 2048 | tensorwise | 3.752e-02 |
| dsv3 | 1234 | 512 | 7168 | 2048 | rowwise | 3.501e-02 |
| dsv3 | 1234 | 512 | 7168 | 2048 | blockwise_1x128_128x128 | 2.907e-02 |
