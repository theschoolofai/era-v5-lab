# fp8 expert-matmul sweep

Environment: `{"python": "3.13.16", "torch": "2.14.1+cu130", "device": "cuda", "platform": "Linux-6.6.159+-x86_64-with-glibc2.39", "torchao": "0.18.0", "gpu": "NVIDIA L4", "capability": "8.9", "cuda": "13.0", "arch_list": ["sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120"], "nvidia_smi": "NVIDIA L4, 72.00 W, 2040 MHz, 580.82.07", "git_commit": "070e794f888cd3ce3c8b90676afbed722d665c03"}`

Settings: `{"warmup": 10, "reps": 20, "rounds": 5, "compile": true, "l2_flush": true, "win_margin": 0.02, "seed": 1234, "ep": 8, "variant": "per_linear_fp32_weights"}`

Measured on the device above. Speedup = baseline median ms / arm median ms (event time, L2 flushed); kernel speedup uses profiler GPU kernel time. single = one expert, grouped = experts/8 experts in one grouped GEMM.

## Crossover (smallest M from which the arm beats its baseline by > 2% at every larger M)

| design | arm | crossover M | note |
|---|---|---:|---|
| A1 | fp8_tensorwise | 16384 | wins from M=16384; best 1.05x at M=16384 |
| dsv3 | fp8_tensorwise | 16384 | wins from M=16384; best 1.27x at M=16384; non-finite at M=4096 (excluded) |

## Rows

| design | family | M | arm | status | median ms (p10-p90) | speedup | kernel speedup | TFLOP/s | peak MiB | rel err Y | rel err dW | non-finite | uncovered |
|---|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| A1 | single | 4096 | bf16 | ok | 5.102 (4.872-5.298) | 1.00 | 1.00 | 34.1 | 92 | 5.95e-03 | 6.05e-03 | 0 | - |
| A1 | single | 4096 | fp8_tensorwise | ok | 5.076 (5.024-5.196) | 1.01 | 0.99 | 34.3 | 96 | 6.40e-02 | 9.24e-02 | 0 | - |
| A1 | single | 16384 | bf16 | ok | 20.176 (19.806-21.426) | 1.00 | 1.00 | 34.5 | 380 | 5.44e-03 | 5.55e-03 | 0 | - |
| A1 | single | 16384 | fp8_tensorwise | ok | 19.264 (19.011-19.695) | 1.05 | 1.10 | 36.1 | 384 | 6.42e-02 | 9.25e-02 | 0 | - |
| dsv3 | single | 4096 | bf16 | ok | 27.096 (25.553-28.073) | 1.00 | 1.00 | 39.9 | 196 | 5.41e-03 | 5.60e-03 | 0 | - |
| dsv3 | single | 4096 | fp8_tensorwise | invalid_nonfinite | 21.164 (20.661-21.754) | 1.28 | 1.30 | 51.1 | 224 | 6.72e-02 | - | 1684480 | - |
| dsv3 | single | 16384 | bf16 | ok | 99.538 (98.502-101.699) | 1.00 | 1.00 | 43.5 | 868 | 5.44e-03 | 5.91e-03 | 0 | - |
| dsv3 | single | 16384 | fp8_tensorwise | ok | 78.163 (74.314-79.124) | 1.27 | 1.31 | 55.4 | 896 | 6.53e-02 | 9.32e-02 | 0 | - |

## Simulated fp8 rounding error of X @ W.T (synthetic outlier activations; accuracy only)

| design | seed | M | d | h | recipe | rel error Y |
|---|---:|---:|---:|---:|---|---:|
| A1 | 1234 | 512 | 3072 | 768 | tensorwise | 3.721e-02 |
| A1 | 1234 | 512 | 3072 | 768 | rowwise | 3.334e-02 |
| A1 | 1234 | 512 | 3072 | 768 | blockwise_1x128_128x128 | 2.850e-02 |
| dsv3 | 1234 | 512 | 7168 | 2048 | tensorwise | 3.752e-02 |
| dsv3 | 1234 | 512 | 7168 | 2048 | rowwise | 3.501e-02 |
| dsv3 | 1234 | 512 | 7168 | 2048 | blockwise_1x128_128x128 | 2.907e-02 |
