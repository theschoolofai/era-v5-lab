# fp8 expert-matmul sweep

Environment: `{"python": "3.13.16", "torch": "2.14.1+cu130", "device": "cuda", "platform": "Linux-6.6.159+-x86_64-with-glibc2.39", "torchao": "0.18.0", "gpu": "NVIDIA L4", "capability": "8.9", "cuda": "13.0", "arch_list": ["sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120"], "nvidia_smi": "NVIDIA L4, 72.00 W, 2040 MHz, 580.82.07", "git_commit": "070e794f888cd3ce3c8b90676afbed722d665c03"}`

Settings: `{"warmup": 10, "reps": 20, "rounds": 5, "compile": true, "l2_flush": true, "win_margin": 0.02, "seed": 1234, "ep": 8, "variant": "per_linear_bf16_weights"}`

Measured on the device above. Speedup = baseline median ms / arm median ms (event time, L2 flushed); kernel speedup uses profiler GPU kernel time. single = one expert, grouped = experts/8 experts in one grouped GEMM.

## Crossover (smallest M from which the arm beats its baseline by > 2% at every larger M)

| design | arm | crossover M | note |
|---|---|---:|---|
| A1 | fp8_tensorwise | 4096 | wins from M=4096; best 1.08x at M=16384 |
| dsv3 | fp8_tensorwise | 16384 | wins from M=16384; best 1.31x at M=16384; non-finite at M=4096 (excluded) |

## Rows

| design | family | M | arm | status | median ms (p10-p90) | speedup | kernel speedup | TFLOP/s | peak MiB | rel err Y | rel err dW | non-finite | uncovered |
|---|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| A1 | single | 4096 | bf16 | ok | 4.954 (4.795-5.215) | 1.00 | 1.00 | 35.1 | 96 | 5.95e-03 | 6.05e-03 | 0 | - |
| A1 | single | 4096 | fp8_tensorwise | ok | 4.785 (4.699-4.942) | 1.04 | 1.00 | 36.4 | 96 | 6.42e-02 | 9.25e-02 | 0 | - |
| A1 | single | 16384 | bf16 | ok | 20.416 (19.655-22.359) | 1.00 | 1.00 | 34.1 | 384 | 5.44e-03 | 5.55e-03 | 0 | - |
| A1 | single | 16384 | fp8_tensorwise | ok | 18.832 (18.703-19.983) | 1.08 | 1.07 | 36.9 | 384 | 6.44e-02 | 9.25e-02 | 0 | - |
| dsv3 | single | 4096 | bf16 | ok | 26.839 (25.302-28.239) | 1.00 | 1.00 | 40.3 | 224 | 5.41e-03 | 5.60e-03 | 0 | - |
| dsv3 | single | 4096 | fp8_tensorwise | invalid_nonfinite | 19.118 (18.492-20.423) | 1.40 | 1.50 | 56.6 | 224 | 6.73e-02 | - | 1211392 | - |
| dsv3 | single | 16384 | bf16 | ok | 102.948 (100.496-105.096) | 1.00 | 1.00 | 42.1 | 896 | 5.44e-03 | 5.91e-03 | 0 | - |
| dsv3 | single | 16384 | fp8_tensorwise | ok | 78.793 (77.566-79.913) | 1.31 | 1.34 | 54.9 | 896 | 6.55e-02 | 9.31e-02 | 0 | - |

## Simulated fp8 rounding error of X @ W.T (synthetic outlier activations; accuracy only)

| design | seed | M | d | h | recipe | rel error Y |
|---|---:|---:|---:|---:|---|---:|
| A1 | 1234 | 512 | 3072 | 768 | tensorwise | 3.721e-02 |
| A1 | 1234 | 512 | 3072 | 768 | rowwise | 3.334e-02 |
| A1 | 1234 | 512 | 3072 | 768 | blockwise_1x128_128x128 | 2.850e-02 |
| dsv3 | 1234 | 512 | 7168 | 2048 | tensorwise | 3.752e-02 |
| dsv3 | 1234 | 512 | 7168 | 2048 | rowwise | 3.501e-02 |
| dsv3 | 1234 | 512 | 7168 | 2048 | blockwise_1x128_128x128 | 2.907e-02 |
