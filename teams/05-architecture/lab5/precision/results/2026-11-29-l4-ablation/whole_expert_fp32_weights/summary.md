# fp8 expert-matmul sweep

Environment: `{"python": "3.13.16", "torch": "2.14.1+cu130", "device": "cuda", "platform": "Linux-6.6.159+-x86_64-with-glibc2.39", "torchao": "0.18.0", "gpu": "NVIDIA L4", "capability": "8.9", "cuda": "13.0", "arch_list": ["sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120"], "nvidia_smi": "NVIDIA L4, 72.00 W, 2040 MHz, 580.82.07", "git_commit": "070e794f888cd3ce3c8b90676afbed722d665c03"}`

Settings: `{"warmup": 10, "reps": 20, "rounds": 5, "compile": true, "l2_flush": true, "win_margin": 0.02, "seed": 1234, "ep": 8, "variant": "whole_expert_fp32_weights"}`

Measured on the device above. Speedup = baseline median ms / arm median ms (event time, L2 flushed); kernel speedup uses profiler GPU kernel time. single = one expert, grouped = experts/8 experts in one grouped GEMM.

## Crossover (smallest M from which the arm beats its baseline by > 2% at every larger M)

| design | arm | crossover M | note |
|---|---|---:|---|
| A1 | fp8_tensorwise | 4096 | wins from M=4096; best 1.16x at M=16384 |
| dsv3 | fp8_tensorwise | 4096 | wins from M=4096; best 1.42x at M=16384 |

## Rows

| design | family | M | arm | status | median ms (p10-p90) | speedup | kernel speedup | TFLOP/s | peak MiB | rel err Y | rel err dW | non-finite | uncovered |
|---|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| A1 | single | 4096 | bf16 | ok | 3.922 (3.717-4.184) | 1.00 | 1.00 | 44.3 | 68 | 5.68e-03 | 5.81e-03 | 0 | - |
| A1 | single | 4096 | fp8_tensorwise | ok | 3.655 (3.612-3.823) | 1.07 | 1.01 | 47.6 | 58 | 6.38e-02 | 9.24e-02 | 0 | - |
| A1 | single | 16384 | bf16 | ok | 16.083 (15.619-16.879) | 1.00 | 1.00 | 43.3 | 284 | 5.15e-03 | 5.30e-03 | 0 | - |
| A1 | single | 16384 | fp8_tensorwise | ok | 13.863 (13.557-14.404) | 1.16 | 1.20 | 50.2 | 274 | 6.42e-02 | 9.25e-02 | 0 | - |
| dsv3 | single | 4096 | bf16 | ok | 24.013 (22.834-24.917) | 1.00 | 1.00 | 45.1 | 140 | 5.12e-03 | 5.36e-03 | 0 | - |
| dsv3 | single | 4096 | fp8_tensorwise | ok | 17.151 (16.748-17.845) | 1.40 | 1.44 | 63.1 | 140 | 6.71e-02 | 9.46e-02 | 0 | - |
| dsv3 | single | 16384 | bf16 | ok | 87.897 (86.275-89.053) | 1.00 | 1.00 | 49.3 | 644 | 5.15e-03 | 5.68e-03 | 0 | - |
| dsv3 | single | 16384 | fp8_tensorwise | ok | 62.099 (60.741-63.071) | 1.42 | 1.45 | 69.7 | 588 | 6.53e-02 | 9.32e-02 | 0 | - |

## Simulated fp8 rounding error of X @ W.T (synthetic outlier activations; accuracy only)

| design | seed | M | d | h | recipe | rel error Y |
|---|---:|---:|---:|---:|---|---:|
| A1 | 1234 | 512 | 3072 | 768 | tensorwise | 3.721e-02 |
| A1 | 1234 | 512 | 3072 | 768 | rowwise | 3.334e-02 |
| A1 | 1234 | 512 | 3072 | 768 | blockwise_1x128_128x128 | 2.850e-02 |
| dsv3 | 1234 | 512 | 7168 | 2048 | tensorwise | 3.752e-02 |
| dsv3 | 1234 | 512 | 7168 | 2048 | rowwise | 3.501e-02 |
| dsv3 | 1234 | 512 | 7168 | 2048 | blockwise_1x128_128x128 | 2.907e-02 |
