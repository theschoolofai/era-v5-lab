# fp8 expert-matmul sweep

Environment: `{"python": "3.13.16", "torch": "2.14.1+cu130", "device": "cuda", "platform": "Linux-6.6.159+-x86_64-with-glibc2.39", "torchao": "0.18.0", "gpu": "NVIDIA L4", "capability": "8.9", "cuda": "13.0", "arch_list": ["sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120"], "nvidia_smi": "NVIDIA L4, 72.00 W, 2040 MHz, 580.82.07", "git_commit": "070e794f888cd3ce3c8b90676afbed722d665c03"}`

Settings: `{"warmup": 10, "reps": 20, "rounds": 5, "compile": true, "l2_flush": true, "win_margin": 0.02, "seed": 1234, "ep": 8, "variant": "whole_expert_bf16_weights"}`

Measured on the device above. Speedup = baseline median ms / arm median ms (event time, L2 flushed); kernel speedup uses profiler GPU kernel time. single = one expert, grouped = experts/8 experts in one grouped GEMM.

## Crossover (smallest M from which the arm beats its baseline by > 2% at every larger M)

| design | arm | crossover M | note |
|---|---|---:|---|
| A1 | fp8_tensorwise | 4096 | wins from M=4096; best 1.20x at M=16384 |
| dsv3 | fp8_tensorwise | 4096 | wins from M=4096; best 1.52x at M=4096 |

## Rows

| design | family | M | arm | status | median ms (p10-p90) | speedup | kernel speedup | TFLOP/s | peak MiB | rel err Y | rel err dW | non-finite | uncovered |
|---|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| A1 | single | 4096 | bf16 | ok | 3.934 (3.672-4.253) | 1.00 | 1.00 | 44.2 | 72 | 5.68e-03 | 5.81e-03 | 0 | - |
| A1 | single | 4096 | fp8_tensorwise | ok | 3.518 (3.415-3.656) | 1.12 | 1.01 | 49.4 | 72 | 6.42e-02 | 9.24e-02 | 0 | - |
| A1 | single | 16384 | bf16 | ok | 17.605 (16.466-18.386) | 1.00 | 1.00 | 39.5 | 288 | 5.15e-03 | 5.30e-03 | 0 | - |
| A1 | single | 16384 | fp8_tensorwise | ok | 14.613 (14.123-15.203) | 1.20 | 1.33 | 47.6 | 288 | 6.43e-02 | 9.25e-02 | 0 | - |
| dsv3 | single | 4096 | bf16 | ok | 25.106 (23.599-25.661) | 1.00 | 1.00 | 43.1 | 168 | 5.12e-03 | 5.36e-03 | 0 | - |
| dsv3 | single | 4096 | fp8_tensorwise | ok | 16.496 (15.701-17.613) | 1.52 | 1.63 | 65.6 | 168 | 6.73e-02 | 9.45e-02 | 0 | - |
| dsv3 | single | 16384 | bf16 | ok | 94.031 (92.487-95.101) | 1.00 | 1.00 | 46.0 | 672 | 5.15e-03 | 5.68e-03 | 0 | - |
| dsv3 | single | 16384 | fp8_tensorwise | ok | 65.717 (63.966-67.074) | 1.43 | 1.44 | 65.9 | 672 | 6.54e-02 | 9.31e-02 | 0 | - |

## Simulated fp8 rounding error of X @ W.T (synthetic outlier activations; accuracy only)

| design | seed | M | d | h | recipe | rel error Y |
|---|---:|---:|---:|---:|---|---:|
| A1 | 1234 | 512 | 3072 | 768 | tensorwise | 3.721e-02 |
| A1 | 1234 | 512 | 3072 | 768 | rowwise | 3.334e-02 |
| A1 | 1234 | 512 | 3072 | 768 | blockwise_1x128_128x128 | 2.850e-02 |
| dsv3 | 1234 | 512 | 7168 | 2048 | tensorwise | 3.752e-02 |
| dsv3 | 1234 | 512 | 7168 | 2048 | rowwise | 3.501e-02 |
| dsv3 | 1234 | 512 | 7168 | 2048 | blockwise_1x128_128x128 | 2.907e-02 |
