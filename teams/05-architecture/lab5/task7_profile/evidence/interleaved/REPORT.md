# Interleaved comparison

Block differences are candidate minus eager in ms. Negative values favor the candidate.

| Seed | Arm | Median step ms | Step SD ms | Scored tokens/s | Median block difference ms | Block difference range ms |
|---|---|---:|---:|---:|---:|---:|
| 1234 | baseline | 205.62 | 6.99 | 488.6 | 0.00 | 0.00 to 0.00 |
| 1234 | gate_up | 205.48 | 6.94 | 490.8 | -1.33 | -4.19 to 4.38 |
| 1234 | qkv | 203.67 | 7.21 | 494.3 | -2.75 | -11.18 to 7.80 |
| 1234 | sdpa | 205.11 | 5.94 | 489.3 | 0.09 | -11.30 to 5.51 |
| 1235 | baseline | 211.82 | 5.67 | 468.1 | 0.00 | 0.00 to 0.00 |
| 1235 | gate_up | 210.97 | 5.64 | 471.3 | -1.28 | -14.92 to 11.03 |
| 1235 | qkv | 210.00 | 5.53 | 472.9 | -2.37 | -6.68 to 8.53 |
| 1235 | sdpa | 211.14 | 5.38 | 468.1 | -0.17 | -4.90 to 10.85 |
