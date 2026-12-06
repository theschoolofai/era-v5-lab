# R1 rerun: the shape values used and the three #1329 timers

Code: 95a555e488db5fa910c64b416b60d891a7a555d0. one CUDA GPU, 16 GiB (hardware type only); torch 2.14.1+cu130. Warm-up 40, timed steps 20. fp32 and bf16 times are apart and never added.

## Shape values used

| stage | width | seq_len | rows | layers | lattn_heads | kegram_n | hash_slots |
|---|---:|---:|---:|---:|---:|---:|---:|
| s4096 | 4096 | 4096 | 1 | 24 | 1 | 3 | 0 |
| s8192 | 4096 | 8192 | 1 | 24 | 1 | 3 | 0 |
| w2048_s2048_r4 | 2048 | 2048 | 4 | 16 | 1 | 3 | 0 |

Source files read (sha256, first 8): fp32_sources: kegram.py 259c8be8, lattn.py 7d32fb36; bf16_kegram_source: kegram.py 259c8be8, matches_pin True; bf16_lattn_source: lattn.py 7d32fb36, matches_pin True.

## Results (median ms per forward and backward step; MiB)

| stage | fp32 kegram_g2 | fp32 kegram_g3 | fp32 layer attention, deepest block | bf16 KE-gram step | bf16 KE-gram peak MiB | bf16 layer attention, sum over blocks | bf16 deepest block | bf16 layer attention peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| s4096 | 75.2 | 86.4 | 83.3 | 66.3 | 2330 | 1375.4 | 103.6 | 8401 |
| s8192 | 123.0 | 139.9 | OOM | 99.1 | 3186 | OOM |  |  |
| w2048_s2048_r4 | 48.7 | 56.3 | 54.9 | 49.3 | 1627 | 640.8 | 71.0 | 5585 |

## Peak memory allocated under the 90% cap (run_capped, GiB)

| stage | fp32 KE-gram (g2, g3) | fp32 layer attention, deepest block | bf16 KE-gram step | bf16 layer attention, all blocks |
|---|---:|---:|---:|---:|
| s4096 | 2.44 | 9.01 | 2.28 | 8.2 |
| s8192 | 3.3 | 12.32 | 3.11 | 12.02 |
| w2048_s2048_r4 | 1.67 | 6.01 | 1.59 | 5.45 |

Not timed: s8192 fp32_lattn_deepest_block: run_capped: out of memory under the 90% cap (this shape does not fit); s8192 bf16_lattn_all_blocks: run_capped: out of memory under the 90% cap (this shape does not fit).
