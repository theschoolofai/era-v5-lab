Timing: Team 6, `results/kas_head/a100.json`, bench commit `626d078e`, NVIDIA A100-SXM4-80GB, torch 2.14.1+cu130, triton 3.8.0; N 8192, median of 20, 2 runs (JSON sha256 `3119c8ffd96e`).
Exactness: Team 4, `check_team6_arms.py`, lab `e5f2997b`, torch 2.14.1+cu130, triton 3.8.0; N 8192, parameters: KASHead init scales (the referee's --init-scale); reference KASHead float64 (JSON sha256 `08c531f6ff0b`). Gate: TSAI's, loss 1e-4, gradients 3e-2 relative (the five head parameters and dL/dh).

| impl | d | ms fwd+bwd, run 1 / 2 | x dense | peak GiB | loss diff vs fp64 | grad rel vs fp64 | bit-equal twice: default / deterministic | gate | in table |
|---|---|---|---|---|---|---|---|---|---|
| gather | 768 | 474.2 / 474.3 | 5.82 | 2.33 | 4.9e-07 | 1.8e-06 | Y / Y | PASS | yes |
| fold_cached | 768 | 108.1 / 108.3 | 1.33 | 2.55 | 3.3e-06 | 1.2e-02 | Y / Y | PASS | yes |
| fold_liger | 768 | 61.9 / 61.8 | 0.76 | 1.41 | 3.3e-06 | 4.0e-02 | Y / Y | **FAIL** | no |
| fold_cce | 768 | 98.6 / 98.8 | 1.21 | 1.06 | 3.3e-06 | 1.7e-02 | **N** / **N** | PASS | yes, not bit-repeatable |
| dense_cached | 768 | 81.3 / 81.5 | 1.00 | 2.50 | 3.3e-06 | 1.2e-02 | Y / Y | PASS | yes |
| dense_liger | 768 | 35.3 / 35.6 | 0.43 | 1.37 | 3.3e-06 | 6.5e-03 | Y / Y | PASS | yes |
| dense_cce | 768 | 71.4 / 71.5 | 0.88 | 1.38 | 3.3e-06 | 5.0e-03 | **N** / **N** | PASS | yes, not bit-repeatable |
| gather_cap | 768 | 521.2 / 520.7 | 6.40 | 2.79 | 2.4e-07 | 2.3e-06 | Y / Y | PASS | yes |
| gather | 4096 | 500.9 / 500.0 | 2.42 | 2.83 | 2.3e-08 | 2.3e-06 | Y / Y | PASS | yes |
| fold_cached | 4096 | 283.6 / 284.1 | 1.37 | 9.69 | 2.7e-05 | 1.5e-02 | Y / Y | PASS | yes |
| fold_liger | 4096 | 212.5 / 213.0 | 1.03 | 5.25 | 2.7e-05 | 3.2e-02 | Y / Y | **FAIL** | no |
| fold_cce | 4096 | 432.7 / 433.7 | 2.09 | 4.94 | 2.7e-05 | 1.0e-02 | **N** / **N** | PASS | yes, not bit-repeatable |
| dense_cached | 4096 | 206.5 / 206.9 | 1.00 | 9.54 | 2.7e-05 | 1.5e-02 | Y / Y | PASS | yes |
| dense_liger | 4096 | 135.3 / 135.4 | 0.65 | 5.66 | 2.7e-05 | 8.6e-03 | Y / Y | PASS | yes |
| dense_cce | 4096 | 362.3 / 362.6 | 1.75 | 6.79 | 2.7e-05 | 4.6e-03 | **N** / **N** | PASS | yes, not bit-repeatable |
| gather_cap | 4096 | 546.0 / 546.4 | 2.64 | 3.29 | 1.0e-07 | 2.4e-06 | Y / Y | PASS | yes |
| TSAI fused kernel, bf16 (TSAI's GPU, posted) | 768 | 79 | 0.63 | - | within 4.2e-5 (vs the fp32 head) | within 6.4e-3 (vs the fp32 head) | fp32 atomics in the backward (not bit-repeatable by design) | posted | target |
| TSAI fused kernel, bf16 (TSAI's GPU, posted) | 4096 | 100 | 0.22 | 1.43 | within 4.2e-5 (vs the fp32 head) | within 6.4e-3 (vs the fp32 head) | fp32 atomics in the backward (not bit-repeatable by design) | posted | target |
