# Study 70: Cross-Scale 16E-to-64E Validation of Attention-Damped Online Load-Scaled Muon on 6.9B 64-Expert OLMoE SFT

## Summary
Study 70 tests whether Study 67/68's Attention-Damped Online Load-Scaled Muon (`P = (0.69, a68)`) transfers across `40x` model scale and `4x` routed expert count (`16E/top-2 -> 64E/top-8`, `48:1` routed-to-attention matrix ratio) on `allenai/OLMoE-1B-7B-0125-Instruct` (`b89a7c4bc24fb9e55ce2543c9458ce0ca5c4650e`, `3,136` trainable 2D matrices) under strictly 100% Muon-only opt-in zero-master `#2349` `BF16_SR` (`lr = 1e-4`, `wd = 0.1`, BF16 momentum `0.95`, 5 BF16 NS5 iterations, zero AdamW, zero FP32 masters) across `7` arms (`B0, P, C, O, U, F, S`) x `2` counterbalanced fixed seeds (`7011/7012`) x `64` teacher-forced multi-domain SFT updates on firewall-clean human data (MIT `openai/gsm8k` + BSD-3-Clause `Django 3.2` functions; general retention KL evaluated on Apache-2.0 `allenai/openbookqa` + CC-BY `allenai/winogrande`, never backpropagated).

- **Decision:** `promote = False` on the strict prespecified conjunctive gate (`dL = -0.009995` missed `-0.010000` by `5e-6` nats; `P - B0` Bonf-10 `K` CI crossed zero despite both seeds improving on aggregate `K`); **`both_seeds = True`** (both seeds beat `B0` on math, code, and aggregate retention `K`, while `K_obqa` rose `+0.00416` and `K_wg` fell `-0.00902`); **`synergy = True`** (Bonf-10 family-95% ID-clustered interaction CI strictly negative on BOTH `L` and `K` across the 2 fixed training seeds); **`fan_out = False`**, **`full_rule = False`** (`median_train_ratio = 1.0049x`).
- **Primary findings (`STUDY70_VERIFY_PASS`, `15/15` committed cells, `20,000` ID-clustered bootstrap resamples across the 2 fixed training seeds; training-seed variance is not inside the ID bootstrap CI, `max C norm error = 2.974e-8`):**
  1. **Zero-retuning cross-scale transfer (`P` vs `B0`):** `P = (0.69, a68)` beat standard opt-in `#2349` Muon `B0` on **both math (`-0.00721`) and code (`-0.01278`, pooled `dL = -0.009995`, Bonf-10 `[-0.01828, -0.00232]`) and aggregate retention KL (`dK = -0.00243`, `-2.6%`; `K_obqa +0.00416`, `K_wg -0.00902`) on both fixed seeds** at `1.0049x` runtime.
  2. **Super-additive multi-step synergy (`I = (P - U) - (O - B0)`):** `dL = -0.00552 [-0.00766, -0.00336]` and `dK = -0.01273 [-0.02224, -0.00539]` (both Bonf-10 CIs strictly negative). Although Attention accounted for only `1.23%` of update energy and `10.93%` of Step-0 single-step KL (`0.00241` vs routed `0.01963`), damping Attention `0.69` (`P` vs `O`) **quenched `O`'s 64-step KL explosion by `-23.5%` (`0.11926 -> 0.09126`, `-31.7%` on seed 7011)** by stabilizing downstream frozen-router top-8 routing (`overlap: 0.96200 -> 0.96629`).
  3. **Fan-out relaxation falsified (`F - P`, `S - P`, `S - F`):** Relaxing `alpha` from `0.69` to `0.9322` (`F = (0.9322, a68)`) degraded retention KL by `+0.01224 [+0.00591, +0.01877]` (`+13.4%`) for only `-0.00319` L (`fan_out = False`). Active-set renormalized `a68` (`F`) outperformed unrenormalized ratio-EMA `a_e` (`S`) on target `L` on both seeds (`S - F = +0.00284`) at flat `K` (`-0.00058`).
  4. **Step-norm-matched global control (`P - C`, `mean g = 0.9915`):** `P` cut retention KL by `-0.01250 [-0.01587, -0.00734]` (`-12.0%`) vs `C` while trading `+0.00376` L (`dominance = False`, distinct Pareto points).

## Arm Table (`2` Fresh Seeds `7011/7012`, `64` Steps, `wd = 0.1`, `lr = 1e-4`)

| Arm | `(alpha_attn, routed)` | Target `L` | `L_math` | `L_code` | Retention `K` | `K_obqa` | `K_wg` | Top-8 Overlap | Mean Train Time |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Base` | Frozen `OLMoE` | `2.06310` | `1.92345` | `2.20276` | `0.00000` | `0.00000` | `0.00000` | `1.00000` | `0.0s` |
| `U` | `(0.69, 1)` | `0.86901` | `0.54633` | `1.19168` | `0.07841` | `0.04533` | `0.11149` | `0.97004` | `239.5s` |
| `B0` | `(1.00, 1)` | `0.85930` | `0.53651` | `1.18209` | `0.09368` | `0.05268` | `0.13469` | `0.96642` | `239.9s` |
| `P` | `(0.69, a68)` | `0.84930` | `0.52930` | `1.16931` | `0.09126` | `0.05684` | `0.12567` | `0.96629` | `241.1s` |
| `S` | `(0.9322, a_e)` | `0.84895` | `0.52955` | `1.16836` | `0.10292` | `0.06239` | `0.14344` | `0.96403` | `239.8s` |
| `F` | `(0.9322, a68)` | `0.84611` | `0.52712` | `1.16510` | `0.10350` | `0.06105` | `0.14594` | `0.96380` | `240.9s` |
| `C` | `(g_t, g_t*a68)` | `0.84555` | `0.52592` | `1.16518` | `0.10376` | `0.06143` | `0.14609` | `0.96348` | `241.9s` |
| `O` | `(1.00, a68)` | `0.84512` | `0.52563` | `1.16461` | `0.11926` | `0.07312` | `0.16540` | `0.96200` | `238.6s` |

## Paired ID-Cluster Bootstrap Contrasts (`PCG64(7099)`, `20,000` Resamples over `2` Fixed Seeds, Bonf-10 Family-95% CI)

| Contrast | `dL` (nats) | Bonf-10 CI (`L`) | `dK` (nats) | Bonf-10 CI (`K`) |
| --- | ---: | ---: | ---: | ---: |
| `P - B0` | `-0.01000` | `[-0.01828, -0.00232]` | `-0.00243` | `[-0.00728, +0.00466]` |
| `I = (P-U)-(O-B0)` | `-0.00552` | `[-0.00766, -0.00336]` | `-0.01273` | `[-0.02224, -0.00539]` |
| `P - C` | `+0.00376` | `[+0.00154, +0.00599]` | `-0.01250` | `[-0.01587, -0.00734]` |
| `F - P` | `-0.00319` | `[-0.00510, -0.00135]` | `+0.01224` | `[+0.00591, +0.01877]` |
| `S - P` | `-0.00035` | `[-0.00181, +0.00121]` | `+0.01166` | `[+0.00772, +0.01814]` |
| `S - F` (desc.) | `+0.00284` | seeds `+0.00332 / +0.00237` | `-0.00058` | seeds `+0.00096 / -0.00213` |

## Reproduction & Verification (CPU)
```bash
python verify_s70.py --persist-dir out
pytest -q test_s70.py
```
