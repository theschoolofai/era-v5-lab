# Study 49: Unconfounded Post-SimPO `Hidden-CFA` (`Fixed` vs FP32 `NormGated rho=0.5`) and Stage-Order Comparison (`SimPO -> RLVR` vs `RLVR -> SimPO` + `Q-Restore`) on `3:1` Gated DeltaNet + 256E MoE

## Research Question

Study 46 (`#2204`, seed `7777`) observed that `S2_PlainSimPO -> S3_PlainRLVR` composed cleanly on `Qwen/Qwen3.6-35B-A3B` (`3:1` Gated DeltaNet + Full Attention + `256`E MoE + gated shared expert, `FreezeShared` Muon-only), whereas `S2_HCFA4 -> S3_HCFA2` collapsed (`42.97%-45.31%` code `pass@1`) while `||g_cfa|| / ||g_rl||` jumped to `3x-15x`. However, Study 46's stacked arms also changed Stage 2 (`HCFA4` vs `PlainSimPO`).

Study 49 removes that confound on fresh seed `9999` (`Qwen/Qwen3.6-35B-A3B@345d467b117d1fd5eda9b879a5988de9ae5f47a7`, `FreezeShared` 100% Muon-only, `hardware: one cloud GPU`, wall `4137.25s`, `0` MBPP rows) by branching all three `S2 -> S3` arms from the **exact same `S2_PlainSimPO` checkpoint** and adding a reverse-order `S3 -> S2 (+ Q-Restore)` comparison:

1. `Base_36B`
2. `S2_PlainSimPO_to_S3_PlainRLVR` (2nd-seed check joining Study 46 `#2204` `s7777`)
3. `S2_PlainSimPO_to_S3_FixedHCFA2` (unconfounded `AnchorStage2, lam=2.0` from `S2_PlainSimPO`)
4. `S2_PlainSimPO_to_S3_NormGatedHCFA_rho0p5` (same `S2_PlainSimPO` + `AnchorStage2`, rescaling ONLY the CFA gradient component in FP32 so `||g_cfa||_2 <= 0.5 * ||g_rl||_2` before Newton-Schulz5)
5. `S3_RLVR_HCFA2_to_S2_PlainSimPO` (reverse stage order: `Base -> RLVR+HCFA2 -> PlainSimPO`)
6. `S3_RLVR_HCFA2_to_S2_PlainSimPO_QRestore` (zero-training rollback of the `10` `self_attn.q_proj` matrices back to the Stage-3 snapshot)

## Results Table (Fresh Seed `9999`, `out/*.json` and `out/paired.json`)

| Arm | Held-Out Pref (`n=128`) | `d_pref` vs Base (`95%` CI) | Code `pass@1` (`n=256`) | `d_code` vs Base (`95%` CI) | Code `pass@4` | `solved>=3` (`Base=28`) | `hard_forgot_ge2` | `ECHO cm` | `Peak VRAM` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Base_36B` | `64.84%` | `0.00 pp` | `47.66%` (`122/256`) | `0.00 pp` | `57.81%` | `28/64` | `0` | `0.0000` | `104.1 GiB` |
| `S2_PlainSimPO -> S3_PlainRLVR` | **`74.22%`** | `+9.38 pp [+1.56, +17.19]` | `49.22%` (`126/256`) | `+1.56 pp [-1.95, +5.47]` | `56.25%` | `32/64` | **`0`** | `3.4518` | `104.1 GiB` |
| `S2_PlainSimPO -> S3_FixedHCFA2` | **`74.22%`** | `+9.38 pp [+1.56, +17.19]` | **`51.56%` (`132/256`)** | **`+3.91 pp [+0.00, +8.59]`** | **`62.50%`** | `32/64` | `1` | `3.4653` | `104.1 GiB` |
| `S2_PlainSimPO -> S3_NormGatedHCFA (rho=0.5)` | `72.66%` | `+7.81 pp [+0.00, +15.62]` | **`51.56%` (`132/256`)** | `+3.91 pp [-0.39, +8.59]` | `59.38%` | **`33/64`** | **`0`** | `3.4424` | `104.1 GiB` |
| `S3_RLVR_HCFA2 -> S2_PlainSimPO` | **`74.22%`** | `+9.38 pp [+1.56, +17.19]` | `49.22%` (`126/256`) | `+1.56 pp [-2.34, +5.47]` | `56.25%` | `30/64` | `1` | `3.2052` | `104.1 GiB` |
| `S3_RLVR_HCFA2 -> S2_PlainSimPO + QRestore` | **`74.22%`** | `+9.38 pp [+2.34, +16.41]` | `49.22%` (`126/256`) | `+1.56 pp [-1.56, +5.08]` | `57.81%` | `31/64` | **`0`** | `2.9903` | `104.1 GiB` |

Intermediate shared checkpoints (`out/run.json` `intermediate_evals`):
- `S2_PlainSimPO`: `pref = 73.44%`, `ECHO_cm = 3.4575`, `dW = 0.7360`.
- `S3_Base_to_RLVR_HCFA2`: `pref = 65.62%`, `ECHO_cm = 0.2912`, `dW = 0.1574`.

## Gradient-Geometry Telemetry (`out/*.json` `s3_grad_geometry_summary`)

| Arm | `s3` Updates | Raw `||g_cfa||/||g_rl||` (mean / max) | Effective `||g_cfa||/||g_rl||` (mean / max) | Gated Updates | `cos(g_rl, g_cfa)` | `cos(g_tot, g_rl)` |
|---|---:|---:|---:|---:|---:|---:|
| `S2_Plain -> S3_FixedHCFA2` | `4` | `3.466` / `5.789` | `3.466` / `5.789` | `0/4` | `-0.0041` | `+0.4127` |
| `S2_Plain -> S3_NormGatedHCFA (rho=0.5)` | `6` | `3.906` / `6.800` | **`0.417` / `0.500`** | **`5/6`** | `+0.0003` | **`+0.9120`** |
| `S3_Base_to_RLVR_HCFA2` (first stage of Arm 5) | `4` | `2.660` / `5.424` | `2.660` / `5.424` | `0/4` | `+0.0002` | `+0.4812` |

## Key Findings and Honest Bounds

1. **Removing Study 46's Stage-2 `HCFA4` confound reverses the post-SimPO `Hidden-CFA` collapse on seed `9999`.** Even though `raw ||g_cfa|| / ||g_rl||` still reached `3.28x-5.79x` after `S2_PlainSimPO`, branching `S3_FixedHCFA2 (AnchorStage2)` from `S2_PlainSimPO` (without `HCFA4` in Stage 2) did NOT collapse: it reached `51.56%` `pass@1` (`+3.91 pp` vs Base, CI `[+0.00, +8.59]`, `+11/-5`), `62.50%` `pass@4`, and `74.22%` pref (`+9.38 pp`, CI `[+1.56, +17.19]`). This directly supports the Stage-2 `HCFA4` confound identified in Study 46 (`#2204`) review.
2. **FP32 `NormGated-HCFA (rho=0.5)` works mechanically at `0.0 GiB` extra VRAM (`104.1 GiB`), but ties `FixedHCFA2` on code `pass@1`.** It capped `5/6` updates (`raw_r` up to `6.80 -> 0.50`, lifting `cos(g_tot, g_rl)` from `+0.4127` to `+0.9120`), matched `51.56%` (`132/256`, `0.00 pp` diff vs `FixedHCFA2`, CI `[-3.91, +4.30]`), achieved the highest `solved>=3` (`33/64`), `0` hard forgetting (`0` vs `1`), `0` syntax errors (`0` vs `1`), and shortest outputs (`488.5` tok), while scoring `-1.56 pp` lower on pref (`72.66%` vs `74.22%`, CI `[+0.00, +3.91]`) and `-3.12 pp` on `pass@4`. Because `NormGated` did not outperform unconfounded `FixedHCFA2` on `pass@1`, we do not add `--hidden-cfa-max-grad-ratio` to production `rl-loop` from this single-seed result alone.
3. **Second-seed confirmation of `S2_PlainSimPO -> S3_PlainRLVR`.** Joining Study 46 (`#2204`, `s7777`: `71.09%` pref, `51.56%` code, `+1.56 pp`, `hard_forgot_ge2=0`), seed `9999` gave `74.22%` pref (`+9.38 pp`, `0` erasure vs `73.44%` intermediate `S2_PlainSimPO`), `49.22%` code (`+1.56 pp` vs `47.66%` Base), and `hard_forgot_ge2 = 0`.
4. **Stage-order comparison on one seed (`s9999`):** `S3_RLVR_HCFA2 -> S2_PlainSimPO` tied `S2_PlainSimPO -> S3_PlainRLVR` (`74.22%` pref, `49.22%` code, `0.00 pp` diff CI `[-3.91, +3.91]`), while trailing both `S2_PlainSimPO -> S3 (+AnchorStage2 HCFA)` arms by `-2.34 pp` code `pass@1` (CIs overlap zero: `[-1.56, +6.64]` and `[-1.56, +6.25]`). Zero-training `Q-Restore` (rolling back `10` `self_attn.q_proj` matrices to the Stage-3 snapshot) preserved `74.22%` pref, lowered `ECHO_cm` (`3.2052 -> 2.9903`), cleared `hard_forgot_ge2` (`1 -> 0`), and lifted `pass@4` (`56.25% -> 57.81%`) with `pass@1` unchanged at `49.22%`.

## Scope Limits and Verification

- Single-seed comparison (`s9999`) for the unconfounded `FixedHCFA2`, `NormGatedHCFA`, and `S3 -> S2` arms (`S2_Plain -> S3_Plain` now has two seeds across `#2204` and this study); pairwise code CIs between trained arms cross zero (`n=64` tasks). Transfer at the production scale TSAI sets remains to be measured on Dry Run 3 / main run.
- Offline verification:
  - `python3 teams/10-post-training/results/study49_deltanet_normgate_stage_order/verify_s49.py`
  - `python -m pytest teams/10-post-training/results/study49_deltanet_normgate_stage_order/test_s49.py -q`
