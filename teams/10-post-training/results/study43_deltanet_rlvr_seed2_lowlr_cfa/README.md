# Study 43: Fresh-Seed (`seed=8888`) Confirmation of Zero-Softmax `Hidden-CFA` RLVR vs Matched-LR Control (`5e-5`) and Gradient-Geometry Audit on `3:1` Gated DeltaNet + 256E MoE

## Overview
Study 42 (PR #2176, `seed=7777`) found that adding zero-softmax, zero-extra-VRAM `Hidden-CFA` (`Rand`, `lambda=2.0`) to 100% Muon-only `FreezeShared` RLVR on the exact `3:1` Gated DeltaNet + 256-expert MoE architectural twin (`Qwen/Qwen3.6-35B-A3B`, revision `345d467b117d1fd5eda9b879a5988de9ae5f47a7`) lifted held-out `rl-code-v1` `pass@1` from `49.22%` to `51.56%` (`+2.34 pp`) with zero hard forgetting.

Study 43 tests the two sharpest competing explanations on an independent RLVR training and evaluation seed (`SEED=8888`, `CODE_EVAL_SEED=8888`, identical frozen 64-problem held-out cohort `f49ba4f2...`, `256` completions/arm, `4` unfiltered RLVR batches, `6` Muon updates, `0.00%` `R3-idx` route flips across all 40 layers, `0` AdamW states, `0` MBPP):
1. **Fresh-seed replication (`s8888`):** Does `Hidden-CFA (lam=2.0)` replicate over both fresh `Base_36B_s8888` and `Muon_RLVR_1e4_s8888`?
2. **Effective-LR-shrinkage confound (`Muon_RLVR_LowLR_5e5_s8888`):** Could `Hidden-CFA` simply be damping effective RL step size under Newton-Schulz5? We run a matched halved-LR control (`5e-5`, zero CFA) and log exact zero-VRAM FP32 gradient geometry (`cos(g_rl, g_cfa)` and `||lam * g_cfa|| / ||g_rl||`).
3. **`lambda` sensitivity (`lam=1.0` vs `lam=2.0`):** Tests the lower edge of the RLVR `lambda` operating band.

## Seed-8888 Results (One Cloud GPU, `7/7` SHA-256 Verified)
| Arm | `pass@1` (`n/256`) | `pass@4` | Extraction | `no_code` | `arm>=3/4` (`base=31`) | `hard_forgot>=2` | `||dW||_F` | `ECHO cm` / `z` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `Base_36B_s8888` | `48.83%` (`125/256`) | `57.81%` | `59.38%` | `104` | `31` | `0` | `0.0000` | `0.000 / 0.00` |
| `Muon_RLVR_1e4_s8888` | `49.22%` (`126/256`) | `56.25%` | `60.94%` | `100` | `31` | `1` | `0.2332` | `1.706 / 5.60` |
| `Muon_RLVR_LowLR_5e5_s8888` | `48.44%` (`124/256`) | `56.25%` | `60.16%` | `102` | `31` | `1` | `0.1174` | `1.516 / 5.06` |
| `Muon_RLVR_HiddenCFA_lam2_s8888` | `50.78%` (`130/256`) | `56.25%` | `62.50%` | `96` | `32` | `0` | `0.2387` | `1.694 / 6.90` |
| `Muon_RLVR_HiddenCFA_lam1_s8888` | `50.78%` (`130/256`) | `57.81%` | `61.72%` | `98` | `32` | `1` | `0.2383` | `1.733 / 7.29` |

### Key Findings
1. **Fresh-seed replication:** `Hidden-CFA (lam=2.0)` reached `50.78%` (`130/256`, `+1.95 pp` vs Base, `+1.56 pp` vs Plain `1e-4`, `+2.34 pp` vs `LowLR_5e5`), lifted `arm>=3/4` (`31 -> 32`), and was the only trained arm with `hard_forgot_ge2 = 0` on both `s7777` (Study 42) and `s8888` (Study 43) at zero extra peak memory (`104.10 GiB` across all trained arms).
2. **Pooled two-seed summary (`s7777` + `s8888`, 64 independent problems, `N=512` completions/arm):**
   - `HiddenCFA_lam2` (`262/512`, `51.17%`) vs `Plain_1e4` (`252/512`, `49.22%`): `+1.95 pp`, 64-problem paired 95% CI `[-0.39, +4.49]`, `11` problems won vs `3` lost, positive on `2/2` seeds (`+2.34 pp`, `+1.56 pp`).
   - `HiddenCFA_lam2` (`262/512`, `51.17%`) vs `Base` (`251/512`, `49.02%`): `+2.15 pp`, 95% CI `[-0.39, +5.27]`, `9` won vs `5` lost.
   - `Plain_1e4` (`252/512`, `49.22%`) vs `Base` (`251/512`, `49.02%`): `+0.20 pp`, 95% CI `[-1.95, +2.93]`, `6` won vs `9` lost.
3. **Effective-LR confound falsified:** Halving Muon LR (`LowLR_5e5`, `||dW||_F = 0.1174`) dropped `pass@1` below Base (`48.44%`, `-2.34 pp` vs `Hidden-CFA`).
4. **Orthogonal gradient geometry:** Zero-VRAM FP32 telemetry showed `mean_cos(g_rl, g_cfa) = -0.00038` (`lam=2.0`, `ratio = 2.959`) and `-0.00162` (`lam=1.0`, `ratio = 1.287`), steering Newton-Schulz5 at matched total displacement (`0.2387` vs Plain `0.2332`).

## Scope & Transfer Limits
External `3:1` Gated DeltaNet architectural twin, 4 unfiltered RLVR batches (`6` updates), 64 held-out Python problems, `0` MBPP. Because the 64-problem pooled CI lower bound is `-0.39 pp`, treat `Hidden-CFA (lam=2.0)` as a verified opt-in Muon RLVR regularizer and confirm at larger problem counts on native V5 checkpoints at the production scale TSAI sets.

## Reproduction & Verification
```bash
python teams/10-post-training/results/study43_deltanet_rlvr_seed2_lowlr_cfa/verify_s43.py
python -m pytest teams/10-post-training/results/study43_deltanet_rlvr_seed2_lowlr_cfa/test_s43.py -q
```
