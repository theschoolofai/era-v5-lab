# Study 51: Qwen4-35B-A3B `FreezeHC` Causal Isolation, Calibrated Muon LR (`3e-5`), and Scale-Invariant FP32 `NormGated-HCFA (rho=0.5)`

## Motivation & Hypotheses

Study 50 (`#2252`, `seed=5050`) left two concrete questions open on `Qwen/Qwen4-35B-A3B` (`3:1` Gated DeltaNet + Qwen Sparse Attention + `256`E MoE + gated shared expert + `4`-branch Hyper-Connections + `20B` CPU-resident layer-2 3-gram PLE table):
1. **Un-isolated `PlainRLVR` collapse (flagged in `#2252` review):** `S2_TrainHC -> S3_PlainRLVR` collapsed `-3.65 pp` (`CI [-7.29, -0.26]`) at `muon_lr=1e-4`, without a matched `S2_FreezeHC -> S3_PlainRLVR` arm to isolate Hyper-Connection destabilization from missing `Hidden-CFA`.
2. **Cross-architecture LR & `||g_cfa||/||g_rl||` scaling:** Unretuned `cfa_lambda=2.0` produced `||g_cfa||/||g_rl|| = 23.45x` (peak `46.23x`) on `Qwen4` vs `3.47x` on `Qwen3.6` (`#2234`).

### Hypotheses (Fresh Seed `5151`, All Trained Arms `FreezeShared=True`, `FreezeHC=True`)
- **H-CausalHC:** Running `S2_FreezeHC_1e4 -> S3_PlainRLVR_1e4` separates whether `FreezeHC` alone prevents the `1e-4` collapse or whether `Hidden-CFA` is still required even with Hyper-Connections frozen.
- **H-LRCal:** Lowering `muon_lr` `1e-4 -> 3e-5` eliminates Stage-2 SimPO loss overshoot and improves Stage-2 preference accuracy over `1e-4`.
- **H-ScaleInv:** On `Qwen4` where `raw ||g_cfa||/||g_rl|| >> 10x`, FP32 `NormGated-HCFA (rho=0.5)` (`0.0 GiB` extra VRAM) caps `eff_r <= 0.50`, lifts `cos(g_tot, g_rl)`, and outperforms `FixedHCFA2_3e5` (`>= +1.5 pp` production promotion gate) and `PlainRLVR_3e5`.
- **H-PlainLRDominates (Rival):** At calibrated `muon_lr=3e-5` under `FreezeHC`, `PlainRLVR_3e5` matches or beats `NormGatedHCFA_3e5`.

## Setup

- **Pinned external architectural twin:** `Qwen/Qwen4-35B-A3B` at `c93e56b88723044caa5fb44d752795e41f7a0cc8` (BF16 GPU weights + FP32 `lm_head`, `20B` layer-2 PLE table frozen on CPU RAM, zero quantization).
- **Optimizer & Scope:** 100% Muon-only (`0` AdamW states, `ns_steps=5`, `partition_qkv=True`), `FreezeShared=True`, `FreezeHC=True` (routed experts, shared expert, `242` HC matrices, and CPU PLE embedding SHA-256 bit-frozen across all arms).
- **Cohorts & Hardware:** `96` held-out `rl-code-v1` problems (`384` rollouts/arm) + matched `64`-problem sub-slice + `128` clean UltraFeedback preference pairs (`0` MBPP overlap); `SEED = 5151`; `hardware: one cloud GPU` (`4224.02s` total wall across all 5 arms). Arms 3, 4, and 5 branch from the identical `S2_FreezeHC_3e5` snapshot.

## Measured Results (`out/`)

| Arm | Pref (`n=128`) | Delta Pref vs Base [95% CI] | Code `96` `pass@1` (`n=384`) | Delta `96` vs Base [95% CI] | `pass@4` (`96`) | Code `64` `pass@1` | `hard_fgt>=2` | `ECHO_cm` | `||dW||_F` | Peak VRAM |
|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|
| `Base_Qwen4` | `64.84%` | `0.00 pp` | `61.72%` (`237/384`) | `0.00 pp` | `71.88%` | `62.50%` | `0` | `0.000` | `0.000` | `119.70 GiB` |
| `S2_FreezeHC_1e4 -> S3_PlainRLVR_1e4` | **`66.41%`** | **`+1.56 pp`** `[+0.00, +3.91]` (`+2/-0`) | **`60.42%`** (`232/384`) | `-1.30 pp` `[-4.95, +2.08]` (`+13/-14`) | `70.83%` | **`60.16%`** | `4` | `1.139` | `0.914` | `123.36 GiB` |
| `S2_FreezeHC_3e5 -> S3_PlainRLVR_3e5` | `65.62%` | `+0.78 pp` `[+0.00, +2.34]` (`+1/-0`) | `59.64%` (`229/384`) | `-2.08 pp` `[-6.77, +2.34]` (`+14/-20`) | **`73.96%`** | `58.20%` | `7` | `0.819` | `0.267` | `123.36 GiB` |
| `S2_FreezeHC_3e5 -> S3_FixedHCFA2_3e5` | `64.84%` | `0.00 pp` `[+0.00, +0.00]` (`+0/-0`) | `59.11%` (`227/384`) | `-2.60 pp` `[-5.73, +0.52]` (`+8/-15`) | `67.71%` | `57.81%` | `3` | `0.929` | `0.261` | `123.36 GiB` |
| `S2_FreezeHC_3e5 -> S3_NormGatedHCFA_rho0p5_3e5` | `64.84%` | `0.00 pp` `[+0.00, +0.00]` (`+0/-0`) | `60.16%` (`231/384`) | `-1.56 pp` `[-5.47, +2.08]` (`+14/-15`) | `71.88%` | `57.42%` | `6` | `0.826` | `0.274` | `123.36 GiB` |

Intermediate Stage-2 checkpoints (`out/run.json` `intermediate_evals`, `zero_grad_skipped == 10` inactive QSA indexers on all 24 steps in both runs; `122/122` non-indexer active matrices updated):
- `s2_freezehc_1e-04`: `pref = 67.19%` (`+2.34 pp`), `loss = 0.564 -> 1.245 (step 6) -> 0.539`, `ECHO_cm = 1.045`, `||dW||_F = 0.861`, `216.3s`.
- `s2_freezehc_3e-05`: `pref = 64.84%` (`0.00 pp`), `loss = 0.564 -> 1.245 (step 6) -> 0.551`, `ECHO_cm = 0.960`, `||dW||_F = 0.257`, `131.7s`.

## Key Findings & Decision-Rule Verdicts

1. **Causal isolation arm (`H-CausalHC`) answers `#2252`'s missing comparison:** `S2_FreezeHC_1e4 -> S3_PlainRLVR_1e4` was the highest-scoring trained arm on both code (`60.42%`, `-1.30 pp` vs Base, CI `[-4.95, +2.08]`, `+13/-14`) and preference (`66.41%`, `+1.56 pp`, `+2/-0`), with `ECHO_cm = 1.139` (`-30.5%` below Study 50's `S2_TrainHC -> S3_PlainRLVR` `1.639`, where code dropped `-3.65 pp`, CI `[-7.29, -0.26]`). Caveat: comparing against Study 50's `TrainHC` arm crosses seeds (`s5151` vs `s5050`).
2. **`H-LRCal` not supported (and suggests Stage-2 batch-difficulty variance):** Both `1e-4` and `3e-5` showed the identical loss spike at step 6 (`1.24504` vs `1.24548`), which is consistent with Study 50's non-monotone Stage-2 loss reflecting mini-batch difficulty variance rather than LR divergence (one seed and one data order). Lowering `muon_lr` to `3e-5` under-stepped Stage 2 (`0.00 pp` pref gain vs `+2.34 pp` at `1e-4`) and scored slightly lower across all three `3e-5` arms (`59.11%-60.16%` vs `60.42%` at `1e-4`).
3. **FP32 `NormGated-HCFA (rho=0.5)` (`H-ScaleInv` vs rival `H-PlainLRDominates`): verified mechanically at `0.0 GiB` extra VRAM, but stays below the `+1.5 pp` decision rule this README applies:**
   - On `FixedHCFA2_3e5`, `raw ||g_cfa||/||g_rl||` averaged `20.73x` (peak `41.47x`, `cos_rl_cfa = +0.00020`, `cos_tot_rl = 0.210`).
   - `NormGatedHCFA_rho0p5_3e5` dynamically gated `7/8` updates (`raw_r` mean `27.76x` / peak `41.98x` -> `eff_r` mean `0.438` / max `0.500004`, lifting `cos_tot_rl` `4.3x` to `0.908` at identical `123.36 GiB` peak VRAM).
   - It outperformed `FixedHCFA2_3e5` by `+1.04 pp` on `96`-problem `pass@1` (`60.16%` vs `59.11%`, CI `[-2.34, +4.43]`, `+13/-10`) and `+4.17 pp` on `pass@4` (`71.88%` vs `67.71%`), with `8` updates / `6` mixed groups vs `FixedHCFA2`'s `6` updates / `4` mixed groups.
   - **Rival `H-PlainLRDominates` verdict:** `out/paired.json` partly supports `H-PlainLRDominates`: while `NormGatedHCFA_rho0p5_3e5` minus `PlainRLVR_3e5` is `+0.52 pp` (`+18/-13`) on the `96`-problem `pass@1`, it is `-0.78 pp` on the `64`-problem sub-slice (`57.42%` vs `58.20%`), `-0.78 pp` on preference (`64.84%` vs `65.62%`), and lower on `pass@4` (`71.88%` vs `73.96%`).
   - **Decision rule enforced:** Because `+1.04 pp` (CI crosses zero) is below the `+1.5 pp` decision rule this README applies and no 4-step arm beat `Base_Qwen4` (`61.72%`), we **do not** promote `--hidden-cfa-max-grad-ratio` into production `rl-loop/train.py` from this result.
4. **Raw failure anatomy (`no_code` down, `wrong` up) & architectural invariants:** Every trained arm reduced `no_code` (`73 -> 62-67`, better code-fence compliance) while increasing `wrong` (`61 -> 71-83`), showing that on an already strong `62%` code base, `24` general-chat SimPO steps + only `4` RLVR steps (`4-6` mixed groups) is too small an RLVR budget to climb above Base. `linear_attn / self_attn` squared displacement ratio again replicated the `3:1` layer ratio (`2.999 / 2.992 / 2.966 / 2.991`), and `indexer` `delta_frob == 0.0` below `2048` tokens.

## Done-Gate 1 Provenance, Merge Order & Verification

- Offline verification (`verify_s51.py`) and CPU unit tests (`test_s51.py`) run standalone on `origin/main` with zero external dependencies.
- **Recommended merge order before Study 51:** `#2171` (`pref_s38.py` + 6 shared pure-Python runner modules) -> `#2173` (`pref_s40.py`) -> `#2252` (`muon_learner_s50.py`, `pipeline_s50.py`) -> this PR. Once those land, `pipeline_s51.py` imports cleanly directly from the repository with zero external code modules (`muon_learner_s28`, `s7_capture`, `grpo`, `rollout`, `stdio_check` are already on `main`). Runtime GPU re-execution requires only the pinned HF checkpoint and SHA-256-pinned input cohorts.
- **Scope limits:** External `35B` architectural twin (not native ERA V5 weights/tokenizer at the production scale TSAI sets); single seed (`5151`); `4` RLVR steps.

```bash
python3 teams/10-post-training/results/study51_qwen4_normgate_freezehc_lr_cal/verify_s51.py
python -m pytest teams/10-post-training/results/study51_qwen4_normgate_freezehc_lr_cal/test_s51.py -q
```
