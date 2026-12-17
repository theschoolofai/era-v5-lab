# Study 50: Cross-Architecture Muon Post-Training Transfer & 4-Branch Hyper-Connection Ablation on `Qwen/Qwen4-35B-A3B`

## Objective

Test whether Team 10's 100% Muon-only `FreezeShared` post-training stack (`S2_PlainSimPO -> S3_FixedHCFA2 (AnchorStage2)` from Study 49 `#2234`) transfers to **`Qwen/Qwen4-35B-A3B`** (`Apache-2.0`, pinned revision `c93e56b88723044caa5fb44d752795e41f7a0cc8`, `SEED = 5050`), which keeps the `3:1` Gated DeltaNet + `256`E `top_k=8` MoE + gated shared-expert core while adding:
- a `20B` (`10M`-vocab) layer-2 3-gram PLE/Engram embedding table (`(160003584, 128)`, kept frozen on host CPU RAM with zero quantization, `66.09 GiB` active BF16 GPU weights, `125.91 GiB` peak GPU memory on one cloud GPU),
- `4`-branch Gated Residual Hyper-Connections (`hc_count = 4`, `242` 2D matrices), and
- Qwen Sparse Attention (`indexer_budget = 2048`, `10` layers).

Evaluation uses `96` pinned held-out `rl-code-v1` problems (`384` samples/arm; `1.5x` Study 49) while also reporting the exact `64`-problem Study 28-49 matched sub-slice (`256` samples/arm) and `128` held-out UltraFeedback preference pairs (`hardware: one cloud GPU`, `3484.18s` wall, `0` AdamW states, `0` route flips).

## Main Results (`out/*.json` and `out/paired.json`)

| Arm | Pref % (`n=128`) | Code96 `pass@1` (`n=384`) | Code96 `pass@4` | Code64 `pass@1` (`n=256`) | `solved>=3` (`96`) | `hard_forgot>=2` | `syntax` err | `ECHO_cm` (`z`) | Total `dW` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Base_Qwen4` | `64.84%` | `62.50%` (`240`) | `75.00%` | `62.50%` (`160`) | `57/96` | `0` | `5` | `0.000` (`0.00`) | `0.000` |
| `S2_TrainHC -> S3_PlainRLVR` | `65.62%` | `58.85%` (`226`) | `68.75%` | `57.81%` (`148`) | `55/96` | `2` | `2` | `1.639` (`6.47`) | `1.480` |
| `S2_TrainHC -> S3_FixedHCFA2` | `64.84%` | **`62.50%`** (`240`) | **`73.96%`** | **`62.89%`** (`161`) | **`58/96`** | `3` | `2` | `1.338` (`7.05`) | `1.438` |
| `S2_FreezeHC -> S3_FixedHCFA2_FreezeHC` | **`66.41%`** | `61.98%` (`238`) | `71.88%` | `61.33%` (`157`) | `57/96` | `2` | **`0`** | **`1.114`** (`5.40`) | `0.869` |
| `S2_TrainHC -> S3_FixedHCFA2 + Q-Restore` | **`66.41%`** | `61.98%` (`238`) | **`73.96%`** | `60.94%` (`156`) | `55/96` | `2` | `1` | `1.326` (`5.35`) | `1.435` |

### Intermediate Stage-2 SimPO Diagnostics (`24` Muon steps, `lr=1e-4`, `FreezeShared`)

| Stage-2 Arm | Wall (s) | Pref % | `ECHO_cm` (`z`) | `total_dW` | `HC_dW` (% of `dW^2`) | `LA_dW` | `SA_dW` | `LA/SA` sq-ratio | `ple_proj_dW` | `indexer_dW` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `S2_PlainSimPO_TrainHC` | `215.8s` | `67.97%` | `1.460` (`6.70`) | `1.385` | `1.102` (`63.3%`) | `0.707` | `0.406` | `3.037x` | `0.141` | `0.000` |
| `S2_PlainSimPO_FreezeHC` | `113.7s` (`1.90x` faster) | `65.62%` | `1.265` (`5.64`) | `0.845` | `0.000` (`0.0%`) | `0.711` | `0.409` | `3.026x` | `0.144` | `0.000` |

## Paired 95% Bootstrap Contrasts (`10,000` Problem-Cluster Resamples)

- `S2_TrainHC -> S3_PlainRLVR` minus `Base_Qwen4`: **`-3.65 pp`** `[-7.29, -0.26]` (`+9/-19`, strictly below zero on `96` problems; `-4.69 pp` `[-9.38, -0.39]` on `64`-problem slice).
- `S2_TrainHC -> S3_FixedHCFA2` minus `S2_TrainHC -> S3_PlainRLVR`: **`+3.65 pp`** `[-0.26, +7.55]` (`+22/-10` wins on `96` problems; **`+5.08 pp`** `[-0.39, +10.55]`, `+17/-7` on `64`-problem slice).
- `S2_FreezeHC -> S3_FixedHCFA2_FreezeHC` minus `S2_TrainHC -> S3_PlainRLVR`: **`+3.13 pp`** `[-0.52, +6.77]` (`+18/-8` wins on `96` problems).
- `S2_FreezeHC -> S3_FixedHCFA2_FreezeHC` minus `Base_Qwen4` (preference): **`+1.56 pp`** `[+0.00, +3.91]` (`+2/-0` pairs, zero lost).
- `S2_TrainHC -> S3_FixedHCFA2 + Q-Restore` minus `Base_Qwen4` (preference): **`+1.56 pp`** `[+0.00, +3.91]` (`+2/-0` pairs, zero lost).

## Hypotheses Tested

- **H-Transfer:** On `Qwen/Qwen4-35B-A3B`, `S2_TrainHC -> S3_FixedHCFA2 (AnchorStage2, lam=2.0)` outperforms `S2_TrainHC -> S3_PlainRLVR` on `96`-problem `rl-code-v1` while preserving Stage-2 preference accuracy.
- **H1 (`HC-Destabilization`):** Updating the `242` `4`-branch Hyper-Connection mixing matrices under unit-norm Muon NS5 amplifies hidden-state drift (`ECHO_cm`) and harms retention; freezing them (`FreezeHC`) lowers `ECHO_cm` and improves stability/retention.
- **H2 (`HC-Plasticity`):** Hyper-Connections carry necessary cross-stream adaptation during post-training; freezing them reduces preference or code performance vs `TrainHC`.

## Key Mechanistic Findings & Honest Limits

1. **Hyper-Connection ablation (`H1` vs `H2`: isolated on one seed in Stage 2 and under `FixedHCFA2`; NOT isolated for `PlainRLVR`):**
   - *Isolated Stage-2 comparison (`S2_PlainSimPO_TrainHC` vs `S2_PlainSimPO_FreezeHC`):* Updating the `242` `4`-branch Hyper-Connection matrices absorbed `63.3%` of Stage-2 squared weight displacement (`HC_dW = 1.102 / 1.385`), increased Stage-2 wall time `1.90x` (`215.8s` vs `113.7s`), and yielded higher `ECHO_cm` (`1.460` vs `1.265`) with higher Stage-2 pref (`67.97%` vs `65.62%`). Lab Rule 6 gradient-coverage check (`out/run.json` `intermediate_evals`): on every one of the `24` Stage-2 steps, `zero_grad_skipped == 10` for BOTH `TrainHC` (`374` active matrices -> `364` non-zero-grad updated) and `FreezeHC` (`132` active matrices -> `122` non-zero-grad updated); the `10` skipped matrices in both arms are `self_attn.indexer.index_qk_proj.weight` (inactive below `indexer_budget = 2048` tokens). Thus the `1.90x` Stage-2 speed difference comes strictly from skipping `242` active Hyper-Connection matrices (`342.4M` parameters), with zero unintended zero-grad masking elsewhere.
   - *Isolated Stage-3 comparison under `FixedHCFA2` (`S2_TrainHC -> S3_FixedHCFA2` vs `S2_FreezeHC -> S3_FixedHCFA2_FreezeHC`):* `FreezeHC` lowered `ECHO_cm` (`1.338 -> 1.114`), lifted mixed RLVR training groups (`7 -> 11`), eliminated syntax errors (`2 -> 0`), and improved preference (`64.84% -> 66.41%`, `+1.56 pp` vs Base, CI `[+0.00, +3.91]`, `+2/-0`), while code `pass@1` differed by `-0.52 pp` (`61.98%` vs `62.50%`, CI `[-4.69, +3.65]`).
   - *Un-isolated `PlainRLVR` collapse caveat:* `S2_TrainHC -> S3_PlainRLVR` dropped `-3.65 pp` below Base (`CI [-7.29, -0.26]`, `+9/-19`). Because this study did NOT run a `S2_FreezeHC -> S3_PlainRLVR` arm, the Hyper-Connection contribution to the `PlainRLVR` collapse is **not** isolated from the missing `Hidden-CFA` effect; `S2_FreezeHC -> S3_PlainRLVR` is the exact follow-up arm needed to separate them.
2. **Why `FixedHCFA2` held Base (`0.00 pp`) rather than surging past Base:** `S2_TrainHC -> S3_FixedHCFA2` scored `+3.65 pp` above `S2_TrainHC -> S3_PlainRLVR` (`62.50%` vs `58.85%`, `+22/-10` wins), though its paired 95% CI vs `PlainRLVR` crosses zero on one seed (`[-0.26, +7.55]`; `+5.08 pp` `[-0.39, +10.55]` on the `64`-problem slice). FP32 gradient-geometry telemetry showed `Hidden-CFA (lam=2.0)` gradients remained strictly orthogonal to RLVR (`cos_rl_cfa = +0.00090` / `+0.00025`), but `||g_cfa||/||g_rl||` reached **`23.45x` (peak `46.23x`, `cos_tot_rl = 0.165`)** on `Qwen4` (vs `3.47x` on `Qwen3.6` in open Study 49 `#2234`). That high ratio damped forward RLVR movement past Base. Retuning `muon_lr` (e.g., `~3e-5`, **untested here**) and `cfa_lambda` (e.g., `~0.2-0.5`, **untested here**) are proposed next-run hypotheses only.
3. **Architectural observations & `Q-Restore`:**
   - `linear_attn / self_attn` squared displacement ratio measured **`3.037x / 3.026x / 3.009x / 2.995x`** across the four trained arms (closely matching the `3.074x` ratio reported on `Qwen3.6` in open Study 38 `#2171`).
   - `self_attn.indexer.index_qk_proj` showed **`delta_frob = 0.0`** across all arms because training/eval sequences stayed below `indexer_budget = 2048` tokens (so discrete sparse top-k indexing never activated).
   - Zero-training `Q-Restore` (`10` QSA `self_attn.q_proj` matrices rolled back to `S2_TrainHC`, `dW_removed = 0.0994`) gave `66.41%` preference (`+1.56 pp` vs Base, CI `[+0.00, +3.91]`, `+2/-0`), lowered `ECHO z` (`7.05 -> 5.35`), and held `pass@4 = 73.96%` (`-0.52 pp` on `pass@1`).
4. **Done-Gate 1 runner provenance, merge order & scope limits:**
   - Offline artifact verification (`verify_s50.py`) and standalone CPU unit tests (`test_s50.py`) run cleanly on `origin/main` with zero external dependencies (using `muon_learner_s28.py` and `hybrid_optim.py` already on `main`).
   - **Recommended merge order before `#2252`:** `#2171` (`pref_s38.py` + shared pure-Python runner modules `train_s28.py`, `study_io.py`, `recovery.py`, `s8_capture.py`, `verify_s19.py`, `verify_service.py`) -> `#2173` (`pref_s40.py`) -> `#2252` (this PR; `#2234` is a README cross-reference only, not a runtime code import).
   - **Self-contained repo runner provenance:** Once `#2171` and `#2173` are merged onto `main`, `pipeline_s50.py` and `muon_learner_s50.py` import cleanly directly from the repository with zero external code modules (`muon_learner_s28`, `s7_capture`, `grpo`, `rollout`, and `stdio_check` are already on `main`). Runtime GPU re-execution requires only the pinned HF checkpoint (`Qwen/Qwen4-35B-A3B@c93e56b88723044caa5fb44d752795e41f7a0cc8`) and the SHA-256-pinned input cohorts (`ordered_cohort_sha256` in `out/`).
   - External `35B` architectural twin (not native ERA V5 weights or tokenizer at the production scale TSAI sets); single seed (`5050`); `muon_lr = 1e-4` was transferred unretuned from `Qwen3.6` and ran hot on `Qwen4` (rising Stage-2 SimPO loss `0.44 -> 0.94`).

## Verification

```bash
python3 teams/10-post-training/results/study50_qwen4_deltanet_ple_hc/verify_s50.py && python -m pytest teams/10-post-training/results/study50_qwen4_deltanet_ple_hc/test_s50.py -q
```
