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

## Key Mechanistic Findings & Honest Limits

1. **Hyper-Connection Muon Destabilization (`H1` partially confirmed, sharp trade-off):** Under `muon_lr=1e-4`, updating the `242` `4`-branch Hyper-Connection matrices absorbed `63.3%` of Stage-2 squared weight displacement (`HC_dW = 1.102`), slowed Stage 2 by `1.90x` (`215.8s` vs `113.7s`), and left `S2_TrainHC -> S3_PlainRLVR` with a statistically significant **`-3.65 pp` code collapse** (`CI [-7.29, -0.26]`). Freezing Hyper-Connections (`FreezeHC`, SHA-256 verified) cut `ECHO_cm` by `-32.0%` (`1.639 -> 1.114`), lifted mixed RLVR training groups `1.8x` (`11` vs `6`), eliminated syntax errors (`0/384`), and held `+1.56 pp` preference gain (`+2/-0`) at `61.98%` code (`-0.52 pp` vs `TrainHC + FixedHCFA2`, CI `[-4.69, +3.65]`).
2. **Why `FixedHCFA2` rescued the collapse but stayed flat vs Base (`0.00 pp`):** FP32 gradient-geometry telemetry showed `Hidden-CFA (lam=2.0)` gradients remained strictly orthogonal to RLVR (`cos_rl_cfa = +0.00090` / `+0.00025`), but `||g_cfa||/||g_rl||` jumped to **`23.45x` (peak `46.23x`, `cos_tot_rl = 0.165`)** on `Qwen4` (vs `3.47x` on `Qwen3.6` in Study 49). That high ratio stopped `PlainRLVR`'s `-3.65 pp` overshoot completely (`+22/-10` wins) while damping forward RLVR movement past Base. Future `Qwen4` RLVR runs should calibrate `muon_lr` down (`~3e-5`) and scale `cfa_lambda` down (`~0.2-0.5`).
3. **Cross-generation architectural invariants & Sparse-Indexer zero-grad note:**
   - `linear_attn / self_attn` squared displacement ratio reproduced **`3.037x / 3.026x / 3.009x / 2.995x`** across all four trained arms (matching `Qwen3.6`'s `3.074x` to `1.5%`).
   - `self_attn.indexer.index_qk_proj` showed **`delta_frob = 0.0`** across all arms because training/eval sequences stayed below `indexer_budget = 2048` tokens (so discrete sparse top-k indexing never activated).
   - Zero-training `Q-Restore` (`10` QSA `self_attn.q_proj` matrices rolled back to `S2_TrainHC`, `dW_removed = 0.0994`) recovered `+1.56 pp` preference (`64.84% -> 66.41%`, `+2/-0`), lowered `ECHO z` (`7.05 -> 5.35`), and held `pass@4 = 73.96%` (`-0.52 pp` on `pass@1`).
4. **Scope limits:** External `35B` architectural twin (not native ERA V5 weights or tokenizer at the production scale TSAI sets); single seed (`5050`); `muon_lr = 1e-4` was transferred unretuned from `Qwen3.6` and proved hotter on `Qwen4` (rising Stage-2 SimPO loss `0.44 -> 0.94`).

## Verification

```bash
python3 teams/10-post-training/results/study50_qwen4_deltanet_ple_hc/verify_s50.py && python -m pytest teams/10-post-training/results/study50_qwen4_deltanet_ple_hc/test_s50.py -q
```
