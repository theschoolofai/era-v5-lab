# Study 46: Sequential Stage 2 (`Muon_SimPO`) -> Stage 3 (`Muon_RLVR`) Composition and the Post-SimPO Hidden-CFA Gradient-Ratio Explosion Law

**Hardware:** one cloud GPU (3,339.78 s total wall across 5 arms + 2 Stage-2 intermediate checkpoints).
**External Surrogate:** `Qwen/Qwen3.6-35B-A3B` (`revision: 345d467b117d1fd5eda9b879a5988de9ae5f47a7`, `3:1` Gated DeltaNet + `256`E MoE + shared expert).
**Optimizer & Data Constraints:** 100% Muon-only (`FreezeShared`, `partition_qkv=True`, `0` AdamW states); pinned `rl-code-v1` (`64 x 4 = 256` held-out code rollouts/arm) + pinned `pref_train_512` / `pref_eval_128` (`0` MBPP rows, `0` closed-model data).

## Question

Studies 38/40 tested Stage 2 (`Muon_SimPO + Hidden-CFA`) in isolation and Studies 42/43 tested Stage 3 (`Muon_RLVR + Hidden-CFA`) in isolation. Study 46 measures **sequential Stage 2 -> Stage 3 composition** on the exact `3:1` Gated DeltaNet architecture:

1. Does Stage 3 `Muon_RLVR` on top of Stage 2 `Muon_SimPO` erase Stage 2 preference gains (`pref_eval_128`) or compound ECHO drift?
2. When Stage 3 RLVR applies zero-VRAM `Hidden-CFA (lam=2.0)` after Stage 2 (`SimPO + HCFA4`), how does anchoring to Base (`h*_base`) compare with anchoring to Stage 2 (`h*_stage2`) vs plain `FreezeShared` `SimPO -> RLVR`?

## Results (Seed `7777`, All 5 Arms `COMPLETE`, All Freeze Digests PASS)

| Arm | `pref_eval_128` | `code pass@1` (`256`) | `code` vs Base (95% CI) | `code pass@4` | `no_code` / `syntax` | `mean_tok` | `hard_forgot_ge2` | `ECHO_cm` (`z`) | `||g_cfa||/||g_rl||` | `cos(g_tot,g_rl)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Base_36B` | `64.84%` | `50.00%` (`128`) | `0.00` | `60.94%` | `97` / `2` | `502.4` | `0` (`31` `>=3/4`) | `0.000` (`0.00`) | -- | -- |
| `S2_PlainSimPO` | `71.09%` | `50.39%` (`129`) | `+0.39 pp` `[-1.95, +3.12]` | `56.25%` | `101` / `1` | `502.2` | `0` (`32`) | `2.081` (`8.74`) | -- | -- |
| `S2_PlainSimPO_to_S3_PlainRLVR` | `71.09%` | `51.56%` (`132`) | `+1.56 pp` `[-1.56, +4.69]` | `57.81%` | `96` / `0` | `502.0` | `0` (`32`) | `2.093` (`8.73`) | `0.000` | `1.000` |
| `S2_HCFA4_to_S3_HCFA2_AnchorBase` | `70.31%` | `45.31%` (`116`) | `-4.69 pp` `[-9.77, 0.00]` | `54.69%` | `109` / `3` | `542.3` | `4` (`28`) | `2.135` (`9.00`) | `6.306x` | `+0.2267` |
| `S2_HCFA4_to_S3_HCFA2_AnchorStage2` | `71.09%` | `42.97%` (`110`) | `-7.03 pp` `[-11.72, -3.12]` | `53.12%` | `118` / `10` | `558.0` | `3` (`26`) | `2.190` (`8.31`) | `3.031x` | `+0.3915` |

## Key Findings

1. **Plain `FreezeShared` `Muon_SimPO -> Muon_RLVR` composes cleanly without extra regularization:** It retains `100%` of Stage 2 preference gains (`71.09% -> 71.09%`, `+6.25 pp` vs Base, 95% CI `[0.00, +12.50]`, `+13/-5` pairs), raises code `pass@1` to **`51.56%` (`132/256`, `0` syntax errors, `0` hard-forgotten base problems)**, and outperforms both stacked `Hidden-CFA` arms with CIs strictly above zero (`+6.25 pp` `[+0.78, +12.11]` vs `AnchorBase`; `+8.59 pp` `[+3.12, +14.45]` vs `AnchorStage2`).
2. **Post-SimPO Hidden-CFA gradient-ratio explosion under Muon:** Unlike isolated Stage 3 RLVR from Base (Studies 42-43), applying fixed `Hidden-CFA (lam=2.0)` after Stage 2 SimPO caused `||g_cfa|| / ||g_rl||` to explode to **`6.31x`** (peak `15.03x`) under `AnchorBase` and **`3.03x`** (jumping `0.0 -> 3.71x` after just one Muon step in the post-SimPO high-curvature regime!) under `AnchorStage2`. Under Muon orthogonalization, this lowered `cos(g_tot, g_rl)` to `0.068-0.341`, bloated completion length (`502 -> 542 / 558` tokens), raised `no_code` (`96 -> 109 / 118`) and `syntax` errors (`0 -> 3 / 10`), and caused `3-4` hard-forgotten code problems.
3. **Production implication (for `#2166` -> `#2194`):** Keep `hidden_cfa_lambda = 0.0` (default OFF) when running Stage 3 `FreezeShared` RLVR sequentially after Stage 2 SimPO; any future post-SimPO Hidden-CFA RLVR arm must gate `lambda` dynamically so `||g_cfa|| / ||g_rl|| <= 1.0`.

## Scope and Limits

- External `3:1` Gated DeltaNet surrogate (`Qwen3.6-35B-A3B`), 1 seed (`7777`), 24 Stage-2 SimPO steps + 4 Stage-3 RLVR batches; re-verify at the production scale TSAI sets once post-training data is GO.

## Offline Verification

```bash
python teams/10-post-training/results/study46_deltanet_s2_to_s3_composition/verify_s46.py
python -m pytest teams/10-post-training/results/study46_deltanet_s2_to_s3_composition/test_s46.py -q
```
