# Study 52: Parallel Muon `SimPO` + `RLVR` Merging via Base-Fisher Selective Reversion on `3:1` Gated DeltaNet + `256`E MoE

## Motivation & Hypotheses

In multi-stage post-training, running Stage 2 preference optimization (`SimPO`) sequentially before Stage 3 `RLVR` couples their updates and lets Stage 2 `ECHO` common-mode drift enter Stage 3. Ayed et al. (*"Merging RL Experts: Skills Add, Drifts Compound"*, `arXiv:2612.24751`, Proposition 1, Eq. 12) showed on dense AdamW models that summing independent post-training task vectors can preserve skills while compounding KL drift superadditively, and that reverting a small budget of squared update mass (`eps = 0.03`) ranked by base diagonal Fisher curvature removes the majority of quadratic drift whenever `R(eps) > 2*sqrt(eps) - eps`.

No prior run tested whether either phenomenon holds under **100% Muon-only (`0` AdamW states, `FreezeShared=True`)** post-training on a **`3:1` Gated DeltaNet + `256`E MoE** backbone, where Newton-Schulz orthogonalized updates flatten per-matrix singular spectra and might break diagonal Fisher concentration.

### Hypotheses (Fresh Seed `5252`, All Trained Arms `100%` Muon-Only, `FreezeShared=True`)
- **H1 (Superadditive Drift & Diagonal Fisher Concentration):** Under Muon-only `SimPO` + `RLVR`, `K(Delta_S2 + Delta_S3) > K(Delta_S2) + K(Delta_S3)` (`ratio > 1.10`), and reverting the top `3%` squared-update-mass coordinates ranked by pooled base diagonal Fisher `f_c` satisfies `R(eps) > 2*sqrt(eps) - eps` (`~0.316`) and cuts measured held-out forward-KL drift vs `Par_Add`, beating both `Par_ScaledTA_MatchedDist` (matched squared L2 distance from full addition) and `Par_RandomRevert_3pct` (matched squared update mass).
- **H2 (Parallel vs Sequential `S2 -> S3`):** Compare `Par_FisherRevert_3pct` against `Seq_S2_to_S3_Plain` on code `pass@1`, held-out preference accuracy, `ECHO_cm`, and held-out KL drift. *(Scope note below: Arm 7 `Seq_S2_to_S3_Plain` did not execute before the `3500s` soft stop and is left unresolved rather than substituted from an unmatched seed.)*
- **H3 (Coordinate-Level Fisher Generalizes Module-Level `Q-Restore`):** `Par_FisherRevert_3pct` achieves lower KL drift and `ECHO_cm` than Study 40's module-level `Par_Add_QRestore` (`10` `self_attn.q_proj` matrices reset to base), and the reverted-mass breakdown reveals how much base-Fisher drift resides in `self_attn.q_proj` vs `self_attn.{k,v,o}` vs `linear_attn`.
- **H-Rival (Muon Isotropy Breakdown):** Orthogonalized Muon updates spread drift evenly across coordinates so `R(eps) <= 2*sqrt(eps) - eps` or `Par_FisherRevert_3pct` underperforms `Par_ScaledTA_MatchedDist` / `Par_RandomRevert_3pct`.

## Setup

- **Pinned external architectural twin:** `Qwen/Qwen3.6-35B-A3B` at `345d467b117d1fd5eda9b879a5988de9ae5f47a7` (`3:1` Gated DeltaNet + Full Attention, `256` routed experts `top_k=8` + gated shared expert; BF16 weights + FP32 `lm_head`).
- **Optimizer & Invariants:** 100% Muon-only (`0` AdamW parameters/states, `muon_lr=1e-4`, `ns_steps=5`, `partition_qkv=True`, `FreezeShared=True`, `R3-idx` exact route replay). All 6 completed arms passed `route_flips == 0` and exact `frozen_routed_digest` / `frozen_shared_digest` bit-freeze checks.
- **Cohorts & Hardware (`0` MBPP overlap, `SEED = 5252`, `CODE_EVAL_SEED = 5252`):**
  - Stage 2 `SimPO` branch (`Delta_S2`): `192` clean UltraFeedback pairs (`24` steps x `8` pairs).
  - Stage 3 `RLVR` branch (`Delta_S3`): `4` steps x `8` prompts x `K=4` (`max_new=768`, `TIS`, `Hidden-CFA=0.0`).
  - Base Diagonal Fisher calibration (`f_c`): `16` training-split prompts (`8` UltraFeedback train + `8` `rl-code-v1` train, disjoint from all eval sets), base-generated completions (`max_new=128`), squared gradients of token-mean log-likelihood pooled `0.5 * f_pref + 0.5 * f_code`.
  - Held-out evaluation per arm: `64` `rl-code-v1` problems x `K=4` (`256` completions/arm, `stdio_check` sandbox), `128` UltraFeedback eval pairs, `32` held-out forward-KL drift prompts (`KL(pi_0 || pi_arm)`), and `16`-pair `ECHO` probe.
  - Hardware & runtime: `one cloud GPU`, `3504.77s` total wall (`status: "STOPPED"`, `stop_reason: "soft_deadline_or_budget"` right after committing Arm 6 `Par_Add_QRestore`).

## Measured Results (`out/`, `6/7` Completed Arms, `9/9` SHA-256 Verified)

| Arm | Code `pass@1` (`n=256`) | `pass@4` (`n=64`) | `pref_acc_mean` (`n=128`) | `pref_acc_dpo` | `mean_margin` | Held-Out `KL` Drift (nats) | `KL` Reduction vs `Par_Add` | `ECHO_cm` | `vocab_well_max` | `route_flips` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Base_36B` | `50.00%` (`128/256`) | `57.81%` | `64.84%` | `n/a` | `+0.5589` | `0.000000` | `100.00%` | `0.000` | `0.000` | `0` |
| `Par_Add` (`W0+Delta_S2+Delta_S3`) | `49.61%` (`127/256`) | `56.25%` | `74.22%` | `50.78%` | `+0.5376` | `0.002934` | `0.00%` | `4.293` | `0.692` | `0` |
| `Par_FisherRevert_3pct` (`1.15%` coords) | `50.39%` (`129/256`) | `57.81%` | `68.75%` | **`52.34%`** | **`+0.6165`** | **`0.001657`** | **`+43.54%`** | **`1.880`** (`-56.2%`) | **`0.311`** (`-55.0%`) | `0` |
| `Par_ScaledTA_MatchedDist` (`scale=0.827`) | **`51.56%`** (`132/256`) | `57.81%` | `72.66%` | `49.22%` | `+0.5725` | `0.002470` | `+15.84%` | `3.561` (`-17.1%`) | `0.581` (`-16.1%`) | `0` |
| `Par_RandomRevert_3pct` (`3.00%` coords) | `50.78%` (`130/256`) | **`59.38%`** | `74.22%` | `50.78%` | `+0.5461` | `0.002986` | `-1.77%` (worse) | `4.095` (`-4.6%`) | `0.651` (`-6.0%`) | `0` |
| `Par_Add_QRestore` (`10 q_proj`) | `50.39%` (`129/256`) | `57.81%` | `74.22%` | `50.00%` | `+0.5624` | `0.002497` | `+14.91%` | `3.847` (`-10.4%`) | `0.641` (`-7.4%`) | `0` |

### Merge & Fisher Diagnostics (`out/merge_diagnostics.json`)
- Individual branch forward-KL drifts: `K(Delta_S2) = 0.002662` nats, `K(Delta_S3) = 0.001630` nats, summed `K(Delta_S2 + Delta_S3) = 0.002934` nats -> **`superadditive_ratio = 0.6836`** (`delta_cosine = +0.000125`, `euclidean_cross_term_share = 0.0071%`).
- Base diagonal Fisher concentration: `eps_realized = 0.030000` (`1.1495%` of active coordinates reverted), **`R(eps=0.03) = 93.00%`** vs Prop. 1 scaling threshold `31.64%` (`prop1_advantage = true`), and **`top_0p25pct_mass_drift_share = 81.26%`**!
- Module-group breakdown inside the top-`3%` Fisher-reverted mass:
  - `linear_attn` (Gated DeltaNet): `48.27%` of reverted mass, `28.46%` of predicted drift removed.
  - `self_attn.{k,v,o}`: `19.03%` of reverted mass, `34.72%` of predicted drift removed.
  - `self_attn.q_proj` (Study 40 `Q-Restore` target): `19.99%` of reverted mass, `19.73%` of predicted drift removed.
  - `other` (routed MoE/MLP): `12.71%` of reverted mass, `17.09%` of predicted drift removed.

## Key Findings & Verdicts

1. **H1 split (sub-additive Muon drift, strong Fisher concentration on this seed):** Contrary to dense AdamW merges in `arXiv:2612.24751`, 100% Muon-only `SimPO` + `RLVR` deltas on `3:1` DeltaNet MoE are nearly orthogonal (`cos = +0.000125`) and **sub-additive** in general forward-KL drift (`0.684x`). At the same time, on this single-seed run (`SEED = 5252`), **H-Rival is not supported**: diagonal Fisher concentration survives Muon (`R(0.03) = 93.0%` vs `31.6%` Proposition 1 threshold), and reverting `1.15%` of coordinates reduces held-out forward-KL drift by **`43.54%`** vs `15.84%` for matched-distance `Par_ScaledTA_MatchedDist` (`2.75x` weaker), `14.91%` for `Par_Add_QRestore` (`2.92x` weaker), and `-1.77%` (worse) for `Par_RandomRevert_3pct` (point estimates over `32` held-out drift prompts without bootstrap CIs).
2. **H3 confirmed on drift & `ECHO`, with an honest `eps = 0.03` trade-off on `pref_acc_mean`:** `Par_FisherRevert_3pct` slashes `ECHO_cm` **`-56.2%`** (`4.293 -> 1.880`, `5.4x` stronger than `Q-Restore`) and `vocab_well_max` **`-55.0%`** (`0.692 -> 0.311`), and the module breakdown directly explains why `Q-Restore` alone captured only `14.9%` KL / `10.4%` `ECHO` reduction (`self_attn.{k,v,o}` + `linear_attn` hold `63.2%` of predicted drift). On code `pass@1`, all 6 arms fall within overlapping paired 95% CIs (`49.61%-51.56%`; `Par_ScaledTA_MatchedDist` leads numerically at `51.56%` with `hard_forgot_ge2 = 0`, `Par_FisherRevert_3pct` is `50.39%`). On UltraFeedback `pref_acc_mean`, `Par_FisherRevert_3pct` drops `-5.47 pp` vs `Par_Add`/`RandomRevert`/`QRestore` (`68.75%` vs `74.22%`, 95% CI `[-10.94, -0.78]` vs `RandomRevert` and `QRestore`), even while achieving the **highest `mean_margin` (`+0.6165` vs `+0.5376`)** and **highest `pref_acc_dpo` (`52.34%` vs `50.78%`)**. Raw log-probs show why: `Par_Add` shifts both chosen (`+1.536`) and rejected (`+1.557`) log-probs up together (`delta_chosen - delta_rejected = -0.021`), whereas `Par_FisherRevert_3pct` strips `44%` of that common-mode shift and is the only arm with a clear positive differential gain (`+0.874` vs `+0.816`, `+0.058`).
3. **Actionable tuning implication for ERA V5 (at the production scale TSAI sets):** Because **`81.26%`** of quadratic Fisher drift already concentrates inside **`eps = 0.0025`** (`12x` smaller than `eps = 0.03`), future native ERA V5 parallel-merge evaluations should calibrate `eps in [0.0025, 0.005]` alongside `Par_ScaledTA` (`scale ~ 0.83`).
4. **Honest scope & transfer limits:** External `35B` architectural twin (not native ERA V5 weights/tokenizer at the production scale TSAI sets); single seed (`5252`); `4` RLVR steps (`64` held-out code problems); Arm 7 (`Seq_S2_to_S3_Plain`) hit the `3500s` soft stop and remains unmeasured on `SEED = 5252`.

## Verification Commands & Evidence

Standalone CPU unit tests (`37 passed, 2 skipped` on `origin/main` before `#2171`/`#2234` merge; `39/39` pass with the `#2171` stack on `PYTHONPATH`) and offline manifest/hygiene audit (`9/9` SHA-256 verified):
```bash
python3 -m pytest -q teams/10-post-training/results/study52_deltanet_muon_fisher_merge/test_s52.py
python3 teams/10-post-training/results/study52_deltanet_muon_fisher_merge/verify_s52.py teams/10-post-training/results/study52_deltanet_muon_fisher_merge/out --allow-stopped
```

Repeatable CLI invocation that produced `out/` (matching `out/run.json` defaults `max_seconds=3500`, `cap_usd=5.20`):
```bash
python3 teams/10-post-training/results/study52_deltanet_muon_fisher_merge/pipeline_s52.py \
  --vol-dir <vol_dir> --model-dir <pinned_weights_dir> --max-seconds 3500 --cap-usd 5.20
```

**Dependency / merge order:** Waits on the `#2171` stack (`#2171` -> `#2173` -> `#2176` -> `#2204` -> `#2234` -> this PR).
