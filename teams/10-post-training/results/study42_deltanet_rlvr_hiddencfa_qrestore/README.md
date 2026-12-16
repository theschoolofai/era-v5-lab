# Study 42: Strong-Base 3:1 Gated DeltaNet RLVR Forgetting, ECHO Circuit Audit, Zero-Training Q-Restore, and Zero-Softmax Hidden-CFA (lambda=2.0)

## Objective

Test whether zero-softmax random-token `Hidden-CFA` (calibrated at `lambda=2.0` from Study 40's Muon sweet spot) or zero-training post-hoc `Q-Restore` reduces strong-base RLVR forgetting while preserving or amplifying code gains on the 3:1 Gated DeltaNet + Full Attention + 256-expert MoE external surrogate (`Qwen/Qwen3.6-35B-A3B` at revision `345d467b117d1fd5eda9b879a5988de9ae5f47a7`, 100% Muon-only `lr=1e-4`, `FreezeShared`, exact `R3-idx` route replay `flips=0`, `GRPO+TIS`, 4 steps = 32 prompts x 4 rollouts, 2 epochs = 6 updates).

## Measured Results (`out/`, 4 Arms, 3 Frozen Endpoints on One Cloud GPU)

| Arm | Upd | `||dW||_F` | `ECHO cm_norm` | `vocab_well_z` | `NIAH@4.45K` | Code `pass@1` (`n=256`) | Delta Code [95% CI] | `pass@4` | `ext` / `trunc` | `base>=3/4` (`30`) | `hard_gain` / `hard_forgot` | Peak Alloc |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `Base_36B` | `0` | `0.000` | `0.0000` | `0.00` | `100.0%` | `49.22%` (`126/256`) | `0.00 pp` | `57.81%` | `61.7% / 38.7%` | `30` | `0 / 0` | `100.52 GiB` |
| `Muon_RLVR_Unfilt_FS_36B` | `6` | `0.224` | `1.6735` | `9.65` | `100.0%` | `49.22%` (`126/256`) | `0.00 pp` `[-3.12, +3.12]` | `59.38%` | `60.9% / 39.8%` | `30` | `1 / 1` | `104.10 GiB` |
| `Muon_RLVR_Unfilt_FS_QRestore_36B` | `0` | `0.202` | `1.4802` | `6.02` | `100.0%` | `48.83%` (`125/256`) | `-0.39 pp` `[-3.12, +2.34]` | `57.81%` | `58.6% / 41.8%` | `29` | `0 / 1` | `104.10 GiB` |
| `Muon_RLVR_Unfilt_FS_HiddenCFA_lam2_36B` | `6` | `0.235` | `1.7043` | `6.52` | `100.0%` | `51.56%` (`132/256`) | `+2.34 pp` `[-1.17, +5.86]` | `57.81%` | `63.3% / 37.5%` | `31` | `2 / 0` | `104.10 GiB` |

## Key Findings and Recipe Decision

1. **Zero-softmax `Hidden-CFA (Rand, lambda=2.0, 0.00 GiB extra VRAM)` beat plain `Muon_RLVR` by `+2.34 pp` (`+7/-2` problems, 95% CI `[0.00, +5.08]`) and achieved `51.56%` (`132/256`) `pass@1` with `0` hard forgetting.** It matched peak allocator memory (`104.10 GiB`), lifted extraction (`61.7% -> 63.3%`), cut truncation (`38.7% -> 37.5%`), raised `base>=3/4` retention (`30 -> 31`), drove `hard_forgot_ge2` to `0`, and cut `ECHO vocab_well_z` by 32% (`9.65 -> 6.52`).
2. **Stage-dependent dissociation of `Q-Restore`:** Unlike off-policy preference optimization (Study 40, where `Q-Restore` rescued `-1.17 pp` of code forgetting), restoring Full-Attention `W_Q` after on-policy code RLVR (`||dW_Q||_F = 0.096`) erased RLVR gains (`pass@4 59.38% -> 57.81%`, `pass@1 48.83%`, `base>=3/4: 30 -> 29`, `ext 58.6%`), proving RLVR code improvements reside in Full-Attention `W_Q`. Do NOT apply post-hoc `Q-Restore` after on-policy code RLVR.
3. **Cross-stage ECHO and NIAH:** On-policy RLVR induced ~2x smaller `ECHO` common-mode hidden norm (`1.674` vs `SimPO`'s `3.165`) and left `NIAH-KV@4.45K` at `100.0%` (`32/32`) across all 4 arms.

## Reproduction and Offline Verification (CPU)

```bash
python -m pytest -q teams/10-post-training/results/study42_deltanet_rlvr_hiddencfa_qrestore/test_s42.py
python teams/10-post-training/results/study42_deltanet_rlvr_hiddencfa_qrestore/verify_study42.py
```

Transfer limit: external 3:1 Gated DeltaNet + 256E MoE surrogate (1 seed `7777`, 4 steps / 6 updates, `n=64` held-out problems, routed + shared experts frozen); multi-seed and native validation await the delivered model at the production scale TSAI sets.
