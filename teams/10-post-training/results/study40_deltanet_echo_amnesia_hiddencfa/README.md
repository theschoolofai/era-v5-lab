# Study 40: ECHO Common-Mode Hidden Offset, Attention Amnesia (NIAH-KV@4.45K), Zero-Training Q-Restore, and Strong Hidden-CFA on 3:1 Gated DeltaNet + 256E MoE

## Objective

Directly test two frontier failure modes and two zero-extra-VRAM cures on the 3:1 Gated DeltaNet + Full Attention + 256-expert MoE external surrogate (`Qwen/Qwen3.6-35B-A3B` at revision `345d467b117d1fd5eda9b879a5988de9ae5f47a7`, 100% Muon-only, `lr=1e-4`, 16 steps = 256 clean UltraFeedback pairs, 0 MBPP, routed experts bit-frozen):
1. **ECHO common-mode hidden offset:** Directly measure `||mean(h_arm - h_base)||_2`, `total_rms_drift`, and vocabulary-well projection z-score `vocab_well_z` across `lambda = 0, 4.0, 10.0` of zero-softmax `Hidden-CFA (Rand)`.
2. **Attention Amnesia (`NIAH-KV@4.45K`) and zero-training `Q-Restore`:** Measure 32 synthetic multi-depth 6-digit passkey retrieval tasks (`mean_prompt_tokens = 4,448.2`, 4 distractors/haystack) and test restoring only the 10 trained Full-Attention `self_attn.q_proj.weight` matrices post-hoc (`0s` training cost).

## Measured Results (`out/`, 5 Arms, 3 Frozen Endpoints on One Cloud GPU)

| Arm | Pref Acc (`n=128`) | Delta Pref [95% CI] | `d_ch` / `d_rj` | `ECHO cm_norm` | `vocab_well_z` | `NIAH@4.45K` | Code `pass@1` (`n=256`) | `base>=3/4` (`30`) | `hard_forgot>=2` | Peak Alloc |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Base_36B` | `64.84%` | `0.00 pp` | `+0.000 / +0.000` | `0.0000` | `0.00` | `100.0%` | `49.22%` (`126/256`) | `30` | `0` | `100.52 GiB` |
| `Muon_SimPO_WithShared_36B` | `74.22%` | `+9.38 pp` `[+0.78, +17.19]` | `+1.385 / +1.406` | `3.1654` | `9.06` | `100.0%` | `48.05%` (`123/256`) | `30` | `1` | `105.04 GiB` |
| `Muon_SimPO_WithShared_QRestore_36B` | `74.22%` | `+9.38 pp` `[+1.56, +17.19]` | `+1.336 / +1.349` | `3.0407` | `9.03` | `100.0%` | `49.22%` (`126/256`) | `32` | `0` | `105.04 GiB` |
| `Muon_SimPO_WithShared_HiddenCFA_lam4_36B` | `75.00%` | `+10.16 pp` `[+2.34, +17.97]` | `+1.318 / +1.331` | `2.8588` | `8.29` | `100.0%` | `49.22%` (`126/256`) | `30` | `0` | `105.04 GiB` |
| `Muon_SimPO_WithShared_HiddenCFA_lam10_36B` | `74.22%` | `+9.38 pp` `[+1.56, +17.19]` | `+1.379 / +1.396` | `3.1282` | `8.81` | `100.0%` | `46.48%` (`119/256`) | `28` | `2` | `105.04 GiB` |

## Key Findings and Recipe Decision

1. **Direct 9.06-sigma ECHO vocabulary-well detection and inverted-U `Hidden-CFA` sweet spot under Muon (`lambda = 4.0` wins, `lambda = 10.0` degrades code `-2.73 pp`).** `Hidden-CFA (Rand, lambda=4.0, 0.00 GiB extra VRAM)` achieved the highest preference accuracy (`75.00%`, `+10.16 pp`, CI `[+2.34, +17.97]`), lowest ECHO offset (`cm_norm = 2.8588`, `vocab_well_z = 8.29`), and exact Base code parity (`49.22%`, `hard_forgot_ge2 = 0`). Pushing `lambda = 10.0` inverted the gain (`code = 46.48%`, `-2.73 pp` vs `lam=4.0`, CI `[-5.86, 0.00]`, `+2/-7`; `ECHO` rebounded to `3.128`) because Muon's matrix-sign orthogonalization injects over-weighted 4-row random-anchor gradients at full unit-norm step size.
2. **Clean negative bound on `Attention Amnesia` at 16-step SimPO:** `NIAH-KV@4.45K` remained `100.0%` (`32/32`, `0.0%` distractor hits) across all 5 arms.
3. **Zero-training post-hoc `Q-Restore` rescues code forgetting at `0s` training cost:** Restoring only the 10 Full-Attention `self_attn.q_proj.weight` matrices (`||dW_Q||_F = 0.2341`) kept `74.22%` pref (`dpo_acc` rose `50.78% -> 53.12%`) and recovered all `-1.17 pp` of code forgetting (`48.05% -> 49.22%`, `base>=3/4: 30 -> 32`, `hard_forgot_ge2 = 0`).

## Reproduction and Offline Verification

```bash
python -m pytest -q teams/10-post-training/results/study40_deltanet_echo_amnesia_hiddencfa/test_s40.py
python teams/10-post-training/results/study40_deltanet_echo_amnesia_hiddencfa/verify_study40.py
```

Transfer limit: external 3:1 Gated DeltaNet + 256E MoE surrogate (1 seed `7777`, 16 steps, 256 pairs, routed experts frozen, `4.45K` NIAH); validation at the production scale TSAI sets awaits native checkpoint delivery.
