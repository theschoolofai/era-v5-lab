# Study 37: First 100% Muon-Only MoE Preference Optimization (`SimPO`, `SimPO+NLL`, `SimPO+HiddenCFA`, `Cached-Ref DPO`) with Held-Out Functional Code Verification

## Motivation

Upstream `#2129` added `sft/convert_pref.py` and 8 preference datasets (`preference-pair-v1`), while V5 training is Muon-only across all stages (`#1683`). Before writing a production preference trainer, Team 10 needed direct evidence on a real MoE model answering four questions:
1. Does Muon's RLVR learning-rate floor (`1e-5` stall vs `1e-4` working floor, Study 24) also govern preference optimization?
2. Does RLVR's shared-expert freeze rule (`FreezeShared`, Studies 24-25) help or hurt under dense supervised preference gradients?
3. How do zero-reference-memory objectives (`SimPO`, `SimPO+NLL`, `SimPO+HiddenCFA`, and one-time offline `Cached-Ref DPO`) compare on held-out preference accuracy, base log-prob drift, and **held-out functional code execution** (`rl-code-v1`, `64 x 4 = 256` isolated verifier rollouts)?
4. Does preference optimization on general chat pairs (`0` MBPP overlap) cause a functional code alignment tax?

## Setup

- **Model:** `Qwen/Qwen1.5-MoE-A2.7B-Chat` (`revision = ec052fda178e241c7c443468d2fa1db6618996be`, 60 routed + 1 shared expert, 24 layers).
- **Optimizer:** 100% Muon-only (`adamw_params = 0`, `ns_steps = 5`, `momentum = 0.95`, Nesterov, `skip_zero_grad = True`). Routed experts frozen on every arm (SHA-256 verified before and after); zero live reference model kept in GPU memory during training.
- **Pinned Inputs:**
  - Preference splits (`argilla/ultrafeedback-binarized-preferences-cleaned`, pinned revision `770076f077c4c5e298498fa32f804857f46d5134`, `0` MBPP overlap): 512 train pairs (Phase 1 seed `7777` uses offset 0..255; Phase 2 seed `8888` uses disjoint offset 256..511; 32 Muon steps x 8 pairs/step, `BATCH_PAIRS = 8`, `STEPS = 32` entries in `step_logs`) and 128 held-out eval pairs (`pref_train_512.jsonl` SHA-256 `7a4a99cbb8e643f09f7c5618c7dd197c9956cbf6b667d46f9087001eebd0157c`, `pref_eval_128.jsonl` SHA-256 `c9104e40a0bd69177cfde02b68fe26667b71eb4fa11cd97cdc9236f69d52cfd4`).
  - Held-out functional code: `rl-code-v1` (`64` held-out problems x `4` samples = `256` rollouts) scored by the exact Study 24/25/31 isolated subprocess verifier.
- **Hardware:** `one cloud GPU` for training and evaluation (`1,377.64 s` total across all 9 arms); `CPU` for unit tests and report verification.

## Results (All 9 Arms Complete, 11/11 SHA-256 Verified, 0 Freeze Violations)

| Arm | Seed / Offset | Objective | Muon LR | Shared Expert | Held-Out `pref_acc` | `dpo_acc` | `d_ch_lp` / `d_rj_lp` | Code `pass@1` | `pass@4` | Extraction | `\|\|dW\|\|_F` | Wall |
|---|---:|---|---:|---|---:|---:|---|---:|---:|---:|---:|---:|
| `Base` | - | - | 0 | Frozen | 64.06% | n/a* | +0.0000 / +0.0000 | 1.95% (5/256) | 4.69% | 27.3% | 0.0000 | 91.2 s |
| `Muon_SimPO_1e5_WithShared_s7777` | 7777 / 0 | SimPO | 1e-5 | Trainable | 64.06% (+0.00 pp) | 57.81% | +0.0118 / +0.0040 | 2.73% (+0.78 pp) | 7.81% | 27.3% | 0.1188 | 157.7 s |
| `Muon_SimPO_1e4_WithShared_s7777` | 7777 / 0 | SimPO | 1e-4 | Trainable | **65.62% (+1.56 pp)** | 57.03% | +0.0878 / +0.0435 | 2.73% (+0.78 pp) | 7.81% | 31.6% | 1.1889 | 155.8 s |
| `Muon_SimPO_1e4_FreezeShared_s7777` | 7777 / 0 | SimPO | 1e-4 | Frozen | 64.06% (+0.00 pp) | 60.16% | +0.0490 / +0.0261 | 2.73% (+0.78 pp) | 7.81% | 28.1% | 0.4696 | 133.2 s |
| `Muon_SimPO_1e4_FreezeShared_NLL_s7777` | 7777 / 0 | SimPO+NLL | 1e-4 | Frozen | 64.06% (+0.00 pp) | 50.78% | +0.2079 / +0.2351 | 1.95% (+0.00 pp) | 6.25% | 25.8% | 0.4496 | 137.3 s |
| `Muon_SimPO_1e4_FreezeShared_CFA_s7777` | 7777 / 0 | SimPO+HiddenCFA | 1e-4 | Frozen | 64.06% (+0.00 pp) | 64.06% | +0.0069 / -0.0197 | 1.95% (+0.00 pp) | 4.69% | 27.0% | 0.4618 | 142.2 s |
| `Muon_DPO_1e4_FreezeShared_s7777` | 7777 / 0 | Cached-Ref DPO | 1e-4 | Frozen | 64.06% (+0.00 pp) | 64.84% | +0.0406 / +0.0160 | **3.12% (+1.17 pp)** | **9.38%** | 27.7% | 0.4985 | 136.0 s |
| `Muon_s37_winner_s8888` | 8888 / 256 | SimPO | 1e-4 | Trainable | **65.62% (+1.56 pp)** | **75.00%** | -0.0073 / -0.0958 | **3.91% (+1.95 pp)** | **9.38%** | **42.2%** | 1.2069 | 158.2 s |
| `Muon_SimPO_1e4_WithShared_s8888` | 8888 / 256 | SimPO | 1e-4 | Trainable | **67.19% (+3.12 pp)** | **71.09%** | +0.0057 / -0.0860 | **4.69% (+2.73 pp)** | **9.38%** | **44.5%** | 1.2059 | 156.5 s |

*`Base` `dpo_acc` is `n/a` (reported as `0.00%` in JSON because policy equals reference and exact ties count as losses, so `per_pair_wins_dpo` is all zero).*

### Paired Bootstrap Contrasts vs `Base` (2,000 resamples over 128 pairs / 64 problems; unadjusted across 16 vs-Base + 28 pairwise contrasts)

- `Muon_s37_winner_s8888`: code `+1.95 pp` unadjusted 95% CI `[+0.39, +3.52]` (`+5/-0` problems, unadjusted interval excludes zero); pref `+1.56 pp` `[+0.00, +3.91]` (`+2/-0` pairs).
- `Muon_SimPO_1e4_WithShared_s8888`: pref `+3.12 pp` unadjusted 95% CI `[+0.78, +6.25]` (`+4/-0` pairs, unadjusted interval excludes zero); code `+2.73 pp` `[+0.78, +5.08]` (`+6/-0` problems, unadjusted interval excludes zero).
- `Muon_DPO_1e4_FreezeShared_s7777`: code `+1.17 pp` `[+0.00, +2.73]` (`+3/-0` problems); `dpo_acc = 64.84%`.
- `Muon_SimPO_1e4_FreezeShared_NLL_s7777`: pref `+0.00 pp` `[-3.12, +3.12]` (`+2/-2`), code `+0.00 pp` `[-1.56, +1.56]` (`+2/-2`), `dpo_acc = 50.78%` (falsified).

## Key Decisions & Takeaways

1. **Zero-ref-memory Muon-only SimPO works and shows no functional code tax here (small-count signal):** At `lr = 1e-4` (`WithShared`), 32 Muon steps on general preference pairs lifted held-out `pref_acc` to `65.62%-67.19%` (`dpo_acc = 71.1%-75.0%`) and raised held-out code `pass@1` from `5/256 (1.95%)` to `10/256 (3.91%)` and `12/256 (4.69%)` on the two `s8888` executions (`pass@4 4.69% -> 9.38%`, cutting `no_code` from `186/256` to `142-148/256`). This is a small-count signal (Fisher `p = 0.29` and `0.14` on completions; problem-level sign tests `+5/-0 p = 0.063` and `+6/-0 p = 0.031`).
2. **Do not add `+0.5 * NLL` to Muon-only SimPO:** Adding NLL inflated rejected log-probs (`+0.2351`) more than chosen log-probs (`+0.2079`), dropping `mean_margin` below Base (`+0.314 -> +0.287`), collapsing `dpo_acc` to `50.78%`, and reducing code extraction (`27.3% -> 25.8%`).
3. **Shared-expert freeze vs `WithShared` is inconclusive on preference accuracy (`+2/-0` net pairs on one seed, not significant):** On seed `7777`, `WithShared` vs `FreezeShared` was `+1.56 pp` pref (`+2/-0` pairs, unadjusted 95% CI `[+0.00, +3.91]`, sign `p = 0.50`; not significant). `FreezeShared` reduced peak allocator usage by `6.19 GiB` and weight displacement `2.53x`, making it an opt-in memory/anchoring lever rather than a mandatory default for preference optimization.
4. **Hidden-CFA pinned base drift `7.1x` tighter on seed `7777` with zero offline ref log-probs (`+9.0 s` overhead), while Cached-Ref DPO gives full DPO at identical peak memory to SimPO:** On seed `7777`, `SimPO+HiddenCFA` kept `d_ch_lp = +0.0069` (vs `+0.0490`, ratio `7.1x`) and pushed `d_rj_lp = -0.0197`, with `dpo_acc = 64.06%` vs `60.16%` (`+9/-4` pairs vs `FreezeShared`, sign `p = 0.27`; `Cached-Ref DPO` `64.84%`). Over the 32 steps, `Cached-Ref DPO` loss fell from `0.693` to a minimum of `0.439` at step `26` before rising to `1.005` at step `32` (`beta=0.1, lr=1e-4`), while `SimPO` step losses were non-monotone (`16-19` of `31` step-to-step transitions increased) even as endpoints finished lower (`1e-5 s7777`: `1.236 -> 0.656`; `1e-4 WithShared s7777`: `1.236 -> 0.666`, min `0.416` at step 4; `s8888`: `0.971 -> 0.598` / `0.593`, min `0.260`).
5. **Muon LR floor (`1e-5` stall):** `Muon 1e-5` flipped `0/128` preference pairs (`||dW|| = 0.119`), confirming Study 24's Muon LR scaling law extends to preference optimization.

## Scope, Determinism Note & Transfer Limits

- Phase-1 Tier-1 selected `Muon_SimPO_1e4_WithShared`, so `Muon_s37_winner_s8888` and `Muon_SimPO_1e4_WithShared_s8888` executed the identical configuration back-to-back on `seed=8888` (minor BF16 backward / CUDA RNG non-determinism gave `||dW|| = 1.2069` vs `1.2059`, `0.08%` difference). That is **one** seed-`8888` configuration repeated, not two independent seeds; independent seed evidence is seed `7777` (`+1.56 pp` pref, `+3/-1` pairs, unadjusted 95% CI `[-1.56, +4.69]`) plus one seed-`8888` configuration (`+5/-0` and `+6/-0` code problems with unadjusted 95% CIs excluding zero).
- Surrogate model (`Qwen1.5-MoE-A2.7B-Chat`, standard attention + `60+1` MoE) differs from ERA V5's 3:1 Gated DeltaNet + KAS architecture at the production scale TSAI sets. Short 32-step horizon and low `Base` code `pass@1` (`1.95%`) mean capability retention on a strong-base model requires separate verification.

## Verification Commands (`CPU`)

```bash
python -m pytest -q teams/10-post-training/results/study37_muon_pref_opt_moe/test_s37.py
python teams/10-post-training/results/study37_muon_pref_opt_moe/verify_study37.py
```
