# Study 38: Muon-Only Preference Optimization and Zero-Softmax Hidden-CFA on a 3:1 Gated DeltaNet + 256-Expert MoE Surrogate

## Objective

Test whether Study 37's 100% Muon-only preference optimization findings (zero-ref-VRAM SimPO, FreezeShared vs WithShared, Cached-Ref DPO) and Study 36's zero-softmax Hidden-CFA retention anchor transfer to the 3:1 Gated DeltaNet + Full Attention + 256-expert MoE architecture in a strong-base code regime (49.22% base pass@1 on held-out `rl-code-v1`).

## Setup and Provenance

- **Pinned external surrogate:** `Qwen/Qwen3.6-35B-A3B` at revision `345d467b117d1fd5eda9b879a5988de9ae5f47a7` (30 Gated DeltaNet layers, 10 Full Attention layers, 256 routed experts + gated shared expert). Routed experts are bit-frozen across all arms (`frozen_routed_digest` verified before and after every arm).
- **Optimizer:** 100% Muon-only (`lr=1e-4`, `momentum=0.95`, `ns_steps=5`, zero AdamW states).
- **Data:** 256 train / 128 eval clean UltraFeedback preference pairs (0 MBPP overlap), 16 optimizer steps (batch 16 pairs), seed `7777`. Held-out code evaluation uses the frozen 64-problem x 4-sample = 256-rollout `rl-code-v1` cohort (`ordered_cohort_sha256`: `f49ba4f21d15f41a6b43c6239d3e2c01ec9a2874e4e1230cda80f3fd40a12123`).
- **Hardware:** one cloud GPU (all 5 arms ran sequentially in one process on matched hardware).

## Measured Results (`out/`)

| Arm | Pref Acc (`n=128`) | Delta Pref [95% CI] | `dpo_acc` | `d_ch` / `d_rj` | Code `pass@1` (`n=256`) | Delta Code [95% CI] | Code `pass@4` | Base `>=3/4` (`30`) | `||dW||_F` | Peak Alloc |
|---|---:|---|---:|---:|---:|---|---:|---:|---:|---:|
| `Base_36B` | `64.84%` | `0.00 pp` | `0.00%` | `+0.000 / +0.000` | `49.22%` (`126/256`) | `0.00 pp` | `57.81%` | `30` | `0.000` | `100.52 GiB` |
| `Muon_SimPO_1e4_WithShared_36B` | `74.22%` | `+9.38 pp` `[+0.78, +17.97]` (`+21/-9`) | `50.78%` | `+1.409 / +1.437` | `48.05%` (`123/256`) | `-1.17 pp` `[-3.12, +0.78]` | `56.25%` | `29` | `0.616` | `105.04 GiB` |
| `Muon_SimPO_1e4_FreezeShared_36B` | `71.88%` | `+7.03 pp` `[+1.56, +13.28]` (`+12/-3`) | `50.78%` | `+0.935 / +0.911` | `48.44%` (`124/256`) | `-0.78 pp` `[-4.30, +2.73]` | `56.25%` | `29` | `0.504` | `104.10 GiB` |
| `Muon_SimPO_1e4_WithShared_HiddenCFA_36B` | `74.22%` | `+9.38 pp` `[+0.78, +17.97]` (`+21/-9`) | `49.22%` | `+1.376 / +1.393` | `50.39%` (`129/256`) | `+1.17 pp` `[-2.34, +5.08]` | `56.25%` | `31` | `0.619` | `105.04 GiB` |
| `Muon_DPO_1e4_FreezeShared_36B` | `67.19%` | `+2.34 pp` `[-1.56, +6.25]` (`+5/-2`) | `61.72%` | `+0.499 / +0.395` | `48.83%` (`125/256`) | `-0.39 pp` `[-3.91, +3.12]` | `57.81%` | `30` | `0.543` | `104.10 GiB` |

## Key Findings

1. **Zero-ref-VRAM Muon SimPO transfers to 3:1 Gated DeltaNet + 256E MoE and beats Cached-Ref DPO on preference ranking.** `Muon_SimPO_1e4_WithShared` and `WithShared_HiddenCFA` both gained `+9.38 pp` (`64.84% -> 74.22%`, CI `[+0.78, +17.97]`, `+21/-9`), and `FreezeShared` gained `+7.03 pp` (`71.88%`, CI `[+1.56, +13.28]`, `+12/-3`), beating matched `Cached-Ref DPO` (`67.19%`) by `+4.69 pp` (CI `[+0.78, +9.38]`, `+7/-1`). As in Study 37, DPO at `beta=0.1, lr=1e-4` overshot its own training loss (`0.693 -> 1.277`).
2. **Common-mode log-prob shift under SimPO and shared-expert contribution.** Unregularized `SimPO_WithShared` lifted both chosen (`+1.409`) and rejected (`+1.437`) token log-probs together and slipped `-1.17 pp` on held-out code (`48.05%`, `+2/-5` problems, `no_code 98 -> 104`). Freezing the 120 shared-expert matrices cut that common-mode shift by 35% (`+0.935 / +0.911`), raised `mean_margin` above Base (`+0.583` vs `+0.559`), and kept `code` tighter (`48.44%`). `Cached-Ref DPO` held common-mode drift 3x tighter (`+0.499 / +0.395`, `pass@4 = 57.81%`).
3. **Zero-softmax Hidden-CFA (`lambda=1.0`, `0.00 GiB` extra VRAM) kept 100% of SimPO's preference gain and reached the highest code `pass@1` (`50.39%`).** Adding `Hidden-CFA` to `SimPO_WithShared` matched peak allocator memory (`105.04 GiB`), preserved all 128 preference outcomes (`74.22%`), and reached `50.39%` (`129/256`, `+2.34 pp` vs plain `SimPO_WithShared`, `+6/-3` problems, `base>=3/4: 30 -> 31`). Caveat: the `+2.34 pp` code delta over plain SimPO has 95% bootstrap CI `[-0.39, +5.86]` on `n=64` at 1 seed, and `step16 cfa_loss = 0.0363` was gentle (~3.3% of SimPO loss); stronger `lambda` calibration is needed to test full common-mode suppression.
4. **3:1 Gated DeltaNet vs Full Attention Muon displacement parity.** Under Muon, per-matrix Frobenius displacement equalized across attention types: `linear_attn` (60 matrices, `||dW||_F = 0.430`, `0.0555` RMS/matrix) vs `self_attn` (20 matrices, `||dW||_F = 0.245`, `0.0548` RMS/matrix), giving squared-norm ratio `3.07x` matching the 3:1 layer ratio.

## Transfer Limits

This is a 1-seed (`7777`), 16-step, 256-pair study on an external 3:1 Gated DeltaNet + 256E MoE surrogate with routed experts frozen. Native validation awaits the delivered model at the production scale TSAI sets.

## Reproduction and Offline Verification

This folder also bundles the shared pure-Python runner modules (`train_s28.py`, `study_io.py`, `recovery.py`, `s8_capture.py`, `verify_s19.py`, `verify_service.py`, resolving `muon_learner_s28`, `s7_capture`, `grpo`, `rollout`, and `stdio_check` directly from the repository) so Study 38 and all downstream DeltaNet/Qwen4 studies (`#2171 -> #2173 -> #2176 -> #2184 -> #2204 -> #2234 -> #2252`) import and run directly from the repository with pinned model revisions and SHA-256-identified input cohorts.

```bash
python -m pytest -q teams/10-post-training/results/study38_deltanet_35b_muon_pref_cfa/test_s38.py
python teams/10-post-training/results/study38_deltanet_35b_muon_pref_cfa/verify_study38.py
```
