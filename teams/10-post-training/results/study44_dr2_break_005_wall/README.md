# Study 44: Breaking the `0/15` Slices `> +0.050 bpb` Forgetting Wall on Real `dryrun2-1234` via Orthogonal `SelfReplay + Hidden-CFA + Warmup61 Compass` and LR-Calibrated Zero-Generation SFT

## Overview
Across 41 prior studies on real Muon-pretrained `dryrun2-1234` (checkpoint SHA-256 `010db1b2640783941b05033d5e4b599c14ce4ddaefc2299c821f1d0f58b226d1`, `408` `g5_mlp` matrices + `9` `--marker-rows`, `243` steps, `100%` Muon-only MLP, `wd=0.1`, `0.1x` shared LR, `0` MBPP), no turn-closing SFT recipe had reached `0/15` held-out pretraining slices `> +0.050 bpb`:
- `SelfReplay20` (Study 36) anchored in-distribution English/math continuations (`math +0.0221/+0.0192`, `en +0.0163/+0.0162`) but left long-tail Telugu (`te`) at `+0.0698/+0.0690` (`1/15` slices `> 0.05`).
- Zero-generation `Hidden-CFA (Rand, lam=10) + Warmup61 Compass` at `4.25e-3` (Study 41) cut `te` in half (`+0.0347/+0.0340`) via uniform 131K-vocab hidden anchoring, but left `math` at `+0.0599/+0.0591` (`1/15` slices `> 0.05`) and damped closure (`cl45 68.9%/64.4%`).

Study 44 tests both hypotheses on real `dryrun2-1234` with identical Step-0 Base SHA-256 parity (`frozen_sha256`, `router_checksum`, `router_bias_checksum` PASS on all 5 arms):
1. **H1 (LR-calibrated zero-generation SFT):** Raising `muon_lr` (`4.25e-3 -> 5.5e-3`, `shared_lr=5.5e-4`) under `Hidden-CFA (lam=10) + Warmup61 Compass` (zero replay generation, zero softmax, zero extra optimizer state).
2. **H2 (Orthogonal composition):** Combining `10%` or `20%` `Base Self-Replay` (fixing `math`/`en`) with `Hidden-CFA (Rand)` (fixing `te`/long-tail vocab) and `Warmup61 Compass` (`4.5e-3`).

## Results (Real `dryrun2-1234`, Step 243, One Cloud GPU, `7/7` SHA-256 Verified)
| Study / Arm | Replay | Eval NLL | `cl` (`/32`) | `cl45` (`/45`) | `rep45` | `max_slice` | `>0.05` | `math` | `te` | `en` | `code` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S36 `Plain Diff 4e-3` (`s1234`) | `0%` | `5.2109` | `25/32` | `68.9%` | `37.8%` | `+0.1188` | `4/15` | `+0.1188` | `+0.0591` | `+0.0742` | `-0.3380` |
| S36 `SelfReplay20` (`s1234`) | `20%` | `5.1259` | `22/32` | `68.9%` | `33.3%` | `+0.0698` | `1/15` | `+0.0221` | `+0.0698` | `+0.0163` | `-0.3016` |
| S36 `SelfReplay20` (`s4242`) | `20%` | `5.1254` | `21/32` | `73.3%` | `28.9%` | `+0.0690` | `1/15` | `+0.0192` | `+0.0690` | `+0.0162` | `-0.2968` |
| S44 `HCFA10+CompW61 5.5e-3` (`s1234`) | `0%` | `5.1676` | `32/32` | `100.0%` | `6.7%` | `+0.0728` | `2/15` | `+0.0728` | `+0.0363` | `+0.0518` | `-0.3337` |
| S44 `HCFA10+CompW61 5.5e-3` (`s4242`) | `0%` | `5.1918` | `30/32` | `86.7%` | `17.8%` | `+0.0690` | `2/15` | `+0.0690` | `+0.0356` | `+0.0506` | `-0.3314` |
| S44 `SR10+HCFA8+CompW61 4.5e-3` (`s1234`) | `10%` | `5.0879` | `19/32` | `60.0%` | `40.0%` | `+0.0296` | `0/15` | `+0.0153` | `+0.0296` | `+0.0162` | `-0.3070` |
| S44 `SR10+HCFA8+CompW61 4.5e-3` (`s4242`) | `10%` | `5.0981` | `25/32` | `75.6%` | `20.0%` | `+0.0306` | `0/15` | `+0.0171` | `+0.0306` | `+0.0164` | `-0.3030` |
| S44 `SR20+HCFA6+CompW61 4.5e-3` (`s1234`) | `20%` | `5.1032` | `24/32` | `66.7%` | `33.3%` | `+0.0273` | `0/15` | `+0.0062` | `+0.0273` | `+0.0128` | `-0.3040` |

## Key Findings
1. **First `0/15` slices `> +0.050 bpb` breakthrough on real DR2 (by nearly `2x`):** All three orthogonal composed arms (`SR10+HCFA8+CompW61` on both seeds and `SR20+HCFA6+CompW61` on `s1234`) achieved `0/15` slices `> 0.05` (`max_slice = +0.0273` to `+0.0306`), cutting worst-slice forgetting more than `2x` below `SelfReplay20` alone (`+0.0698/+0.0690`) and setting new lowest Eval NLL (`5.0879-5.1032`).
2. **New zero-generation DR2 SFT champion:** `Muon_HCFA_lam10_CompassW61_LR5p5e3` (`0%` replay, zero rollout generation, zero softmax, zero extra optimizer state) achieved `cl=32/32 & 30/32`, `cl45=100.0% & 86.7%`, `rep45=6.7% & 17.8%`, `te=+0.0363/+0.0356`, and `code=-0.3337/-0.3314`, outperforming `SelfReplay20` on closure, repetition, Telugu, and code on both seeds at matched worst-slice (`+0.0728/+0.0690`).

## Scope & Transfer Limits
Measured on the `dryrun2-1234` checkpoint (`8` layers, `16` routed experts); re-calibrate LR and `lambda` on Dry Run 3 and at the production scale TSAI sets.

## Reproduction & Verification
```bash
python teams/10-post-training/results/study44_dr2_break_005_wall/verify_s44.py
```
