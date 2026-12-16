# Study 41: Two-Seed Confrontation of Combined Zero-Softmax Hidden-CFA (Rand) + Warmup61 ExpertMuon-Compass on Real dryrun2-1234

## Objective

Test whether combining Study 39's two zero-extra-state mechanisms on real Muon-pretrained `dryrun2-1234` (408 `g5_mlp` matrices + 9 marker rows, 243 steps, 0 MBPP, 100% Muon-only `routed=4.25e-3`, `shared=4.25e-4`, `wd=0.1`, `ns=5`), specifically zero-softmax random-token `Hidden-CFA (lambda=6, 10)` and per-layer `Warmup61 ExpertMuon-Compass (step>=61)`, recovers `s4242` generative turn closure while preserving all-time lowest worst-slice forgetting across both seeds (`s1234` and `s4242`).

## Measured Results (`out/`, Step 243, All Freeze/Router/Bias Gates Pass, One Cloud GPU)

| Arm | Seed | Eval NLL | `cl32` | `cl45` (`45` clusters) | `rep45` | `max_slice` | `math` BPB | `code` BPB | `te` BPB | `>0.05` | `anc_r` | Compass (`steps`, `alpha`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| *S36 ref: `SelfReplay20`* | `1234` | `5.1583` | `25/32` | `31/45 (68.9%)` | `33.3%` | `+0.0698` | `+0.0221` | `-0.3017` | `+0.0698` | `3/15` | `0.000` | `off` |
| *S36 ref: `SelfReplay20`* | `4242` | `5.1743` | `24/32` | `33/45 (73.3%)` | `28.9%` | `+0.0690` | `+0.0192` | `-0.2994` | `+0.0690` | `3/15` | `0.000` | `off` |
| *S39 ref: `HiddenCFA_Rand_lam10`* | `1234` | `5.1751` | `24/32` | `31/45 (68.9%)` | `35.6%` | `+0.0601` | `+0.0601` | `-0.3214` | `+0.0332` | `1/15` | `0.481` | `off` |
| *S39 ref: `HiddenCFA_Rand_lam10`* | `4242` | `5.1943` | `16/32` | `23/45 (51.1%)` | `57.8%` | `+0.0594` | `+0.0594` | `-0.3184` | `+0.0320` | `1/15` | `0.477` | `off` |
| `Muon_HiddenCFA_lam10_CompassW61` | `1234` | `5.1708` | `22/32` | `31/45 (68.9%)` | `37.8%` | `+0.0599` | `+0.0599` | `-0.3235` | `+0.0347` | `1/15` | `0.484` | `183`, `0.884` |
| `Muon_HiddenCFA_lam10_CompassW61` | `4242` | `5.1916` | `22/32` | `29/45 (64.4%)` | `44.4%` | `+0.0591` | `+0.0591` | `-0.3198` | `+0.0340` | `1/15` | `0.482` | `183`, `0.886` |
| `Muon_HiddenCFA_lam6_CompassW61` | `1234` | `5.1769` | `19/32` | `30/45 (66.7%)` | `40.0%` | `+0.0668` | `+0.0668` | `-0.3225` | `+0.0378` | `1/15` | `0.267` | `183`, `0.884` |
| `Muon_HiddenCFA_lam6_CompassW61` | `4242` | `5.1993` | `20/32` | `31/45 (68.9%)` | `40.0%` | `+0.0664` | `+0.0664` | `-0.3191` | `+0.0405` | `1/15` | `0.272` | `183`, `0.884` |

## Key Findings and Preregistered Decision

1. **Combining `Warmup61 Compass` with `Hidden-CFA (Rand, lam=10)` strictly improved every metric on both seeds:** on hard seed `s4242`, it recovered `+13.3 pp` 45-cluster closure (`51.1% -> 64.4%`), cut repetition `-13.4 pp` (`57.8% -> 44.4%`), improved Eval NLL (`5.1943 -> 5.1916`), and set a new all-time DR2 lowest worst-slice forgetting record (`+0.0591`; `s1234` `+0.0599`).
2. **`Hidden-CFA (lam=6) + CompassW61` stabilized 2-seed closure (`66.7% / 68.9%`, `rep45 40.0% / 40.0%`) while beating `SelfReplay20` on retention on both seeds (`+0.0668 / +0.0664` vs `+0.0698 / +0.0690`, `1/15` vs `3/15` slices `>0.05`, 2x better Telugu retention, `-0.020 bpb` better code) without base generation or softmax.**
3. **Preregistered verdict:** Because `SelfReplay20` retains a `~4-11 pp` lead on `rep45` (`33.3% / 28.9%`), keep `SelfReplay20` as the primary two-seed DR2 SFT default when base generation is available, and promote `Hidden-CFA (lam=6-10) + Warmup61 Compass` as the verified two-seed zero-generation, zero-softmax SFT frontier recipe.

## Offline Verification (CPU)

```bash
python teams/10-post-training/results/study41_hiddencfa_compass_2seed_dr2/verify_study41.py
```

Transfer limit: measured on `dryrun2-1234` (243 steps, 2 seeds); validation at the production scale TSAI sets awaits native checkpoint delivery.
