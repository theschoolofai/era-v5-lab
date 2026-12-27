# Study 41: Two-Seed Confrontation of Combined Zero-Softmax Hidden-CFA (Rand) + Warmup61 ExpertMuon-Compass on Real dryrun2-1234

## Objective

Test whether combining Study 39's two zero-extra-state mechanisms on real Muon-pretrained `dryrun2-1234` (408 `g5_mlp` matrices + 9 marker rows, 243 steps, 0 MBPP, 100% Muon-only `routed=4.25e-3`, `shared=4.25e-4`, `wd=0.1`, `ns=5`), specifically zero-softmax random-token `Hidden-CFA (lambda=6, 10)` and per-layer `Warmup61 ExpertMuon-Compass (step>=61)`, improves `s4242` generative turn closure while preserving low worst-slice forgetting across both seeds (`s1234` and `s4242`).

## Measured Results (`out/`, Step 243, All Freeze/Router/Bias Gates Pass, One Cloud GPU)

*Reference rows come from open PRs `#2167` (Study 36) and `#2172` (Study 39); this PR does not re-run those comparators or include a same-run `lam=10` arm without Compass.*

| Arm | Seed | Eval NLL | `cl32` | `cl45` (`45` clusters) | `rep45` | `max_slice` | `math` BPB | `code` BPB | `te` BPB | `>0.05` | `anc_r` | Compass (`steps`, `alpha`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| *S36 (`#2167`) ref: `SelfReplay20`* | `1234` | `5.1259` | `22/32` | `31/45 (68.9%)` | `33.3%` | `+0.0698` | `+0.0221` | `-0.3016` | `+0.0698` | `1/15` | `0.000` | `off` |
| *S36 (`#2167`) ref: `SelfReplay20`* | `4242` | `5.1254` | `21/32` | `33/45 (73.3%)` | `28.9%` | `+0.0690` | `+0.0192` | `-0.2968` | `+0.0690` | `1/15` | `0.000` | `off` |
| *S39 (`#2172`) ref: `HiddenCFA_Rand_lam10`* | `1234` | `5.1751` | `24/32` | `31/45 (68.9%)` | `35.6%` | `+0.0601` | `+0.0601` | `-0.3214` | `+0.0332` | `1/15` | `0.481` | `off` |
| *S39 (`#2172`) ref: `HiddenCFA_Rand_lam10`* | `4242` | `5.1943` | `16/32` | `23/45 (51.1%)` | `57.8%` | `+0.0594` | `+0.0594` | `-0.3184` | `+0.0320` | `1/15` | `0.477` | `off` |
| `Muon_HiddenCFA_lam10_CompassW61` | `1234` | `5.1708` | `22/32` | `31/45 (68.9%)` | `37.8%` | `+0.0599` | `+0.0599` | `-0.3235` | `+0.0347` | `1/15` | `0.484` | `183`, `0.884` |
| `Muon_HiddenCFA_lam10_CompassW61` | `4242` | `5.1916` | `22/32` | `29/45 (64.4%)` | `44.4%` | `+0.0591` | `+0.0591` | `-0.3198` | `+0.0340` | `1/15` | `0.482` | `183`, `0.886` |
| `Muon_HiddenCFA_lam6_CompassW61` | `1234` | `5.1769` | `19/32` | `30/45 (66.7%)` | `40.0%` | `+0.0668` | `+0.0668` | `-0.3225` | `+0.0378` | `1/15` | `0.267` | `183`, `0.884` |
| `Muon_HiddenCFA_lam6_CompassW61` | `4242` | `5.1993` | `20/32` | `31/45 (68.9%)` | `40.0%` | `+0.0664` | `+0.0664` | `-0.3191` | `+0.0405` | `1/15` | `0.272` | `183`, `0.884` |

## Key Findings and Decision

1. **Against the `#2172` `Hidden-CFA (Rand, lam=10)` reference rows, `Hidden-CFA (lam=10) + Warmup61 Compass` improved closure and repetition on seed `4242` and was mixed on seed `1234` (Compass is not isolated in this PR).** On `s4242`, `cl45` rose from `23/45 (51.1%)` (Wilson 95% `[37.0, 65.0]`) to `29/45 (64.4%)` (Wilson 95% `[49.8, 76.8]`; Fisher `p = 0.29`, not significant), `rep45` fell `57.8% -> 44.4%`, `eval_nll` moved `5.1943 -> 5.1916`, and `max_slice` was `+0.0591` (vs `+0.0594`), while `te` was slightly worse (`+0.0340` vs `+0.0320`). On `s1234`, `cl45` tied (`31/45`, Wilson 95% `[54.3, 80.5]`), `eval_nll` (`5.1708` vs `5.1751`), `code` (`-0.3235` vs `-0.3214`), and `max_slice` (`+0.0599` vs `+0.0601`) improved slightly, while `cl32` (`22/32` vs `24/32`), `rep45` (`37.8%` vs `35.6%`), and `te` (`+0.0347` vs `+0.0332`) were worse. Because no same-run `lam=10` arm without Compass is included here, these cross-PR differences cannot isolate Compass causally.
2. **`Hidden-CFA (lam=6) + CompassW61` gave `66.7% / 68.9%` `cl45` (`rep45 40.0% / 40.0%`) and moved in the lower-`max_slice` direction relative to `#2167` `SelfReplay20` on both seeds (`n = 2`):** `max_slice` was `+0.0668 / +0.0664` vs `+0.0698 / +0.0690` (gaps `0.0030` and `0.0026` vs within-arm seed spreads `0.0004` and `0.0008`; same direction on 2 seeds, `n = 2`, no CI), with `1/15` vs `1/15` slices `>0.05`, `1.7x-1.9x` lower Telugu regression (`+0.0378 / +0.0405` vs `+0.0698 / +0.0690`, ratios `1.85x` and `1.70x`), and lower code BPB (`-0.3225 / -0.3191` vs `-0.3016 / -0.2968`) without base generation or softmax.
3. **Decision and merge order:** Because `#2167` `SelfReplay20` keeps a `4.5 to 15.5 pp` lower `rep45` (`33.3% / 28.9%`; leads of `6.7` and `11.1 pp` vs `lam=6`, `4.5` and `15.5 pp` vs `lam=10`), keep `SelfReplay20` as the primary two-seed DR2 SFT default when base generation is available, and keep `Hidden-CFA (lam=6-10) + Warmup61 Compass` as the zero-generation, zero-softmax option. This PR cites `#2167` and `#2172` as external references and can merge after them.

## Offline Verification (CPU)

```bash
python teams/10-post-training/results/study41_hiddencfa_compass_2seed_dr2/verify_study41.py
```

Transfer limit: measured on `dryrun2-1234` (243 steps, 2 seeds); validation at the production scale TSAI sets awaits native checkpoint delivery.
