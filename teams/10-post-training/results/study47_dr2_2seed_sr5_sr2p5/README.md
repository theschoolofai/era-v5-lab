# Study 47: Two-Seed Check of SR5 + HCFA10 + CompassW61 (Replicates 0/15 Gate; Closure Does Not Replicate) and Ultra-Lean 2.5% Base Self-Replay (SR2.5, 2 Seeds) on Real `dryrun2-1234`

## Research Question

Study 45 (`#2203`) found that halving Base Self-Replay from `10%` rows (`44.8%` supervised tokens) to `5%` rows (`27.7%` supervised tokens) under `Hidden-CFA (lam=10)` + `ExpertMuon-Compass (Warmup61)` at `LR=5.5e-3` achieved `cl45=38/45 (84.4%)` and `max_slice=+0.0285` (`0/15 > 0.05`) on seed `1234`, but had not yet tested fresh seed `4242` or pushed supervised-token dilution further down to `2.5%` rows (`100` replay rows = `15.7%` supervised tokens).

Study 47 tests three matched 100% Muon-only arms on real `dryrun2-1234` (`checkpoint_sha256: 03378a4e11c21182e474cae5332f744dd6b7acf7ba2615f1f8e4ce8c455f93ac`, `training_mbpp_rows: 0`, `hardware: one cloud GPU`, wall `1554.15s`):

1. `Muon_SR5_HCFA10_CompassW61_LR5p5e3_s4242` (exact fresh-seed completion of Study 45's `SR5 s1234`)
2. `Muon_SR2p5_HCFA10_CompassW61_LR5p5e3_s1234` (`2.5%` rows = `100` replay rows = `15.73%` supervised tokens)
3. `Muon_SR2p5_HCFA10_CompassW61_LR5p5e3_s4242` (immediate 2-seed confirmation of `SR2.5`)

## Per-Arm Results (Step 243 Final)

| Arm | Replay Rows / Sup Tok | `cl32` | `rep32` | `cl45` | `rep45` | `eval_nll` | `delta_bpb_all` | `max_slice` | `> 0.05` | Slices Improved |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `SR5_HCFA10_CompW61_5.5e-3_s4242` | `5.0%` / `27.7%` | `21/32` (`65.6%`) | `46.9%` | `31/45` (`68.9%`) | `46.7%` | `5.1236` | `-0.0205` | `+0.0296` (`te`) | **`0/15`** | `8/15` |
| `SR2p5_HCFA10_CompW61_5.5e-3_s1234` | `2.5%` / `15.7%` | **`29/32` (`90.6%`)** | `28.1%` | `36/45` (`80.0%`) | `33.3%` | `5.0984` | `-0.0148` | `+0.0335` (`te`) | **`0/15`** | `6/15` |
| `SR2p5_HCFA10_CompW61_5.5e-3_s4242` | `2.5%` / `15.7%` | `25/32` (`78.1%`) | `25.0%` | `33/45` (`73.3%`) | `28.9%` | `5.1424` | **`-0.0211`** | `+0.0339` (`math`) | **`0/15`** | **`9/15`** |

## Two-Seed Four-Point Comparison (`s1234 + s4242`, `LR=5.5e-3`, `CompassW61`)

Combining Study 44 (`#2185`, `SR0`), Study 45 (`#2203`, `SR10` + `SR5 s1234`), and Study 47 (`SR5 s4242` + `SR2.5` 2 seeds; `#2217` can merge after `#2185` and `#2203` so every external reference row is verifiable on `main`). Note that neither `cl32` (`96.9%, 84.4%, 75.0%, 78.1%`) nor `max_slice` (`+0.0709, +0.0337, +0.0291, +0.0321`) is strictly monotone across the four points:

| Replay Dose | Replay Rows / Sup Tok | 2-Seed `cl32` (`n=64`) | 2-Seed `cl45` (`n=90`) | 2-Seed `rep32` / `rep45` | 2-Seed `eval_nll` | 2-Seed `dBPB_all` | 2-Seed `max_slice` (worst) | `> 0.05` (`n=30`) | Avg Slices Improved |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `SR0` + `HCFA10` (Study 44, `#2185`) | `0.0%` / `0.0%` | `62/64` (`96.9%`) | `93.3%` | `6.2%` / `12.2%` | `5.1797` | `-0.0071` | `+0.0709` (`+0.0728`) | `4/30` | `5.5/15` |
| **`SR2.5` + `HCFA10` (Study 47, `out/summary.json`)** | **`2.5%` / `15.7%`** | **`54/64` (`84.4%`)** | **`76.7%`** | `26.6%` / `31.1%` | `5.1204` | `-0.0179` | `+0.0337` (`+0.0339`) | **`0/30`** | **`7.5/15`** |
| `SR5` + `HCFA10` (Studies 45 `#2203` + 47) | `5.0%` / `27.7%` | `48/64` (`75.0%`) | `76.7%` | `34.4%` / `34.4%` | `5.1051` | **`-0.0189`** | **`+0.0291` (`+0.0296`)** | **`0/30`** | **`7.5/15`** |
| `SR10` + `HCFA8` (Study 45, `#2203`) | `10.0%` / `44.8%` | `50/64` (`78.1%`) | `74.4%` | `23.4%` / `26.7%` | **`5.0734`** | `-0.0137` | `+0.0321` (`+0.0331`) | **`0/30`** | `4.5/15` |

*Confound note:* The `SR10` row from Study 45 uses `HCFA8` (`anchor_lambda=8.0`), whereas the `SR0`, `SR2.5`, and `SR5` rows all use `HCFA10` (`anchor_lambda=10.0`), so two settings move between `SR5` and `SR10`.

## Key Findings and Trajectory Diagnosis

1. **Two-seed check replicates the `0/15` gate on `SR5`, while closure does not replicate.** While `SR5 s4242` (`out/Muon_SR5_HCFA10_CompassW61_LR5p5e3_s4242.json`) preserved `0/15` slices `> +0.050 bpb` (`max_slice=+0.0296`, `8/15` slices improved, `dBPB_all=-0.0205`), its final-step closure dropped to `21/32 (65.6%)` / `31/45 (68.9%)` (`rep45=46.7%`) compared to Study 45's `SR5 s1234` (`38/45 = 84.4%`, a 7-cluster gap).
2. **Ultra-lean `SR2.5` (`100` replay rows = `15.73%` supervised tokens, `out/summary.json` `mix_metadata["0.025"]`) delivers `89.0%` of the `SR0 -> SR5` `max_slice` reduction (`(+0.0709 - +0.0337) / (+0.0709 - +0.0291)`) and `95.9%` of the `SR0 -> SR10` `max_slice` reduction (`(+0.0709 - +0.0337) / (+0.0709 - +0.0321)`) at `4x` fewer replay rows (`2.5%` vs `10.0%`) and `2.85x` fewer replay supervised tokens (`15.73%` vs `44.76%`) than `SR10`.** Both seeds hold `0/15` slices `> +0.050 bpb` (`+0.0335` and `+0.0339`; Welch `max_slice` test `SR2.5` vs `SR5` across 2 seeds each gives `p = 0.05`, `df = 1.3`). Pooled `cl45` is identical for `SR2.5` and `SR5` (`69/90 = 76.7%`), while `SR2.5` had lower `rep45` (`31.1%` vs `34.4%`) and higher `cl32` (`54/64 = 84.4%` vs `48/64 = 75.0%`, Fisher `p = 0.27`; `SR0` `62/64` vs `SR2.5` `54/64` gives uncorrected Fisher `p = 0.03`).
3. **Trajectory hypothesis (tested causally in Study 48, `#2220`).** On `s4242`, both `SR5` and `SR2.5` peaked at `29-30/32` (`>=90.6%` `cl32`, `0/15 > 0.05`) mid-run before regressing by step 243, whereas `SR2.5 s1234` climbed steadily to its peak at step 243 without regressing:
   - `SR2.5 s1234`: `step 61 = 0/32`, `step 122 = 20/32`, `step 183 = 22/32`, `step 243 = 29/32 (90.6%), max +0.0335` (peaks at the end; no mid-run regression).
   - `SR5 s4242`: `step 122 = 29/32 (90.6%), rep 12.5%, max +0.0354` -> `step 243 = 21/32 (65.6%), rep 46.9%, max +0.0296`.
   - `SR2.5 s4242`: `step 183 = 30/32 (93.8%), rep 15.6%, max +0.0371` -> `step 243 = 25/32 (78.1%), rep 25.0%, max +0.0339`.
   - By contrast, `SR0` (Study 44) surged `+15.6` to `+18.8 pp` from `step 183 -> 243` on both seeds (`96.9%` pooled closure). Study 47 alone does not causally test replay timing; it motivates the follow-up **replay-free final cooldown** test in Study 48 (`#2220`, front-loaded `SR2.5` steps `1..182`, pure chat + `Hidden-CFA` + `Compass` steps `183..243`, vs reverse-order `Late183`).

## Scope Limits and Verification

- Results are measured on `dryrun2-1234` (single-epoch `243`-step SFT) and do not establish full production-scale transfer without Dry Run 3 / main-run confirmation at the production scale TSAI sets.
- Study 47's arm JSON files record `schedule: None` (the uniform unscheduled mix cited by `#2220` is implicit in the unscheduled data mix, not stored as a `"Uniform"` schedule label here).
- All integrity gates passed: `frozen_sha256`, `router_checksum`, `router_bias_checksum`, `training_mbpp_rows == 0`, `hardware == "one cloud GPU"`, and `5/5` SHA-256 manifest verification.
- Exact offline verification:
  - `python3 teams/10-post-training/results/study47_dr2_2seed_sr5_sr2p5/verify_s47.py`
  - `python -m pytest teams/10-post-training/results/study47_dr2_2seed_sr5_sr2p5/test_s47.py -q`
