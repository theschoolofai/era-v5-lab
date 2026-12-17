# Study 45: Simultaneous Turn-Closure and 0/15 Slice-Retention Pareto Frontier on Real `dryrun2-1234`

**Hardware:** one cloud GPU (1,986.87 s total wall across 5 trained arms + Base).
**Checkpoint:** real `dryrun2-1234` model-only Muon checkpoint (`SHA-256: 010db1b2640783941b05033d5e4b599c14ce4ddaefc2299c821f1d0f58b226d1`).
**Optimizer & Data Constraints:** 100% Muon-only (`408` `g5_mlp` matrices + `9` marker rows, `243` steps, `wd=0.1`, `CompassW61`, zero extra optimizer state, zero AdamW); zero MBPP rows; zero closed-model data.

## Question

Study 44 broke the `+0.050 bpb` worst-slice wall (`0/15` slices `> +0.050 bpb`, `max +0.0296/+0.0306`, `NLL 5.0879/5.0981`) using `SR10 + Hidden-CFA (lam=8) + CompassW61` at `routed_lr = 4.5e-3`, while cluster turn closure was `27/45` (`60.0%`) and `34/45` (`75.6%`). Study 45 tests:

1. Whether raising `SR10 + HCFA8 + CompassW61` routed LR to `5.5e-3` and `6.0e-3` across two seeds (`1234`, `4242`) raises turn closure to `>= 38/45` (`>= 84.4%`) while preserving `0/15` slices `> +0.050 bpb`.
2. Whether halving Base Self-Replay to `5%` rows (`SR5`, half the replay generation compute) while shifting retention load onto zero-generation `Hidden-CFA (lam=10)` (`SR5 + HCFA10 + CompassW61 @ 5.5e-3`) beats `SR10 + HCFA8` on both closure and retention simultaneously.

## Results (Step 243, All 5 Arms `COMPLETE`, Freeze & Router Gates PASS)

| Arm | Seed | Replay rows / sup-tok % | `HCFA lam` | Routed LR | Eval NLL | `cl32` | `cl45` (mean %) | `rep45` | `max_slice` | `math` | `code` | `te` | Slices `> 0.05` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Muon_SR10_HCFA8_CompassW61_LR5p5e3_s1234` | `1234` | `10%` / `44.8%` | `8.0` | `5.5e-3` | `5.0693` | `28/32` | `34/45` (`75.6%`) | `26.7%` | `+0.0311` | `+0.0167` | `-0.3137` | `+0.0311` | `0/15` |
| `Muon_SR10_HCFA8_CompassW61_LR5p5e3_s4242` | `4242` | `10%` / `44.8%` | `8.0` | `5.5e-3` | `5.0775` | `22/32` | `33/45` (`73.3%`) | `26.7%` | `+0.0331` | `+0.0196` | `-0.3101` | `+0.0331` | `0/15` |
| `Muon_SR10_HCFA8_CompassW61_LR6p0e3_s1234` | `1234` | `10%` / `44.8%` | `8.0` | `6.0e-3` | `5.0623` | `22/32` | `32/45` (`71.1%`) | `31.1%` | `+0.0334` | `+0.0179` | `-0.3144` | `+0.0334` | `0/15` |
| `Muon_SR10_HCFA8_CompassW61_LR6p0e3_s4242` | `4242` | `10%` / `44.8%` | `8.0` | `6.0e-3` | `5.0712` | `23/32` | `34/45` (`75.6%`) | `28.9%` | `+0.0351` | `+0.0206` | `-0.3143` | `+0.0351` | `0/15` |
| `Muon_SR5_HCFA10_CompassW61_LR5p5e3_s1234` | `1234` | `5%` / `27.7%` | `10.0` | `5.5e-3` | `5.0866` | `27/32` | `38/45` (`84.4%`) | `22.2%` | `+0.0285` | `+0.0249` | `-0.3205` | `+0.0285` | `0/15` |

## Key Findings

1. **All 5/5 arms hold `0/15` slices `> +0.050 bpb`**, pushing Eval NLL as low as `5.0623` (`SR10_HCFA8 @ 6.0e-3`).
2. **Supervised-token dilution explains the `SR10` closure ceiling:** `10%` Base Self-Replay rows (`434` full-sequence continuations vs `3,903` assistant-masked chat rows) account for **`44.76%` of all supervised tokens** (`221,774 / 495,436`), diluting EOS turn-closure gradients so raising LR from `4.5e-3` to `6.0e-3` leaves `cl45` at `71.1%-75.6%`.
3. **Minimal `5%` Self-Replay (`27.68%` supervised tokens) + `Hidden-CFA (lam=10)` + `Warmup61 Compass` wins on both axes simultaneously:** `Muon_SR5_HCFA10_CompassW61_LR5p5e3_s1234` cuts replay generation in half (`205` rows), lifts `cl45` to **`38/45` (`84.4%`)** (`rep45 = 22.2%`), achieves the lowest worst-slice drift of all 5 arms (**`+0.0285 bpb`**, `0/15 > +0.050`), and improves `7/15` held-out slices over Base (`code -0.3205`, `hi -0.0244`, `gu -0.0166`, `bn -0.0135`, `mr -0.0086`, `as -0.0073`, `pa -0.0029`).

## Scope and Limits

- Single-seed (`s1234`) measurement for `SR5 + HCFA10 + CompassW61`; confirm on a second seed and at the production scale TSAI sets once Dry Run 3 / production data is GO.
- Feeds opt-in `ExpertMuon-Compass` (`#2179`), `base_self_replay.py` (`#1770`), and zero-softmax `Hidden-CFA` (`#2166`, `#2194`).

## Offline Verification

```bash
python teams/10-post-training/results/study45_dr2_holy_grail_pareto/verify_s45.py
python -m pytest teams/10-post-training/results/study45_dr2_holy_grail_pareto/test_s45.py -q
```
