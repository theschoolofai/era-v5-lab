# Study 48: Front-Loaded Base Self-Replay + Replay-Free Final Cosine Cooldown (`Cool183`) vs Reverse-Order Control (`Late183`) on Real `dryrun2-1234`

## Research Question

Study 47 (`#2217`) found that ultra-lean `SR2.5` (`100` Base Self-Replay rows = `15.73%` supervised tokens) + `Hidden-CFA (lam=10)` + `ExpertMuon-Compass (Warmup61)` at `LR=5.5e-3` held `0/30` slice-seed pairs `> +0.050 bpb` across two seeds, while `s4242` peaked at `step 183 = 30/32 (93.8%), rep 15.6%` before dipping to `25/32 (78.1%)` at `step 243`.

Study 48 tests whether changing only the temporal placement of the exact same `100` Base Self-Replay rows (`3,903` chat + `100` replay = `4,003` rows, `15.73%` supervised replay tokens, 100% Muon-only, `checkpoint_sha256: 03378a4e11c21182e474cae5332f744dd6b7acf7ba2615f1f8e4ce8c455f93ac`, `training_mbpp_rows: 0`, `hardware: one cloud GPU`, wall `1512.15s`) changes final-step closure and held-out retention:

1. **`Cool183` (`s1234` and `s4242`, 2 seeds):** All `100` Base Self-Replay rows placed strictly in `steps 1..182` (`early=100, late=0`), followed by a replay-free pure-chat + `Hidden-CFA` + `Compass` final cooldown (`steps 183..243`).
2. **`Late183` (`s4242` only, 1-seed reverse-order control):** `0` replay rows in `steps 1..182`, and all `100` replay rows placed strictly in `steps 183..243` (`early=0, late=100`).

Exact permutation inversion of `sft_g5`'s `random.Random(seed).shuffle` guarantees and asserts the step-window replay counts (`schedule_metadata` in `out/summary.json`) without modifying `sft_g5.py`.

## Per-Arm Results (Step 243 Final, `out/summary.json`)

| Arm | Early / Late Replay Rows | `cl32` | `rep32` | `cl45` | `rep45` | `eval_nll` | `delta_bpb_all` | `max_slice` | `> 0.05` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `SR2p5_Cool183_s1234` | `100 / 0` | `28/32` (`87.5%`) | `28.1%` | `36/45` (`80.0%`) | `31.1%` | `5.0965` | `-0.0158` | `+0.0316` (`te`) | **`0/15`** |
| `SR2p5_Cool183_s4242` | `100 / 0` | `26/32` (`81.2%`) | `28.1%` | `35/45` (`77.8%`) | `28.9%` | **`5.0923`** | `-0.0140` | `+0.0317` (`math`) | **`0/15`** |
| `SR2p5_Late183_s4242` | `0 / 100` | `23/32` (`71.9%`) | `37.5%` | `33/45` (`73.3%`) | `35.6%` | `5.1380` | `-0.0141` | `+0.0427` (`math`) | **`0/15`** |

## Seed-4242 3-Way Placement Comparison (`Cool183` vs Study 47 `#2217` `Uniform` vs `Late183`, 1 Seed)

| Schedule (`s4242`, identical 100 replay rows) | `cl32` | `cl45` | `rep32` / `rep45` | `eval_nll` | `max_slice` | `> 0.05` |
|---|---:|---:|---:|---:|---:|---:|
| `Cool183` (`100` early / `0` late, `out/summary.json`) | `26/32` (`81.2%`) | `35/45` (`77.8%`) | `28.1%` / `28.9%` | `5.0923` | `+0.0317` | `0/15` |
| `Uniform` (`100` across `1..243`, Study 47 `#2217`) | `25/32` (`78.1%`) | `33/45` (`73.3%`) | `25.0%` / `28.9%` | `5.1424` | `+0.0339` | `0/15` |
| `Late183` (`0` early / `100` late, `out/summary.json`) | `23/32` (`71.9%`) | `33/45` (`73.3%`) | `37.5%` / `35.6%` | `5.1380` | `+0.0427` | `0/15` |

## Two-Seed Pooled Comparison (`s1234 + s4242`, `LR=5.5e-3`, `HCFA10`, `CompassW61`)

External comparison rows come from Study 44 (`#2185`, `SR0`) and Study 47 (`#2217`, `SR2.5 Uniform`); `#2220` can merge after `#2185` and `#2217` so every cross-study row is verifiable on `main`.

| Recipe | 2-Seed `cl32` (`n=64`) | 2-Seed `cl45` (`n=90`) | 2-Seed `rep32` / `rep45` | 2-Seed `eval_nll` (spread) | 2-Seed `max_slice` (worst) | `> 0.05` (`n=30`) |
|---|---:|---:|---:|---:|---:|---:|
| `SR0` (`0` replay, Study 44 `#2185`) | `62/64` (`96.9%`) | `93.3%` (`84/90`) | `6.2%` / `12.2%` | `5.1797` (`0.0242`) | `+0.0709` (`+0.0728`) | `4/30` |
| `SR2.5 Cool183` (Study 48, `out/summary.json`) | `54/64` (`84.4%`) | `78.9%` (`71/90`) | `28.1%` / `30.0%` | `5.0944` (`0.0042`) | `+0.0317` (`+0.0317`) | `0/30` |
| `SR2.5 Uniform` (Study 47 `#2217`) | `54/64` (`84.4%`) | `76.7%` (`69/90`) | `26.6%` / `31.1%` | `5.1204` (`0.0440`) | `+0.0337` (`+0.0339`) | `0/30` |

## Findings and Limits

1. **No cooldown forgetting rebound on either `Cool183` seed.** Removing replay in `steps 183..243` did not let held-out drift rebound above `+0.050 bpb`: both seeds stayed at `0/15` slices `> +0.050 bpb` with tightly matched `max_slice` (`+0.0316` on `s1234`, `+0.0317` on `s4242`), 2-seed `eval_nll = 5.0944` (`0.0042` spread vs `0.0440` for Study 47 `Uniform`), and 2-seed `cl45 = 71/90 (78.9%)` vs `69/90 (76.7%)` for Study 47 `Uniform`.
2. **Placement ordering (`Cool183 > Uniform > Late183`) is observed on one seed (`s4242`) only.** On `s4242`, `Cool183` scored higher than `Uniform` and `Late183` on `cl32` (`26 > 25 > 23`), `cl45` (`35 > 33 = 33`), `eval_nll` (`5.0923 < 5.1424 / 5.1380`), and `max_slice` (`+0.0317 < +0.0339 < +0.0427`). Because the `cl32` gaps on `s4242` (`1` and `3` of `32`) are smaller than the `4`-of-`32` cross-seed spread Study 47 (`#2217`) measured on `Uniform` (`29` vs `25`), this one-seed comparison does not prove causality; a `Late183 s1234` arm would be required for a two-seed placement test before encoding replay placement into the production plan.
3. **Replay-free cooldown does not eliminate late-step closure dip or close the gap to `SR0`.** Two-seed `Cool183` `cl32` tied Study 47 `Uniform` at `54/64 (84.4%)` (still below Study 44 `#2185` `SR0` `62/64 = 96.9%`, target `>=90.6%` not reached). Moreover, inside `Cool183 s4242`'s replay-free window (`step 183 -> 243` in `out/Muon_SR2p5_Cool183_HCFA10_CompassW61_LR5p5e3_s4242.json`), closure still moved from `29/32` to `26/32` and `mean_gen_tokens` rose from `178` to `342` with zero replay rows present, showing that late-step closure variance in this regime occurs even without late replay.

## Scope Limits and Verification

- Measured on `dryrun2-1234` (`243`-step single-epoch SFT); transfer at the production scale TSAI sets remains to be verified on Dry Run 3 / main run.
- Offline verification:
  - `python3 teams/10-post-training/results/study48_dr2_replay_cooldown/verify_s48.py`
  - `python -m pytest teams/10-post-training/results/study48_dr2_replay_cooldown/test_s48.py -q`
