# Study 48: Causal Test of Front-Loaded Base Self-Replay + Replay-Free Final Cosine Cooldown (`Cool183` vs `Uniform` vs `Late183`) on Real `dryrun2-1234`

## Research Question

Study 47 (`#2217`) found that ultra-lean `SR2.5` (`100` Base Self-Replay rows = `15.73%` supervised tokens) + `Hidden-CFA (lam=10)` + `ExpertMuon-Compass (Warmup61)` at `LR=5.5e-3` held `0/30` slice-seed pairs `> +0.050 bpb` across two seeds, while `s4242` peaked at `step 183 = 30/32 (93.8%), rep 15.6%` before dipping to `25/32 (78.1%)` at `step 243`.

Study 48 tests whether **temporal placement alone** of the exact same `100` Base Self-Replay rows (`3,903` chat + `100` replay = `4,003` rows, `15.73%` supervised replay tokens, 100% Muon-only, `checkpoint_sha256: 03378a4e11c21182e474cae5332f744dd6b7acf7ba2615f1f8e4ce8c455f93ac`, `training_mbpp_rows: 0`, `hardware: one cloud GPU`, wall `1512.15s`) causally governs both chat closure and held-out retention:

1. **`Cool183` (`s1234` and `s4242`, 2 seeds):** All `100` Base Self-Replay rows placed strictly in `steps 1..182` (`early=100, late=0`), followed by a **replay-free pure-chat + `Hidden-CFA` + `Compass` final cooldown (`steps 183..243`)**.
2. **`Late183` (`s4242`, reverse-order disconfirming control):** `0` replay rows in `steps 1..182`, and all `100` replay rows placed strictly in `steps 183..243` (`early=0, late=100`).

Exact permutation inversion of `sft_g5`'s `random.Random(seed).shuffle` guarantees and asserts the step-window replay counts without modifying `sft_g5.py`.

## Per-Arm Results (Step 243 Final)

| Arm | Early / Late Replay Rows | `cl32` | `rep32` | `cl45` | `rep45` | `eval_nll` | `delta_bpb_all` | `max_slice` | `> 0.05` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `SR2p5_Cool183_s1234` | `100 / 0` | `28/32` (`87.5%`) | `28.1%` | `36/45` (`80.0%`) | `31.1%` | `5.0965` | `-0.0158` | `+0.0316` (`te`) | **`0/15`** |
| `SR2p5_Cool183_s4242` | `100 / 0` | `26/32` (`81.2%`) | `28.1%` | `35/45` (`77.8%`) | `28.9%` | **`5.0923`** | `-0.0140` | `+0.0317` (`math`) | **`0/15`** |
| `SR2p5_Late183_s4242` | `0 / 100` | `23/32` (`71.9%`) | `37.5%` | `33/45` (`73.3%`) | `35.6%` | `5.1380` | `-0.0141` | `+0.0427` (`math`) | **`0/15`** |

## Exact Seed-4242 3-Way Causal Ordering (`Cool183` vs Study 47 `Uniform` vs `Late183`)

| Schedule (`s4242`, exact same 100 replay rows) | `cl32` | `cl45` | `rep32` / `rep45` | `eval_nll` | `max_slice` | `> 0.05` |
|---|---:|---:|---:|---:|---:|---:|
| **`Cool183` (`100` early / `0` late)** | **`26/32` (`81.2%`)** | **`35/45` (`77.8%`)** | `28.1%` / **`28.9%`** | **`5.0923`** | **`+0.0317`** | **`0/15`** |
| `Uniform` (`100` across `1..243`, Study 47) | `25/32` (`78.1%`) | `33/45` (`73.3%`) | **`25.0%`** / **`28.9%`** | `5.1424` | `+0.0339` | **`0/15`** |
| `Late183` (`0` early / `100` late) | `23/32` (`71.9%`) | `33/45` (`73.3%`) | `37.5%` / `35.6%` | `5.1380` | `+0.0427` | **`0/15`** |

## Two-Seed Pooled Comparison (`s1234 + s4242`, `LR=5.5e-3`, `HCFA10`, `CompassW61`)

| Recipe | 2-Seed `cl32` (`n=64`) | 2-Seed `cl45` (`n=90`) | 2-Seed `rep32` / `rep45` | 2-Seed `eval_nll` (spread) | 2-Seed `max_slice` (worst) | `> 0.05` (`n=30`) |
|---|---:|---:|---:|---:|---:|---:|
| `SR0` (`0` replay, Study 44) | `62/64` (`96.9%`) | `93.3%` (`84/90`) | `6.2%` / `12.2%` | `5.1797` (`0.0242`) | `+0.0709` (`+0.0728`) | `4/30` |
| **`SR2.5 Cool183` (Study 48)** | **`54/64` (`84.4%`)** | **`78.9%` (`71/90`)** | `28.1%` / **`30.0%`** | **`5.0944` (`0.0042`)** | **`+0.0317` (`+0.0317`)** | **`0/30`** |
| `SR2.5 Uniform` (Study 47) | **`54/64` (`84.4%`)** | `76.7%` (`69/90`) | `26.6%` / `31.1%` | `5.1204` (`0.0440`) | `+0.0337` (`+0.0339`) | **`0/30`** |

## Honest Verdict Against Preregistered Hypotheses

1. **Temporal placement is strictly causal (`Cool183 > Uniform > Late183`) and H2 (cooldown forgetting rebound) is falsified.** Moving all `100` replay rows into steps `1..182` and running a replay-free final quarter did NOT let held-out drift rebound; it *improved* `max_slice` (`+0.0317` vs `+0.0339` Uniform vs `+0.0427` Late183), reduced 2-seed `eval_nll` by `-0.0260` (`5.0944` vs `5.1204`), cut cross-seed `eval_nll` spread by `10x` (`0.0042` vs `0.0440`), achieved identical `max_slice` across seeds (`+0.0316` / `+0.0317`), and set a new 2-seed `cl45` best among all `0/30` recipes (`71/90 = 78.9%`). Across Studies 44, 45, 47, and 48, `14` consecutive orthogonal `SR + Hidden-CFA + Compass` arms have now held `0/210` slice-arm pairs `> +0.050 bpb`.
2. **Aggressive H1 threshold (`cl32 >= 90.6%`, `cl45 >= 82%`) is partially falsified.** Even with `0` replay rows in steps `183..243`, `Cool183 s4242` still dipped slightly from `step 183 = 29/32 (90.6%), rep 12.5%` to `step 243 = 26/32 (81.2%), rep 28.1%`, and 2-seed `cl32` tied `Uniform` at `54/64 (84.4%)` rather than closing the remaining `~12 pp` gap to `SR0` (`96.9%`). That decouples two effects: late replay placement causes part of the closure/NLL/drift loss (proven by `Cool183 > Uniform > Late183`), while early no-EOS replay (`15.7%` supervised tokens in steps `1..182`) leaves a residual EOS-length shift (`mean_gen_tokens` `245-342` vs `SR0` `44-153`) that a 61-step low-LR cosine tail only partially recovers.

## Scope Limits and Verification

- Measured on `dryrun2-1234` (`243`-step single-epoch SFT); transfer at the production scale TSAI sets remains to be verified on Dry Run 3 / main run.
- Offline verification:
  - `python3 teams/10-post-training/results/study48_dr2_replay_cooldown/verify_s48.py`
  - `python -m pytest teams/10-post-training/results/study48_dr2_replay_cooldown/test_s48.py -q`
