# Study 68: Production-Regime Validation of Attention-Damped Online Load-Scaled Muon Under Weight Decay and Base Self-Replay

## Summary
Study 68 tests Study 67's attention-damped online load-scaled Muon (`P`: attention multiplier `0.69`, online per-expert EMA load-scaling factor `a`) under ERA V5's production SFT controls on native `dryrun2-1234`: decoupled weight decay `wd = 0.1`, Study 48 front-loaded unconditional frozen-base self-replay (`Cool183` schedule: `19.9%` = `8,125/40,784` replay rows over steps `1..97` and `0%` over steps `98..128`, corresponding to `15.7%` of all rows across all `128` steps), and `128` updates across `4` fresh unseen seeds (`6811..6814`) under opt-in zero-master `#2349` `BF16_SR` Muon.

- **Decision:** `promote = False` on the strict pre-registered conjunctive gate (replay worsens SFT loss vs `P0`, `PR - BR` `K` crosses zero on `2/4` seeds, and `CR` trades higher KL for lower loss).
- **Primary findings (`STUDY68_VERIFY_PASS`, `24/24` fits, `25/25` evals, `256` exact `4^4` seed-percentile resamples over `4` seeds, `1.0015x` median fit time; `run_summary.json` logs 31 uncorrected contrasts):**
  1. **`PR` vs `B0` (`P + replay` vs uniform Muon):** Lower SFT loss and lower Indic KL on `4/4` seeds (`dL = -0.08717 [-0.09405, -0.07872]`, `code -0.06913`, `math -0.10522`; `dK = -0.00497 [-0.00820, -0.00174]`, `-2.50%`, paired `t` `p = 0.08`). Note that the SFT loss improvement over `B0` comes from `P` (`P0 - B0 = -0.12316`), not from replay.
  2. **`P0` vs `B0` (`wd = 0.1`, `128` steps, no replay):** `dL = -0.12316 [-0.12861, -0.11591]` (`code -0.10506`, `math -0.14125`, `4/4` seeds) at matched Indic KL (`dK = -0.00002`).
  3. **Cost of replay (`PR` vs `P0` and `BR` vs `B0`):** Adding replay worsens SFT loss on `4/4` seeds both with `P` (`PR - P0 dL = +0.03598 [+0.034, +0.038]`, gate `False`) and without `P` (`BR - B0 dL = +0.03911`), while Indic KL does not shift reliably (`BR - B0 dK = +0.00355 [-0.0038, +0.0109]`; `PR - P0 dK = -0.00495 [-0.0111, +0.0024]`).
  4. **`PR` vs `BR` (`P + replay` vs `Muon + replay`):** `dL = -0.12628 [-0.13318, -0.11848]` (`4/4` seeds), `dK = -0.00142 [-0.00677, +0.00266]` (`2/4` seeds lower; interval crosses zero).
  5. **Interaction `(PR - BR) - (P0 - B0)`:** Small `L` interaction (`dL = -0.00312 [-0.00479, -0.00190]`, ~`2.5%` of the `0.12-0.13` main effects, `4/4` seeds, paired `t` `p = 0.036`); no reliable `K` interaction (`dK = -0.00140`, paired `t` `p = 0.16`; the 4-seed percentile bootstrap interval `[-0.00271, -0.00026]` excludes 0 only because it resamples 4 points).
  6. **Chat-only vs chat+replay EMA counter rule (`PR` vs `PT`):** Excluding replay tokens from online EMA expert load counts (`PR`) lowers SFT loss on `4/4` seeds by `dL = -0.01533 [-0.01724, -0.01342]` (`code -0.01339`, `math -0.01726`) at matched Indic KL (`+0.00003`).
  7. **Step-norm-matched control (`CR`, pooled mean `g = 0.9754` across 4 seeds x 128 steps; per-seed `0.97576, 0.97492, 0.97580, 0.97530`):** Matching total Frobenius step norm raises attention multiplier from `0.69` to `0.9754`, lowering SFT loss (`-0.22245` vs `PR`) while increasing Indic KL by `+0.01964 [+0.01661, +0.02314]` (`+10.1%`, `4/4`) and Indic NLL by `+0.04474`.

## Arm Table (`4` Fresh Seeds `6811..6814`, `128` Steps, `wd = 0.1`, `lr = 0.001`)
`a` denotes the active-set-normalized online per-expert EMA load-scaling factor (`d = 0.90`, `clip(sqrt(p), 0.5, 2.0)`).

| Arm | Replay (`1..97` at `19.9%`; `15.7%` overall) | `(GQA, Routed, EMA)` | Equal-Source `L` | `L_code` | `L_math` | Indic `KL` `K` | Indic `D` |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `Base` | - | Frozen native DR2 | `9.20071` | `8.16660` | `10.23482` | `0.00000` | `12.14185` |
| `BR` | ON | `(1.0, 1.0, none)` | `5.56063` | `5.13540` | `5.98586` | `0.19494` | `12.17662` |
| `B0` | OFF | `(1.0, 1.0, none)` | `5.52152` | `5.09398` | `5.94907` | `0.19849` | `12.12827` |
| `PT` | ON | `(0.69, a, chat+replay)` | `5.44968` | `5.03825` | `5.86111` | `0.19349` | `12.17813` |
| `PR` | ON | `(0.69, a, chat-only)` | `5.43435` | `5.02486` | `5.84384` | `0.19352` | `12.18257` |
| `P0` | OFF | `(0.69, a, chat-only)` | `5.39837` | `4.98892` | `5.80781` | `0.19847` | `12.12939` |
| `CR` | ON | `(g_t, g_t*a, chat)` | `5.21190` | `4.85821` | `5.56559` | `0.21316` | `12.22731` |

## Reproduction & Verification (CPU)
```bash
python verify_s68.py out
pytest -q test_s68.py
```
