# Study 68: Production-Regime Validation of Attention-Damped Online Load-Scaled Muon Under Weight Decay and Base Self-Replay

## Summary
Study 68 tests whether Study 67's attention-damped online load-scaled Muon (`P`: attention multiplier `0.69`, online EMA per-expert load scaling) survives and compounds with ERA V5's production SFT controls on native `dryrun2-1234`: decoupled weight decay `wd = 0.1`, `Cool183`-matched unconditional frozen-base self-replay (`rho = 15.7%` over steps `1..97`, zero on `98..128`), and `128` updates across `4` fresh unseen seeds (`6811..6814`) under 100% Muon-only zero-master `BF16_SR`.

- **Decision:** `promote = False` on the strict conjunctive gate; **`synergy = True`** (confirmed super-additive interaction between `P` and base self-replay).
- **Primary findings (`STUDY68_VERIFY_PASS`, `24/24` fits, `25/25` evals, `256` paired seed resamples, `1.0015x` median fit time):**
  1. **`PR` vs `B0` (production `P + replay` vs standard Muon):** Strict Pareto dominance on `4/4` fresh seeds: `dL = -0.08717 [-0.09405, -0.07872]` (`code -0.06913`, `math -0.10522`), `dK = -0.00497 [-0.00820, -0.00174]` (`-2.50%` lower Indic KL).
  2. **`P0` vs `B0` (`wd = 0.1`, `128` steps, no replay):** `dL = -0.12316 [-0.12861, -0.11591]` (`code -0.10506`, `math -0.14125`, `4/4` seeds) at matched Indic KL (`dK = -0.00002`).
  3. **`PR` vs `BR` (`P + replay` vs `Muon + replay`):** `dL = -0.12628 [-0.13318, -0.11848]` (`4/4` seeds), `dK = -0.00142 [-0.00677, +0.00266]` (`2/4` seeds lower; CI crosses zero, failing the strict `4/4` `K` gate).
  4. **Super-additive synergy `(PR - BR) - (P0 - B0)`:** `dL = -0.00312 [-0.00479, -0.00190]` and `dK = -0.00140 [-0.00271, -0.00026]` (both upper bounds `< 0`).
  5. **Chat-only vs chat+replay EMA counter rule (`PR` vs `PT`):** Excluding replay tokens from online EMA load counts (`PR`) beats counting chat+replay (`PT`) on `4/4` seeds by `dL = -0.01533 [-0.01724, -0.01342]` (`code -0.01339`, `math -0.01726`) at identical Indic KL (`+0.00003`).
  6. **Step-norm-matched control (`CR`, `mean g = 0.9758`):** Matching total Frobenius step norm raised attention multiplier from `0.69` to `0.9758`, lowering SFT loss (`-0.22245`) while increasing Indic KL by `+0.01964 [+0.01661, +0.02314]` (`+10.1%`, `4/4`) and Indic NLL by `+0.04474`.

## Arm Table (`4` Fresh Seeds `6811..6814`, `128` Steps, `wd = 0.1`, `lr = 0.001`)

| Arm | Replay (`1..97`) | `(GQA, Routed, EMA)` | Equal-Source `L` | `L_code` | `L_math` | Indic `KL` `K` | Indic `D` |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `Base` | - | Frozen native DR2 | `9.20071` | `8.16660` | `10.23482` | `0.00000` | `12.14185` |
| `BR` | ON (`15.7%`) | `(1.0, 1.0, none)` | `5.56063` | `5.13540` | `5.98586` | `0.19494` | `12.17662` |
| `B0` | OFF | `(1.0, 1.0, none)` | `5.52152` | `5.09398` | `5.94907` | `0.19849` | `12.12827` |
| `PT` | ON (`15.7%`) | `(0.69, a, chat+replay)` | `5.44968` | `5.03825` | `5.86111` | `0.19349` | `12.17813` |
| `PR` | ON (`15.7%`) | `(0.69, a, chat-only)` | `5.43435` | `5.02486` | `5.84384` | `0.19352` | `12.18257` |
| `P0` | OFF | `(0.69, a, chat-only)` | `5.39837` | `4.98892` | `5.80781` | `0.19847` | `12.12939` |
| `CR` | ON (`15.7%`) | `(g_t, g_t*a, chat)` | `5.21190` | `4.85821` | `5.56559` | `0.21316` | `12.22731` |

## Reproduction & Verification (CPU)
```bash
python verify_s68.py out
pytest -q test_s68.py
```
