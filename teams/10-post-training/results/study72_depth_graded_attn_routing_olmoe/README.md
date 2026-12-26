# Study 72: Depth-Graded Early-Layer Attention Damping and Causal L00-L07 Router Clamp Intervention on 6.9B 64-Expert OLMoE SFT

## Summary
Study 72 tests two prespecified questions on `allenai/OLMoE-1B-7B-0125-Instruct` (`b89a7c4bc24fb9e55ce2543c9458ce0ca5c4650e`, `3,136` trainable 2D matrices) under strictly 100% Muon-only opt-in zero-master `#2349` `BF16_SR` (`lr = 1e-4`, `wd = 0.1`, BF16 momentum `0.95`, 5 BF16 NS5 iterations, zero AdamW, zero FP32 masters) across `6` arms (`B0, D, P, Q, E, J`) x `2` counterbalanced fixed seeds (`7211/7212`) x `64` teacher-forced SFT updates on a fresh `1,024`-row human split completely disjoint from Study 70 (`#2411`), MBPP, and MATH-500 (MIT `openai/gsm8k` + BSD-3-Clause `Django 3.2` training/eval; retention KL evaluated on Apache-2.0 `allenai/openbookqa` + CC-BY `allenai/winogrande`, never backpropagated):

1. **Depth-graded promotion test (`E = (0.50, 0.88, a68)` sole candidate):** Does damping early-layer attention (`L00-L07 = 0.50`) while boosting late-layer attention (`L08-L15 = 0.88`) beat both standard Muon `B0` and uniform `P = (0.69, 0.69, a68)`?
2. **Causal inference-time `L00-L07` Base-ID clamp test (`J - E`):** Comparing reversed schedules `J = (0.88, 0.50, a68)` vs `E = (0.50, 0.88, a68)` (matched attention energy within `0.88%`) under both free routing (`K_free`) and inference-time `L00-L07` top-8 Base-ID clamping (`K_clamped`, recomputing live softmax gates and letting `L08-L15` route freely).

- **Decision (`STUDY72_VERIFY_PASS`, `13/13` committed cells, `20,000` ID-clustered bootstrap resamples over the 2 fixed seeds; training-seed variance is not inside the ID bootstrap CI):**
  - **`promote = False`** (retain uniform `P = (0.69, 0.69, a68)`): `E` failed retention vs `B0` (`dK = +0.00063`, Bonf-4 upper `+0.00936`), lost to uniform `P` on BOTH target `L` (`+0.00238`) and retention `K` (`+0.00953`) on both seeds, and was strictly dominated by equal-RMS uniform `Q = (0.7157, 0.7157, a68)` on BOTH `L` (`+0.00346`) and `K` (`+0.00807`) on both seeds.
  - **`mechanism_supported = False`**, **`equal_energy_ok = True`** (max attention energy gap `0.88%`), **`median_train_ratio = 0.9940x`** (`one cloud GPU`).
- **Key empirical findings:**
  1. **Cross-split replication of uniform `P`, `Q`, and `D` on `(L, K_free)` vs `B0` (with a `general_nll_free` fidelity-vs-generalization caveat):** On this fresh `1,024`-row split and two fresh fixed seeds (`7211/7212`), all three uniform attention-damped `a68` arms (`D = 0.50`, `P = 0.69`, `Q = 0.7157`) beat standard opt-in `#2349` Muon `B0` on BOTH target `L` (math and code) and aggregate retention `K_free` on BOTH seeds at matched runtime (`P - B0`: `dL = -0.01353`, `dK = -0.00890` / `-8.5%`, `K_obqa` `+0.00195` on `7211` / `-0.00408` on `7212`, `K_wg` supplying `94%` of pooled saving; `Q - B0`: `dL = -0.01462`, `dK = -0.00744`; `D - B0`: `dL = -0.00819`, `dK = -0.01626` / `-15.5%`). However, held-out general next-token NLL (`general_nll_free`, where `Base = 3.53931` and `B0 = 3.32424`) was slightly higher under `P` (`3.33389`, `+0.01149` / `+0.00781` vs `B0` on `7211`/`7212`) and `D` (`3.34752`), showing that lower `KL(base || fit)` measures fidelity to Base rather than guaranteed held-out NLL improvement.
  2. **Uniform damping beats splitting attention energy across depth on pooled KL (`K_Q < K_E < K_J`), driven strongly by seed `7211`:** At matched attention update energy (`<= 0.8825%` vs `1%` tolerance), leaving EITHER half of attention layers at `0.88` degraded pooled retention KL relative to equal-RMS uniform `Q = 0.7157` (`0.09753 < 0.10560 (E) < 0.11570 (J)`, `K_obqa` `0.06480 -> 0.07543 / 0.08665`). `Q` dominated `E` on both seeds (`E - Q` `dL = +0.00346`, `dK = +0.00807`), whereas `J - Q` reversed by seed (`+0.04066` on `7211` with `10/256` tail prompts supplying `59.6%` of the gap, vs `-0.00431` on `7212`).
  3. **Causal `L00-L07` Base-ID clamp rules out inference-time `L00-L07` ID flips alone as the primary mediator:** Clamping `L00-L07` top-8 expert IDs to Base (`overlap = 1.00000` on `L00-L07`) reduced KL by `+0.00596` to `+0.00959` nats on every arm (`~6.7-9.2%` of total KL). However, `88.75%` of `J - E`'s pooled KL difference (`+0.00897` clamped vs `+0.01011` free; `K_free - K_clamped` seeds `+0.00258 / -0.00031`, Bonf-3 lower `-0.00466`) and `93.45%` of `J - E`'s pooled `L08-L15` churn (`-0.00437` clamped vs `-0.00468` free) persisted under exact `L00-L07` Base-ID clamping. Note: as in Study 70, `muon_s72.py` assigns scale `1` to zero-hit experts without skipping momentum/decay/SR updates.

## Arm Table (`2` Fixed Seeds `7211/7212`, `64` Updates, `wd = 0.1`, `lr = 1e-4`, `one cloud GPU`)

| Arm | `(L00-07, L08-15, routed)` | Target `L` | `L_math` | `L_code` | `K_free` | `K_clamped` | `K_free - K_clamped` | `K_obqa` | `K_wg` | `gen_nll_free` | Late Churn (`free / clamp`) | Mean Train Time |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Base` | Frozen `OLMoE` | `2.08896` | `1.97902` | `2.19890` | `0.00000` | `0.00000` | `0.00000` | `0.00000` | `0.00000` | `3.53931` | `0.00000 / 0.00000` | `0.0s` |
| `B0` | `(1.00, 1.00, 1)` | `0.86132` | `0.54463` | `1.17802` | `0.10497` | `0.09722` | `+0.00775` | `0.06527` | `0.14467` | `3.32424` | `0.04162 / 0.03760` | `225.6s` |
| `D` | `(0.50, 0.50, a68)` | `0.85313` | `0.53728` | `1.16898` | `0.08871` | `0.08275` | `+0.00596` | `0.06101` | `0.11641` | `3.34752` | `0.04002 / 0.03578` | `223.1s` |
| `P` | `(0.69, 0.69, a68)` | `0.84779` | `0.53238` | `1.16320` | `0.09607` | `0.08751` | `+0.00856` | `0.06420` | `0.12793` | `3.33389` | `0.04124 / 0.03698` | `225.6s` |
| `Q` | `(0.7157, 0.7157, a68)` | `0.84671` | `0.53100` | `1.16241` | `0.09753` | `0.08852` | `+0.00901` | `0.06480` | `0.13025` | `3.33221` | `0.04143 / 0.03705` | `224.7s` |
| `E` | `(0.50, 0.88, a68)` | `0.85017` | `0.53604` | `1.16431` | `0.10560` | `0.09714` | `+0.00845` | `0.07543` | `0.13576` | `3.33659` | `0.04183 / 0.03783` | `224.3s` |
| `J` | `(0.88, 0.50, a68)` | `0.84698` | `0.53011` | `1.16385` | `0.11570` | `0.10611` | `+0.00959` | `0.08665` | `0.14476` | `3.35882` | `0.04650 / 0.04220` | `224.9s` |

## Prespecified Gate Contrasts (`verify_s72.py`, `PCG64(7299)`, `20,000` ID-Clustered Resamples, `2` Fixed Seeds)

| Contrast | Metric | Estimate | Prespecified Bound (`Bonf-4` / `Bonf-3`) | Seed `7211` / Seed `7212` |
| --- | --- | ---: | ---: | --- |
| `E - B0` (Bonf-4 upper) | `dL` / `dK` | `-0.01115` / `+0.00063` | `-0.00618` / `+0.00936` | `(-0.01162, -0.01069)` / `(+0.00793, -0.00668)` |
| `E - P` (Bonf-4 upper) | `dL` / `dK` | `+0.00238` / `+0.00953` | `+0.00342` / `+0.01567` | `(+0.00238, +0.00238)` / `(+0.01574, +0.00332)` |
| `J - E` (Bonf-3 lower) | `late_churn` | `+0.00468` | `+0.00376` | `(+0.00823, +0.00113)` |
| `J - E` (Bonf-3 lower) | `K_free` | `+0.01011` | `+0.00217` | `(+0.02730, -0.00709)` |
| `J - E` (Bonf-3 lower) | `K_free - K_clamped` | `+0.00114` | `-0.00466` | `(+0.00258, -0.00031)` |

*Descriptive unadjusted 95% ID-clustered CIs (2 fixed seeds; training-seed variance not inside CI):* `P - B0`: `dL = -0.01353 [-0.01829, -0.00924]`, `dK = -0.00890 [-0.01155, -0.00516]` (`7211: -0.00780`, `7212: -0.01000`); `Q - B0`: `dL = -0.01462 [-0.01992, -0.01000]`, `dK = -0.00744 [-0.00975, -0.00433]`; `E - Q`: `dL = +0.00346 [+0.00258, +0.00436]`, `dK = +0.00807 [+0.00343, +0.01373]`.

## Reproduction and Offline Verification (`CPU`)
```bash
python verify_s72.py --persist-dir out
pytest -q test_s72.py
```
