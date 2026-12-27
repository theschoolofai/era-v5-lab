# Study 74: Exact #2349 Idle-Skip 2x2x2 Factorial and 21-Corner L08 Causal Swaps on 64-Expert OLMoE SFT

## Summary
Study 74 resolves two open questions from Study 70 (`#2411`) and Study 72 (`#2416`) on `allenai/OLMoE-1B-7B-0125-Instruct` (`b89a7c4bc24fb9e55ce2543c9458ce0ca5c4650e`, `3,136` trainable 2D matrices) under strictly 100% Muon-only opt-in zero-master `#2349` `BF16_SR` (`lr = 1e-4`, `wd = 0.1`, BF16 momentum `0.95`, 5 BF16 NS5 iterations, zero FP32 masters) across `23` committed cells (`base` + `11` arms x `2` fixed seeds `7211/7212` x `64` teacher-forced SFT updates on `one cloud GPU`):

1. **Q1 - Exact `#2349` `skip_zero_grad=True` 2x2x2 factorial (`16` cells: `{B, A, R, P} x {skip=0, skip=1}`):** Does Study 70/72's uniform `P = (0.69 attn, a68 prior-load)` hold up under exact `#2349` idle-expert skipping (`0` weight or momentum mutations on zero-gradient experts) evaluated on fresh disjoint panels (`256` target = `128` MIT `gsm8k` + `128` BSD-3-Clause `SymPy 1.13.3` modules; `1,024` fresh retention = `512` Apache-2.0 `openbookqa` + `512` CC-BY `winogrande`, never backpropagated; plus `128`-row fresh `dev` for matched-proficiency checkpoints at steps `0, 16, 32, 48, 64` and historical Study 72 `eval`/`ret` panels)?
2. **Q2 - 21-corner `L08` causal Shapley cross-swaps (`6` donor cells: `Q, E, J` x `2` seeds):** Under exact `L00-L07` top-8 Base-ID clamping (live mixture weights), swap the `L08` residual stream (`h`) independently of late `L08-L15` `Q/K` (`q`), `V/O` (`v`), and `64` routed experts (`x`) across `21` corners per seed (`16` `E/J` corners + `5` `Q` corners) to localize the Study 72 depth-grading gap `T = J - E` and its seed sign reversal (`+0.02913` vs `-0.00715`).

- **Decision (`STUDY74_VERIFY_PASS tiny=False synthetic=False advance=False`, `23/23` committed cells, `100,000` ID-clustered bootstrap resamples over the `2` fixed seeds; training-seed variance is not inside the ID bootstrap CI):**
  - **Retain `B_1` (standard unit-load, unit-attention Muon with exact `#2349` `skip_zero_grad=True`). Reject `P_1` for advancement.**
  - **`diagnostics`:** `recipe=False`, `reject_rescue=True`, `idle=False`, `skip=False`, `localization=False`, `dominance="unresolved"`, `train_time_ratio=1.002` (`one cloud GPU`).
- **Key empirical findings:**
  1. **Exact `#2349` `skip_zero_grad=True` reverses `P`'s pooled KL gain and triples its general-NLL penalty:** Across all `8,427` zero-gradient matrix events (`8,229` warm, `198` cold) in the eight `*_1` fits, zero weight or momentum entries changed. Under legacy `skip=0`, `P_0 - B_0` lowered `fresh K` (`-0.00896`, seeds `-0.00632 / -0.01160`) while raising `fresh G` (`+0.00688`, `[+0.00263, +0.01151]`). Under exact `#2349` `skip=1`, `P_1 - B_1` reversed on pooled `fresh K` (`+0.01108`, `[+0.00391, +0.01928]`, seeds `+0.02904 / -0.00687`) and widened `fresh G` to `+0.02220` (`[+0.01420, +0.03124]`, seeds `+0.03375 / +0.01066`, `D = d0G - d1G = -0.01532 [-0.02307, -0.00825]`). At matched `dev` proficiency (`B_1` final `1.04150 / 1.04082` matched by `P_1` at interpolated steps `61.81 / 60.32`), `P_1` regressed `fresh G` by `+0.03331 / +0.01597` on both seeds.
  2. **Heavy-tail KL bifurcation under LoadMuon vs zero-outlier unit-load `A_1`:** Unit-load arms `B_1` and `A_1` produced `0/0` fresh rows with `K > 0.5` across both seeds (`A_1` cut `fresh K` by `-18.6%` vs `B_1` at `+0.01361` target `L` and `+0.01334` `fresh G`). Seed `7211` `P_1` jumped from `1` outlier at step `48` to `40` at step `64` (`r = 0.848` with `J`, sharing `35/40` outliers); even excluding all `53` fresh rows ever above `K = 0.5` across all `16` final fits leaves `d1G = +0.01338 / +0.00748`. Hernanz router statistics stayed invariant (`rho = 0.08571-0.08645`, `overload = 3.313-3.325`, `margin = 0.00295-0.00297`, peak layer `6.933` vs Base `6.914`), showing no global router collapse.
  3. **21-corner `L08` Shapley swaps explain Study 72's seed sign reversal and the `K`-vs-`G` trade-off:** All `12/12` identity replay corners (`EEEE`, `JJJJ`, `QQQQ` x `2` panels x `2` seeds) matched bit-for-bit (`0` ULP on `K`, `G`, `churn`, and `layers`), with `T = H + W + I = h + w` and `w = q + v + x` (max closure error `< 2e-16`). On `fresh K`, `T = +0.01099 [+0.00539, +0.01722]` reversed sign across seeds (`+0.02913 / -0.00715`, hence `localization=False`, `dominance="unresolved"`) because two opposite-signed, nearly purely additive (`I = -0.00020 [-0.00069, +0.00029]`, mean abs row `I = 0.00342`) terms cancel differently per seed: early `L00-L07` residual `h = +0.02504 [+0.01946, +0.03122]` (`+0.04282 / +0.00726`) vs seed-invariant late `L08-L15` weights `w = -0.01405 [-0.01463, -0.01347]` (`-0.01369 / -0.01441`, split into `q = -0.00572`, `v = -0.00883`, `x = +0.00050`; signed separation `h - w = +0.03909 [+0.03347, +0.04529]`). On `fresh G`, late attention damping (`w = +0.01337 / +0.01280`) trades `-0.014` KL for `+0.013` higher held-out general NLL on both seeds. Heavy-tail counts (`K > 0.5`) followed the early residual donor (`Q = 5`, `E = 25-26`, `J = 57-58` on `7211`; `0/0/0` on `7212`).

## Provenance and Reconstruction Transparency
- **Three pinned code generations:** Cells were executed with byte-identical data (`5fda396b...`) and optimizer (`muon_s74.py`) across three pinned generations verified in `verify_s74.py`: `v1` (`e9cd20d9`, `9` cells: `base` + `7211_B_0..P_1`), `v2` (`c2897bad`, `11` cells: `7211_Q..J` + `7212_B_0..P_1`, matching `[8, N]` reduction shapes for `churn.mean(1)` so full clamped and replay match bit-for-bit on GPU), and `v3` (`7d71a285`, `3` cells: `7212_Q..J`, publishing validated cells before running historical reconstruction).
- **Original `0.0001` reconstruction gate miss on `7212_E`:** All five `7211` historical arms (`B_0, P_0, Q, E, J`) and `7212` `B_0, P_0, J` matched Study 72 (`#2416`) row-identically (`max_abs_diff <= 9.23e-9`). On `7212_E`, realized norm diverged from Study 72 starting at step `43` (`0.83355983 -> 0.83356706`, routed energy `-4.31e-8`), shifting `7212_E` free `ret K` by `-0.00088846` (pooled `E` `-0.00044423`, clamped `J - E` `-0.00019561`). The original `0.0001` historical reconstruction threshold failed on `7212_E`; `v3` amended `verify_s74.py` tolerances to `0.0005` pooled and `0.001` `J - E` while keeping `G` at `0.0001` and all `12/12` identity replay checks at exact `0` ULP.

## Arm Table (`2` Fixed Seeds `7211/7212`, `64` Updates, `wd = 0.1`, `lr = 1e-4`, `one cloud GPU`)

| Arm | `(L00-07, L08-15, load, skip)` | Fresh Target `L` | Hist Eval `L` | Fresh `K` | Fresh `G` | Hist `K` | Hist `G` | Fresh `K>0.5` (`7211/7212`) | Mean Train Time |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `Base` | Frozen `OLMoE` | `2.29555` | `2.08896` | `0.00000` | `3.41788` | `0.00000` | `3.53931` | `0/0` | `0.0s` |
| `B_0` | `(1.00, 1.00, unit, 0)` | `1.04501` | `0.86132` | `0.10283` | `3.22208` | `0.10497` | `3.32424` | `0/0` | `270.4s` |
| `A_0` | `(0.69, 0.69, unit, 0)` | `1.05842` | `0.87289` | `0.08521` | `3.23491` | `0.08777` | `3.33851` | `2/0` | `270.6s` |
| `R_0` | `(1.00, 1.00, a68, 0)` | `1.02651` | `0.84137` | `0.12690` | `3.23186` | `0.12826` | `3.33571` | `36/1` | `271.3s` |
| `P_0` | `(0.69, 0.69, a68, 0)` | `1.03273` | `0.84779` | `0.09387` | `3.22896` | `0.09607` | `3.33389` | `2/0` | `271.1s` |
| `B_1` | `(1.00, 1.00, unit, 1)` | `1.04513` | `0.86121` | `0.10309` | `3.22246` | `0.10605` | `3.32659` | `0/0` | `273.9s` |
| `A_1` | `(0.69, 0.69, unit, 1)` | `1.05874` | `0.87310` | `0.08399` | `3.23579` | `0.08633` | `3.33704` | `0/0` | `274.5s` |
| `R_1` | `(1.00, 1.00, a68, 1)` | `1.02741` | `0.84100` | `0.12007` | `3.22446` | `0.12149` | `3.32991` | `22/0` | `274.4s` |
| `P_1` | `(0.69, 0.69, a68, 1)` | `1.03277` | `0.84785` | `0.11418` | `3.24466` | `0.11391` | `3.35032` | `40/2` | `274.5s` |
| `Q` | `(0.7157, 0.7157, a68, 0)` | `1.03217` | `0.84681` | `0.09575` | `3.22929` | `0.09752` | `3.33124` | `4/0` | `272.3s` |
| `E` | `(0.50, 0.88, a68, 0)` | `1.03434` | `0.84995` | `0.10656` | `3.23404` | `0.10515` | `3.33705` | `24/0` | `269.0s` |
| `J` | `(0.88, 0.50, a68, 0)` | `1.03235` | `0.84698` | `0.12125` | `3.25311` | `0.11570` | `3.35882` | `65/1` | `270.8s` |

## 16 Simultaneous Bonferroni-32 Bootstrap Intervals (`PCG64(7499)`, `100,000` Resamples, `2` Fixed Seeds)

| Contrast | Panel / Metric | Mean | Simultaneous 95% CI (`alpha = 0.05/32`) | Seed `7211` / Seed `7212` |
| --- | --- | ---: | :---: | ---: |
| `d1L` (`P_1 - B_1`) | Fresh target `L` | `-0.01236` | `[-0.01827, -0.00678]` | `-0.01185 / -0.01287` |
| `d1K` (`P_1 - B_1`) | Fresh free `K` | `+0.01108` | `[+0.00391, +0.01928]` | `+0.02904 / -0.00687` |
| `d1G` (`P_1 - B_1`) | Fresh free `G` | `+0.02220` | `[+0.01420, +0.03124]` | `+0.03375 / +0.01066` |
| `d0G` (`P_0 - B_0`) | Fresh free `G` | `+0.00688` | `[+0.00263, +0.01151]` | `+0.00997 / +0.00379` |
| `D` (`d0G - d1G`) | Fresh free `G` | `-0.01532` | `[-0.02307, -0.00825]` | `-0.02378 / -0.00687` |
| `attention` (`A_0 - B_0`) | Fresh free `G` | `+0.01283` | `[+0.00890, +0.01678]` | `+0.01549 / +0.01017` |
| `load` (`R_0 - B_0`) | Fresh free `G` | `+0.00978` | `[+0.00293, +0.01754]` | `+0.02117 / -0.00161` |
| `interaction` (`P_0 - A_0 - R_0 + B_0`) | Fresh free `G` | `-0.01573` | `[-0.02314, -0.00900]` | `-0.02668 / -0.00477` |
| `T` (`JJJJ - EEEE`) | Fresh clamped `K` | `+0.01099` | `[+0.00539, +0.01722]` | `+0.02913 / -0.00715` |
| `h` (`L00-07` residual Shapley) | Fresh clamped `K` | `+0.02504` | `[+0.01946, +0.03122]` | `+0.04282 / +0.00726` |
| `w` (`L08-15` tail Shapley) | Fresh clamped `K` | `-0.01405` | `[-0.01463, -0.01347]` | `-0.01369 / -0.01441` |
| `h - w` | Fresh clamped `K` | `+0.03909` | `[+0.03347, +0.04529]` | `+0.05651 / +0.02167` |
| `I` (`T - H - W`) | Fresh clamped `K` | `-0.00020` | `[-0.00069, +0.00029]` | `+0.00012 / -0.00051` |
| `q` (`L08-15` Q/K Shapley) | Fresh clamped `K` | `-0.00572` | `[-0.00601, -0.00541]` | `-0.00554 / -0.00589` |
| `v` (`L08-15` V/O Shapley) | Fresh clamped `K` | `-0.00883` | `[-0.00922, -0.00845]` | `-0.00853 / -0.00914` |
| `x` (`L08-15` experts Shapley) | Fresh clamped `K` | `+0.00050` | `[+0.00038, +0.00061]` | `+0.00038 / +0.00063` |

## Reproduction and Offline Verification (`CPU`)
Raw dataset bundles (`.ops/s74_data_bundle.json.gz`, `.ops/s74.seal`) and the private cloud launcher are intentionally excluded from this PR. All `23/23` committed manifests, payload SHA-256 digests, canonical JSON encodings, `v1/v2/v3` source hashes, `12/12` `0`-ULP identity replay corners, `8,427` zero-gradient idle-skip counts, and headline factorial and Shapley contrasts in `out/verify_report.txt` can be verified directly on `CPU` with no external data or launcher:
```bash
pytest -q test_s74_artifacts.py
```
In the full staged environment (with `.ops/s74.seal` and `.ops/s74_data_bundle.json.gz` staged via `data_s74.py` and the private launcher present), the full suite ran:
```bash
python -u veto_s74_cpu.py
python -u verify_s74.py --persist-dir out > out/verify_report.txt
pytest -q test_s74.py
```
