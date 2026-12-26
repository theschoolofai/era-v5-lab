# Study 59: FP32 Master Weights vs Zero-Master BF16 Stochastic Rounding Under Muon on Native Dry Run 2

Evaluates whether maintaining an FP32 master weight copy under 100% Muon-only sparse post-training (`R`: FP32 master + RN forward cast with RN export `RR` and fresh SR export `RS`; `S`: FP32 master + SR forward cast with RN export `SR` and SR export `SS`) earns its memory over zero-master BF16 stochastic rounding (`Z`, PR `#2349`) and a zero-master BF16 round-to-nearest control (`N`).

All runs use the native Dry Run 2 checkpoint (`checkpoint_sha256 = 010db1b2640783941b05033d5e4b599c14ce4ddaefc2299c821f1d0f58b226d1`, `tokenizer_sha256 = e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b`), training all `416` 2D matrices (`32` GQA attention + `384` routed MoE) with 100% Muon (`momentum = 0.95`, `lr = 1e-3`, zero AdamW states) while freezing all shared experts, routers, norms, embeddings, LM head, and buffers (`frozen_sha256 = 9b8365756ccdddb7b7a16b2dcdfb588f660031014d4dfebbf65f1555feadb6dc`, verified unchanged on all `16/16` fits).

## Executive Verdict: Retain `Z` (`promote_RS = False`)

- **All `16/16` fits and `25/25` evaluations completed cleanly** (`4` seeds `5911..5914` x `4` arms `Z, N, R, S` in rotated orders `ZNRS / NRSZ / RSZN / SZNR`, `80` steps/fit, `512` sealed copy/reverse test strings + `512` sealed addition drift strings, `1531.5 s` total runner wall time on `one cloud GPU`, `0` nonfinites, `0` frozen hash changes, `route_change_frac_vs_base = 0.0000` on all `24` trained endpoints).
- **Do NOT add an FP32 master copy or single-shot SR export (`2/8` conjunctive promotion gates passed; `0/6` quality/decomposition/drift gates passed). Retain zero-master BF16 SR (`Z`, PR `#2349`).**
- **Primary paired bootstrap (`PCG64(5999)`, `20,000` replicates over `512` sealed test strings, 4-seed mean):**
  - **`L_N - L_Z` (SR rescue vs BF16 RN):** **`+0.655633 nats`** (`95% CI [+0.634982, +0.676660]`, `4/4` seeds `+0.653..+0.657`)
  - **`L_Z - L_RS` (total FP32-master `RS` gain over `Z`, positive favors `RS`):** **`-0.006169 nats`** (`95% CI [-0.006385, -0.005955]`, `4/4` seeds negative: zero-master `Z` beats `RS`)
  - **`L_Z - L_SS` (pure storage effect, SR forward held fixed):** **`+0.000017 nats`** (`95% CI [-0.000054, +0.000091]`, statistically zero)
  - **`L_SS - L_RS` (pure forward-trajectory effect, FP32 master held fixed):** **`-0.006186 nats`** (`95% CI [-0.006394, -0.005978]`, `100.3%` of the gap)
  - **`L_RR - L_RS` / `L_SR - L_SS` (single-shot SR export effect):** **`-0.000023 nats`** (`[-0.000071, +0.000025]`) / **`+0.000032 nats`** (`[-0.000011, +0.000075]`), both zero
  - **`K_RS - K_Z` (held-out KL drift penalty of `RS` over `Z`):** **`+0.011933 nats`** (`95% CI [+0.010550, +0.013340]`, `4/4` seeds worse drift under `RS`)
  - **Peak memory overhead (`R - Z`):** **`+0.586 GiB`** (`2.845 / 3.178 GiB` vs `2.263 / 2.650 GiB` allocated / reserved)

## Complete 4-Seed x 6-Endpoint Results

Base checkpoint: `test_nll = 3.82209` (`C = 3.85247`, `R = 3.79172`), `drift_nll = 4.04867`.

| Endpoint | Precision Regime | 5911 NLL | 5912 NLL | 5913 NLL | 5914 NLL | Mean NLL | Mean `KL(Base \|\| A)` | Peak Alloc / Res (GiB) | Median Fit (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Base` | Frozen checkpoint | `3.82209` | `3.82209` | `3.82209` | `3.82209` | `3.82209` | `0.00000` | - | - |
| `Z` | Zero-master BF16 SR (`#2349`) | `2.07075` | `2.07039` | `2.07456` | `2.06979` | `2.07137` | `2.14180` | `2.263 / 2.650` | `137.07` |
| `SS` | FP32 master + SR fwd, SR export | `2.07099` | `2.07074` | `2.07394` | `2.06975` | `2.07135` | `2.14456` | `2.845 / 3.197` | `134.66` |
| `SR` | FP32 master + SR fwd, RN export | `2.07097` | `2.07079` | `2.07387` | `2.06991` | `2.07139` | `2.14381` | `2.845 / 3.197` | `134.66` |
| `RR` | FP32 master + RN fwd, RN export | `2.07754` | `2.07693` | `2.07961` | `2.07599` | `2.07752` | `2.15338` | `2.845 / 3.178` | `47.74` |
| `RS` | FP32 master + RN fwd, SR export | `2.07754` | `2.07692` | `2.07963` | `2.07606` | `2.07754` | `2.15373` | `2.845 / 3.178` | `47.74` |
| `N` | Zero-master BF16 RN (control) | `2.72755` | `2.72675` | `2.72781` | `2.72591` | `2.72700` | `0.23336` | `2.263 / 2.629` | `47.05` |

## Mechanistic Finding: Forward-Pass Sub-Half-ULP Visibility Lag

Step-1 gradient and weight SHA-256 checks passed on all `4/4` seeds (`identical_step1_grads = true`, `first_write_Z_eq_S = true`, `first_write_N_eq_R = true`):

1. **Sub-half-ULP forward lag under `R`:** Starting on the BF16 grid, `91.01%` of attention entries and `97.13%` of routed MoE entries have step-1 updates `|d| < h/2`. Under `R` (FP32 master + RN forward cast), those updates stay invisible to the forward pass on step 1 (`flip_fraction = 8.99%` attn / `1.63%` MoE, `||Delta W||_F / ||d||_F = 0.636 / 0.532`), dropping step 1 -> 2 training loss by only `-0.0092 nats` (identical to stalled `N`) vs `-0.0740 nats` in `Z` and `S` (`8.04x` faster initial progress). Even after `R` accumulates past `h/2` by step 8, it never closes the gap (`+0.00617 nats` worse test NLL and `+0.01193 nats` worse KL drift at step 80).
2. **Exact second-moment confirmation in `Z`:** Across all 4 seeds and steps `1, 8, 40, 80`, realized sub-ULP squared step perturbation in `Z` matches analytical `sum(h |d|)` within `0.15%` (`z_real_over_pred_sub_h = 0.9985..0.9998` attn; `0.9995..1.0012` routed MoE).
3. **Zero storage gain in `S`, with higher weight chatter:** `S` removes `R`'s visibility lag and matches `Z` (`L_Z - L_SS = +0.000017`), but incurs `3x-4x` higher per-step weight flip chatter (`flip_fraction = 36%-40%` attn / `14%-27%` MoE vs `Z`'s `15%-19%` / `3.5%-7.6%`), `+0.586 GiB` extra memory, and slightly worse KL drift (`K_SS - K_Z = +0.002765`).

## Scope Limits & Artifact Notes

- Evaluated over `80` steps on the native Dry Run 2 checkpoint (`8` GQA blocks + `16` routed experts/block) using synthetic copy/reverse and addition drift tasks; does not measure multi-thousand-step horizons or behavior at the production scale TSAI sets.
- `Z` and `S` fit wall time (`137.1 s` / `134.7 s`) reflects the study's exact pure-PyTorch `Philox4x32-10` per-tensor PRNG used for cross-device determinism (`R / Z = 0.348x`); production PR `#2349` uses native PyTorch RNG.
- `out/` is committed byte-identically from the GPU run (`SHA256SUMS.txt` verified); `out/run_summary.json` retains the pre-packaging hashes of the run scripts prior to docstring cleanup.

## Reproduction & Verification

```bash
python -m pytest -q teams/10-post-training/results/study59_muon_master_vs_sr/test_s59.py
python teams/10-post-training/results/study59_muon_master_vs_sr/verify_s59.py \
  teams/10-post-training/results/study59_muon_master_vs_sr/out
```

Expected output: `3 passed` and `STUDY59_VERIFY_PASS files=42 fits=16/16 evals=25/25 promote_RS=False`.

Full run command (on `one cloud GPU` with native Dry Run 2 checkpoint and tokenizer):

```bash
python teams/10-post-training/results/study59_muon_master_vs_sr/study_s59.py \
  --repo . --adapter <adapter.yaml> --ckpt <checkpoint.pt> --tok <tokenizer_p1536.json> \
  --out-dir teams/10-post-training/results/study59_muon_master_vs_sr/out --device cuda
```
