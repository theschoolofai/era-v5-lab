# Study 66: Per-Expert Load-Scaled Muon LR vs Uniform-LR and Reverse-Order Controls on Natural IID Multi-Domain SFT (Native Dry Run 2)

Evaluates whether assigning larger Muon updates to busier routed MoE experts (`F`: static train-histogram `sqrt(clip(p, 0.25, 4))` active-set mean-1 normalized; `O`: causal online EMA using `128` counters with zero pre-pass) improves natural IID balanced `code + math` SFT without increasing held-out Indic drift relative to standard ERA V5 zero-master `#2349` BF16 SR Muon (`B0`), uniform Jensen LR shrinkage (`G`: `(0.8518, 0.8518)`), expert-only shrinkage (`E`: `(1.0, 0.8518)`), and an exact within-layer reverse-order permutation control (`R`).

All runs use the native Dry Run 2 checkpoint (`ckpt_sha256 = 010db1b2640783941b05033d5e4b599c14ce4ddaefc2299c821f1d0f58b226d1`, `tok_sha256 = e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b`), training all `416` 2D matrices (`32` GQA attention + `384` routed MoE across `8` blocks x `16` experts) with zero-master `#2349` BF16 SR Muon (`lr_base = 0.001`, `beta = 0.95`, `q = 1`, `wd = 0.0`, `dropout = 0.0`, fused single-pass Triton `Philox4x32-10 + #2349 BF16_SR` kernel) while freezing shared experts, routers/biases, 1D norms, embeddings, `lm_head`, and buffers (`frozen_sha256 = 855773c7bd92ed87cb2bda6fc30c0e25f65e2f26b60dd76f16577d7ede45e189`, verified unchanged on all `24/24` fits).

## Executive Verdict: Retain `B0` (`promote = False`, `winner = B0`)

- **All `24/24` fits (`6` arms x `4` paired seeds `6611..6614`, `64` natural IID steps/fit) and `25/25` evaluations completed on `one cloud GPU` (`1055.9 s`, `0` nonfinites, `0` frozen-weight drift, `sr_parity = True`, `STUDY66_VERIFY_PASS`, `code_sha256` verified byte-for-byte against all 4 committed runner scripts).**
- **Do NOT promote `O` as a drop-in default under the conjunctive `dL <= -0.010` AND `dK <= 0` gate; retain `B0`.** All `6` arms lie on a clean, non-dominated `(L, K)` Pareto frontier (`G -> R -> E -> B0 -> F -> O`).
- **Headline causal contrasts (exact `4^4 = 256` ordered paired seed resamples, equal-source test NLL `L = 0.5 * L_code + 0.5 * L_math`, held-out Indic drift NLL `D`, full-vocab `KL(Base || arm)` `K`):**
  - `O - B0` (causal online EMA, `0.9995x` runtime): **`dL = -0.24342 [-0.24702, -0.23802]`** (`code -0.19745`, `math -0.28939`), `dK = +0.03505 [+0.03111, +0.03999]`, `dD = +0.10058 [+0.09277, +0.10840]`.
  - `F - B0` (static train-histogram forward load): **`dL = -0.22394 [-0.22672, -0.21958]`** (`code -0.17849`, `math -0.26940`), `dK = +0.03025 [+0.02678, +0.03354]`, `dD = +0.08563 [+0.07975, +0.09004]`.
  - `F - R` (pure load ordering at identical score multiset): **`dL = -0.36925 [-0.37658, -0.36192]`** (`code -0.30649`, `math -0.43201`), `dK = +0.04520 [+0.04061, +0.04974]`.
  - `O - F`: `dL = -0.01947 [-0.02062, -0.01852]`, `dK = +0.00480 [+0.00316, +0.00645]` (`O` tracks `F` at `r = 0.9956` by step 8 and outperforms static `F` on `4/4` seeds as live routing adapts).
  - `G - B0` (uniform `0.8518x`): `dL = +0.21221 [+0.20861, +0.21580]`, `dK = -0.02762 [-0.03174, -0.02405]`.
  - `E - B0` (routed experts `0.8518x`, attn `1.0x`): `dL = +0.10479 [+0.10161, +0.10796]`, `dK = -0.01055 [-0.01209, -0.00916]`.
  - `G - E` (attention `0.8518x` only): `dL = +0.10742 [+0.10660, +0.10831]`, `dK = -0.01706 [-0.01954, -0.01501]`.
  - `R - B0` (reverse load order): `dL = +0.14531 [+0.14076, +0.14986]`, `dK = -0.01495 [-0.01628, -0.01361]`.

## Complete 4-Seed x 6-Arm Pareto Table

Natural IID balanced batches (`2` code + `2` math drawn independently with replacement per step via `PCG64(seed)`, zero synthetic length swings; `205` code + `404` math train rows, `48` code + `96` math test rows). Drift evaluation uses `256` official held-out Indic passages across 11 scripts (eval-only).

| Arm | `(attn_mu, routed_mu)` | Equal-Source `L` | `L_code` | `L_math` | Indic Drift `D` | Indic `KL` `K` | Med Fit (s) | Avg `mean(mu^2)` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Base` | Frozen native DR2 | `9.20071` | `8.16660` | `10.23482` | `12.14185` | `0.00000` | - | - |
| `G` | `(0.8518, 0.8518)` Uniform Jensen | `7.13956` | `6.54723` | `7.73189` | `11.95605` | `0.09500` | `32.89` | `0.7256` |
| `R` | `(1.0, reverse static)` Hot-damped | `7.07266` | `6.49363` | `7.65169` | `11.97944` | `0.10767` | `32.90` | `1.0984` |
| `E` | `(1.0, 0.8518)` Expert-only shrink | `7.03214` | `6.46554` | `7.59873` | `11.99140` | `0.11206` | `32.92` | `0.7256` |
| `B0` | `(1.0, 1.0)` Standard `#2349` Muon | `6.92735` | `6.36563` | `7.48907` | `12.01927` | `0.12262` | `32.98` | `1.0000` |
| `F` | `(1.0, forward static)` Mean-1 norm | `6.70341` | `6.18714` | `7.21967` | `12.10489` | `0.15286` | `32.94` | `1.1075` |
| `O` | `(1.0, forward online EMA)` Mean-1 | `6.68393` | `6.16818` | `7.19968` | `12.11985` | `0.15767` | `32.99` | `1.1198` |

## Key Mechanistic Findings

1. **Pure Load Ordering Drives a `-0.369 nat` SFT Swing Under Muon:** Holding the exact score multiset and active-set mean spectral step `1.000000` (`max_mean_error = 7.77e-16`, recomputed by `diag_s66.py --verify`) fixed, forward load scaling (`F`) beats reverse ordering (`R`) by `-0.36925 nats` and beats `B0` by `-0.22394 nats` across both domains. Causal zero-prepass online EMA (`O`, `128` counters) reaches `-0.24342 nats` vs `B0` at `0.9995x` runtime (`32.99 s` vs `32.98 s`), tracking `F` at `r = 0.9956` by step 8 and `r = 0.9420` by step 64 (`diag_s66.py --verify`).
2. **Why Indic KL Rose Under `F`/`O` (Committed in `routing_diag.json`, Recomputed by `diag_s66.py --verify`):** Comparing the pooled 4-seed SFT calibration counts (`out/run_summary.json`) against per-expert routed counts on the held-out Indic passages (`routing_diag.json`), natural SFT and held-out Indic expert traffic are positively correlated (`Pearson +0.6222`, `Spearman +0.7241`; top-25% SFT experts carry `2.403x` mean Indic traffic vs `0.145x` for bottom-25% SFT experts), so boosting hot SFT experts also moves the highest-traffic Indic experts. The Indic routing counts in `routing_diag.json` were measured on the same `256` held-out Indic passages (`data_s66.py:209-245`) used to evaluate `K`, so the routing correlation and `K` share their evaluation passages. Study 60's `B1` lowered `K` only because it combined forward load scaling with `-14.8%` Jensen shrinkage (`G: dK = -0.02762`) and `beta^d` (`B2: dK = -0.00914`).
3. **Attention-vs-Expert Retention Asymmetry (`G - E` vs `E - B0`):** Lowering attention LR by `-14.8%` (`G - E`) delivered `61.8%` of `G`'s Indic KL savings (`-0.01706` vs `-0.01055` for routed experts `E - B0`) at `6.30 nats/KL` vs `9.93 nats/KL` for experts.
4. **Lab Rule 6 (Kernel Gradient Coverage):** Both the fused Triton `Philox4x32-10 + #2349 BF16_SR` kernel and the per-expert scaling branch in `load_muon_s66.py` run strictly inside `optimizer.step()` after `loss.backward()`. `diag_s66.py --bench` (and `test_s66.py::test_committed_routing_diag_and_rule6`) prints and checks the non-zero gradient parameter lists with the fast path OFF (`B0`) vs ON (`O`), confirming identical lists (`["blocks.0.attn.q.weight", "blocks.0.moe.experts.0.gate.weight"]`, frozen `norm.weight` absent in both).

## Scope Limits & Artifact Notes

- Evaluated over `64` natural IID steps on the native Dry Run 2 checkpoint (`8` GQA blocks + `16` routed experts/block) at `wd = 0.0`, `lr = 0.001`; makes no claim about non-zero weight decay regimes, longer horizons, or behavior at the production scale TSAI sets.
- Every 1D parameter (norms, embeddings, routers, `lm_head`) is frozen (`load_muon_s66.py`) to isolate 2D Muon dynamics; because ERA V5's 28 Nov trainer rule routes non-2D parameters to AdamW, this study makes no claim about the hybrid AdamW non-2D trainer path.
- Math rows come from `sft-math-hendrycks-math-train` (`EleutherAI/hendrycks_math` `train` split at `21a5633873b6a120296cce3e2df9d5550074f4a3`; test split and MATH-500 held out), with test rows held back from that train pool. Zero item text, answers, or completions are committed in `out/`.
- `out/` is committed byte-identically from the exact committed runner files (`SHA256SUMS.txt` and `run_summary.json` `code_sha256` verified by `verify_s66.py`).

## Reproduction & Verification

```bash
python teams/10-post-training/results/study66_expert_load_muon_dr2/verify_s66.py \
  teams/10-post-training/results/study66_expert_load_muon_dr2/out
python teams/10-post-training/results/study66_expert_load_muon_dr2/diag_s66.py --verify --bench
python -m pytest -q teams/10-post-training/results/study66_expert_load_muon_dr2/test_s66.py
```

Expected output: `{"status": "STUDY66_VERIFY_PASS", "fits": 24, "evals": 25, "winner": "B0"}`, `{"status": "STUDY66_DIAG_PASS", ...}` (recomputing `Pearson +0.6222`, `Spearman +0.7241`, `top25_indic_mean_rel = 2.403`, `o_vs_f_step8_mean = 0.9956`, `max_mean_error = 7.77e-16`), exact Rule 6 gradient-coverage + CPU Philox benchmark parity, and `7 passed` on `CPU`.
