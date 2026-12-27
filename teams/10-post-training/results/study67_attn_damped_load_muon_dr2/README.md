# Study 67: Attention-Damped Online Load-Scaled Muon (`P`) vs Standard Muon (`B0`) and Matched Controls on Natural IID Multi-Domain SFT (Native Dry Run 2)

Evaluates whether pairing a reduced attention Muon multiplier (`attn_mu = 0.69`) with zero-prepass causal online EMA load-scaled routed Muon (`128` counters, `H <- 0.9 H + 0.1 n[t]`, `w_e = sqrt(clip(16 H_e / sum_layer(H), 0.25, 4))`, FP64 active-set mean-`r` normalization) strictly Pareto-dominates standard ERA V5 zero-master `#2349` BF16 SR Muon (`B0`) on both natural IID balanced `code + math` SFT NLL (`L`) and held-out Indic retention (`K`) across `4` fresh paired seeds (`6711..6714`).

All runs reset the native Dry Run 2 checkpoint (`ckpt_sha256 = 010db1b2640783941b05033d5e4b599c14ce4ddaefc2299c821f1d0f58b226d1`, `tok_sha256 = e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b`), training all `416` 2D matrices (`32` GQA attention + `384` routed MoE across `8` blocks x `16` experts) with zero-master `#2349` BF16 SR Muon (`lr_base = 0.001`, `beta = 0.95`, `q = 1`, `wd = 0.0`, `dropout = 0.0`, fused single-pass Triton `Philox4x32-10 + #2349 BF16_SR` kernel) while freezing shared experts, routers/biases, 1D norms, embeddings, `lm_head`, and buffers (`frozen_sha256 = 855773c7bd92ed87cb2bda6fc30c0e25f65e2f26b60dd76f16577d7ede45e189`, verified unchanged on all `24/24` fits).

## Executive Verdict: Promote `P` to Opt-In Validation (`promote = True`, `winner = P`)

- **All `24/24` fits (`6` arms x `4` fresh paired seeds `6711..6714`, `64` natural IID steps/fit) and `25/25` evaluations completed on `one cloud GPU` (`1098.5 s`, `0` nonfinites, `0` frozen-weight drift, `sr_parity = True`, `STUDY67_VERIFY_PASS`, `code_sha256` verified byte-for-byte against all 4 committed runner scripts, `max_mean_error = 8.88e-16`).**
- **All `11/11` conjunctive primary promotion gates passed (`P-B0`, `P-U`, `P-C`, `code`, `math`, `mean_loss`, `drift`, `matched_K`, `time`, `complete`, `audits`).** Both `B0` and global-LR-damped `C` are strictly Pareto-dominated and eliminated from the `(L, K)` frontier (`U -> Q -> P -> O`).
- **Headline causal contrasts (exact `4^4 = 256` ordered paired seed resamples, equal-source test NLL `L = 0.5 * L_code + 0.5 * L_math`, held-out Indic `KL(Base || arm)` `K`, held-out Indic NLL `D`):**
  - `P - B0` (primary `(0.69, 1.0, 1)` vs standard `#2349` Muon): **`dL = -0.04223 [-0.04699, -0.03778]`** (`code -0.04685`, `math -0.03760`, `4/4` seeds), **`dK = -0.00332 [-0.00407, -0.00244]`** (`-2.88%` lower Indic KL, `4/4` seeds), `dD = +0.00069 [-0.01642, +0.01430]`, median paired fit-time ratio **`0.9947x`** (`<= 1.05x` gate).
  - `P - C` (differential attention damping vs global-LR-damped `O` at `0.859424x`): **`dL = -0.01847 [-0.01977, -0.01717]`** (`4/4` seeds), **`dK = -0.00546 [-0.00622, -0.00476]`** (`-4.65%` lower Indic KL, `4/4` seeds), `dD = -0.01799 [-0.02683, -0.01061]`.
  - `P - U` (online load scaling vs uniform experts at matched `attn_mu = 0.69`): **`dL = -0.26481 [-0.26661, -0.26312]`** (`code -0.21600`, `math -0.31362`, `4/4` seeds), `dK = +0.02749 [+0.02434, +0.03185]`.
  - `(P - U) - (O - B0)` (super-additive interaction): **`dL = -0.01593 [-0.01958, -0.01289]`**, **`dK = -0.00655 [-0.00802, -0.00486]`**, `dD = -0.01572` (damping attention simultaneously amplifies online load scaling's SFT gain and cuts its Indic KL cost by `19.2%`).
  - `Q - B0` (exploratory low-crossing bracket `(0.66, 1.0, 1)`): **`dL = -0.02190 [-0.02745, -0.01614]`** (`4/4` seeds), **`dK = -0.00609 [-0.00745, -0.00465]`** (`-5.28%` lower Indic KL, `4/4` seeds), `dD = -0.00870`.
  - `O - B0` (un-damped online EMA replication): `dL = -0.24888 [-0.25234, -0.24419]`, `dK = +0.03404 [+0.02997, +0.03919]`.
  - `C - B0` (global-LR-damped `O`): `dL = -0.02376 [-0.02758, -0.01983]`, `dK = +0.00214 [+0.00155, +0.00272]` (fails KL vs `B0`).

## Complete 4-Fresh-Seed x 6-Arm Pareto Table

Natural IID balanced batches (`2` code + `2` math drawn independently with replacement per step via `PCG64(seed)`, `205` code + `404` math train rows, `48` code + `96` math test rows). Drift evaluation uses `256` official held-out Indic passages across 11 scripts (eval-only).

| Arm | `(attn_mu, routed_scale, online)` | Equal-Source `L` | `L_code` | `L_math` | Indic `KL` `K` | Indic Drift `D` | Med Fit (s) | Avg `mean(mu^2)` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Base` | Frozen native DR2 | `9.20071` | `8.16660` | `10.23482` | `0.00000` | `12.14185` | - | - |
| `U` | `(0.69, 1.0, 0)` Attn-damped uniform | `7.14347` | `6.52815` | `7.75878` | `0.08458` | `11.97476` | `34.06` | `1.0000` |
| `B0` | `(1.0, 1.0, 0)` Standard `#2349` Muon | `6.92088` | `6.35901` | `7.48276` | `0.11539` | `12.05578` | `34.18` | `1.0000` |
| `C` | `(0.859424, 0.859424, 1)` Global-LR `O` | `6.89713` | `6.34772` | `7.44654` | `0.11753` | `12.07446` | `34.18` | `0.8276` |
| `Q` | `(0.66, 1.0, 1)` Low-crossing bracket | `6.89899` | `6.32759` | `7.47038` | `0.10930` | `12.04709` | `34.02` | `1.1195` |
| `P` | `(0.69, 1.0, 1)` Primary Attn-Damped `O` | `6.87866` | `6.31216` | `7.44516` | `0.11207` | `12.05648` | `34.00` | `1.1197` |
| `O` | `(1.0, 1.0, 1)` Un-damped online EMA | `6.67201` | `6.15879` | `7.18523` | `0.14943` | `12.15322` | `34.09` | `1.1213` |

### Per-Seed Paired Contrasts (`6711..6714`)

| Seed | `P - B0` `dL` (`code` / `math`) | `P - B0` `dK` | `P - C` `dL` | `P - C` `dK` | `P - U` `dL` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `6711` | `-0.04064` (`-0.04727` / `-0.03400`) | `-0.00396` | `-0.01683` | `-0.00565` | `-0.26318` |
| `6712` | `-0.04319` (`-0.04791` / `-0.03846`) | `-0.00321` | `-0.01928` | `-0.00462` | `-0.26776` |
| `6713` | `-0.03598` (`-0.04103` / `-0.03092`) | `-0.00419` | `-0.01751` | `-0.00666` | `-0.26306` |
| `6714` | `-0.04910` (`-0.05119` / `-0.04702`) | `-0.00193` | `-0.02027` | `-0.00490` | `-0.26524` |

## Lab Rule 6 & Diagnostic Receipts

- **On-Device Lab Rule 6 Gradient-Coverage Parity (`out/run_summary.json` `rule6_grad_coverage`, verified by `verify_s67.py`):** Running forward and backward through the native Dry Run 2 model with the fast path OFF vs ON on the all-active fixture yields identical sorted lists with `416/416` non-zero trainable gradients, `0` `grad is None`, `0` all-zero gradients, and `0` frozen-parameter gradients on both paths. Across all 6 arms (`B0`, `C`, `O`, `P`, `Q`, `U`), OFF vs ON missing and all-zero gradient lists match identically (`0` unexplained entries).
- **Committed Routing Diagnostics (`routing_diagnostic_parts/part_*.txt`, verified byte-identically by `verify_s67.py`):** Records per-fit/step SFT routing counts and all `25` evaluations' `8 x 16` held-out Indic passage routing counts (`256` passages, zero text). Because the raw JSON is `10.74 MB` (above the repository's `5 MB` per-file limit), it is committed losslessly split into three plain-text parts (`<= 3.6 MB` each); concatenating them into `out/routing_diagnostic.json` restores the exact byte-identical file verified by `SHA256SUMS.txt` and `run_summary.json["routing_sha256"]`.

## Scope Limits & Artifact Notes

- Evaluated over `64` natural IID steps on the native Dry Run 2 checkpoint (`8` GQA blocks + `16` routed experts/block) at `wd = 0.0`, `lr_base = 0.001`; advances `P` to opt-in validation only and makes no claim about non-zero weight decay regimes, DeltaNet vs full-attention damping split on hybrid checkpoints, longer horizons, or behavior at the production scale TSAI sets.
- Every 1D parameter (norms, embeddings, routers, `lm_head`) is frozen (`load_muon_s67.py`) to isolate 2D Muon dynamics; because ERA V5's 28 Nov trainer rule routes non-2D parameters to AdamW, this study makes no claim about the hybrid AdamW non-2D trainer path.
- Math rows come from `sft-math-hendrycks-math-train` (`EleutherAI/hendrycks_math` `train` split at `21a5633873b6a120296cce3e2df9d5550074f4a3`; test split and MATH-500 held out), with test rows held back from that train pool. Zero item text, answers, or completions are committed in `out/`.
- `out/` is committed byte-identically from the completed run (`SHA256SUMS.txt` and `run_summary.json` `code_sha256` verified by `verify_s67.py` via independent recomputation from raw `eval_*.json` totals).

## Reproduction & Verification

```bash
cat teams/10-post-training/results/study67_attn_damped_load_muon_dr2/routing_diagnostic_parts/part_*.txt \
  > teams/10-post-training/results/study67_attn_damped_load_muon_dr2/out/routing_diagnostic.json
python teams/10-post-training/results/study67_attn_damped_load_muon_dr2/verify_s67.py \
  teams/10-post-training/results/study67_attn_damped_load_muon_dr2/out
python -m pytest -q teams/10-post-training/results/study67_attn_damped_load_muon_dr2/test_s67.py
```

Expected output: `{"status": "STUDY67_VERIFY_PASS", "fits": 24, "evals": 25, "winner": "P"}` and `26 passed` on `CPU`.
