# Study 60: Submodule Data-Clocked RC-Muon vs Static Controls Under Zero-Master BF16 Stochastic Rounding on Native Dry Run 2

Evaluates whether submodule data-clocked Muon (`C_clock`: dynamic `beta_1^{d}` with `mu = 1`; `C_rc`: dynamic `beta_1^{d}` with `mu = sqrt(d)`) earns an opt-in path in `capstone/hybrid_optim.py` over standard ERA V5 zero-master `BF16_SR` Muon (`B0`, PR `#2349`), active-step mean-matched static replays (`B1`: `(mean(d), mean(sqrt(d)))` matched to `C_rc`; `B2`: `(mean(d), 1)` matched to `C_clock`), and a dynamic LR-only control (`C_lr_only`: `(1, sqrt(d))`).

All runs use the native Dry Run 2 checkpoint (`checkpoint_sha256 = 010db1b2640783941b05033d5e4b599c14ce4ddaefc2299c821f1d0f58b226d1`, `tokenizer_sha256 = e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b`), training all `416` 2D matrices (`32` GQA attention + `384` routed MoE) with 100% Muon-only zero-master `BF16_SR` (`lr = 1e-3`, `wd = 0.0`, `dropout = 0.0`, zero AdamW, zero row-RMS, zero persistence) while freezing all shared experts, routers, norms, embeddings, LM head, and buffers (`frozen_sha256 = 855773c7bd92ed87cb2bda6fc30c0e25f65e2f26b60dd76f16577d7ede45e189`, verified unchanged on all `24/24` fits).

## Executive Verdict: Retain `B0` (`promote = False`, `winner = B0`)

- **All `24/24` fits (`6` arms x `4` seeds `6011..6014`, `64` steps/fit) and `25/25` evaluations completed cleanly on `one cloud GPU` (`1057.8 s` total runner wall time, `0` nonfinites, `0` frozen hash changes, all `8/8` static replay sum-vector audits `<= 0.26%` relative L1 vs `1.0%` veto).**
- **Do NOT promote dynamic `C_clock` (`10/19` gates) or `C_rc` (`12/24` gates) under ERA V5's `wd = 0`, frozen-router, zero-master `BF16_SR` regime. Retain `B0` (`#2349`).**
- **Primary paired bootstrap (`PCG64(60)`, `20,000` replicates, equal-source test token NLL `L = 0.5 * L_code + 0.5 * L_math`, held-out Indic drift NLL `D`, full-vocab `KL(Base || arm)` `K`):**
  - `C_rc - B0`: `dL = -0.11563 [-0.14768, -0.07651]` (`4/4`), `dD = +0.09530 [+0.08837, +0.10208]`, `dK = +0.01068 [+0.00876, +0.01263]` (`0/4` lower `K`)
  - `C_clock - B0`: `dL = -0.08319 [-0.11270, -0.04756]` (`4/4`), `dD = +0.07667 [+0.06876, +0.08430]`, `dK = +0.01064 [+0.00883, +0.01249]` (`0/4` lower `K`)
  - `C_rc - B1` (active-matched static control): `dL = -0.07313 [-0.10570, -0.03338]` (`4/4`), `dK = +0.01700 [+0.01510, +0.01896]` (`0/4`)
  - `C_rc - C_lr_only` (pure `beta_1^d` holding `sqrt(d)`): `dL = -0.04971 [-0.08042, -0.01218]` (`4/4`), `dK = +0.00000 [-0.00150, +0.00153]`
  - `C_rc - C_clock` (pure `sqrt(d)` holding `beta_1^d`): `dL = -0.03244 [-0.03737, -0.02714]` (`4/4`), `dK = +0.00005 [-0.00033, +0.00042]`
  - **`B1 - B0` (static per-expert `(mean(d), mean(sqrt(d)))`):** `dL = -0.04250 [-0.04709, -0.03802]` (`4/4` better on both `code` and `math`) AND **`dK = -0.00632 [-0.00665, -0.00600]` (`4/4` lower KL drift than `B0`)**
  - Overhead: `C_clock` `0.997x` and `C_rc` `0.997x` median fit time vs `B0` (`+0.039 GiB` max allocated memory diff).

## Complete 4-Seed x 6-Arm Results

Adaptation data: provenance-cleared, prompt-deduplicated dual-source SFT (`<= 256` tokens, alternating every 4 steps across length quartiles with `1, 2, 4, 8` draws: `188.0x` label swing, `7.73%` idle experts, `13.29%` burst `> 2x`, `median CV = 1.0286`; `205` code + `404` math train rows; `48` code + `96` math test rows). Drift data: `256` official Indic held-out passages (`62,123` tokens across 11 scripts, never trained on).

| Arm | `(q, mu)` Rule | Equal-Source `L` | `L_code` | `L_math` | Indic Drift `D` | Indic `KL` `K` | Median Fit (s) | Peak Alloc (GiB) | Route Chg (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Base` | Frozen checkpoint | `9.19996` | `8.16674` | `10.23317` | `12.14190` | `0.00000` | - | - | `0.0%` |
| `B0` | `(1, 1)` Standard `#2349` Muon | `7.03733` | `6.43984` | `7.63481` | `12.05187` | `0.11803` | `33.4` | `6.04` | `26.4%` |
| `B2` | `(mean(d), 1)` Static log-beta | `7.04454` | `6.44573` | `7.64336` | `12.06419` | `0.10889` | `33.2` | `6.04` | `26.2%` |
| `B1` | `(mean(d), mean(sqrt(d)))` Static matched | `6.99483` | `6.41428` | `7.57538` | `12.09694` | `0.11171` | `33.4` | `6.04` | `25.7%` |
| `C_lr_only` | `(1, sqrt(d))` Dynamic LR only | `6.97140` | `6.37887` | `7.56393` | `12.09745` | `0.12871` | `33.2` | `6.02` | `26.0%` |
| `C_clock` | `(d, 1)` Dynamic beta clock | `6.95413` | `6.19562` | `7.71265` | `12.12853` | `0.12866` | `33.3` | `6.06` | `27.2%` |
| `C_rc` | `(d, sqrt(d))` Canonical RC-Muon | `6.92170` | `6.15701` | `7.68639` | `12.14717` | `0.12871` | `33.3` | `6.06` | `26.6%` |

## Key Mechanistic Findings

1. **Domain-Length Momentum Hijacking:** Under multi-domain variable-length SFT (`code` long vs `math` short), dynamic `beta_1^{d}` updates EMA momentum aggressively on long-sequence steps (`a = 1 - 0.95^d`) and flushes short-sequence history during long bursts. As a result, `C_clock` and `C_rc` gain `-0.244` to `-0.283 nats` on `code` while degrading `math` by `+0.052` to `+0.078 nats` vs `B0`.
2. **Retention Reversal at `wd = 0`:** Without decoupled per-token weight decay, all three dynamic arms (`C_clock`, `C_rc`, `C_lr_only`) increase held-out Indic KL drift `K` by `+0.0106..+0.0107 nats` (`+9.0%`) vs `B0`. By contrast, static active-step mean-matched `B1` avoids cross-domain hijacking, improves both `code` (`-0.0256`) and `math` (`-0.0594`), and lowers `K` by `-0.00632 nats` (`-5.4%`, `4/4` seeds) by damping low-traffic experts.
3. **Fused Single-Pass Triton `Philox4x32-10 + #2349 BF16_SR`:** Replacing eager batched `int64` Philox with `_philox_sr_bf16_kernel` in `rc_muon_s60.py` cut end-to-end fit time `6.72x` (`219.1 s -> 32.6 s`) and peak reserved memory `-8.36 GiB` (`14.86 GiB -> 6.50 GiB`) on `one cloud GPU` with bit-exact GPU/CPU parity (`0` differing words across `6 x 65536 + 2 x 8 x 64 x 64` fixtures). Per Lab rule 6, the kernel runs strictly inside `optimizer.step()` after `loss.backward()`, so the gradient-coverage lists with the fast path on and off are identical (`416/416` trainable 2D matrices).

## Scope Limits & Artifact Notes

- Evaluated over `64` steps on the native Dry Run 2 checkpoint (`8` GQA blocks + `16` routed experts/block) at `wd = 0.0`, `lr = 1e-3`; makes no claim about non-zero weight decay regimes, longer horizons, or behavior at the production scale TSAI sets.
- Every 1D parameter (norms, embeddings, routers, LM head) is frozen (`rc_muon_s60.py`) to isolate 2D Muon dynamics; because ERA V5's 28 Nov trainer rule routes non-2D parameters to AdamW, this study makes no claim about the hybrid AdamW non-2D trainer path.
- Math rows come from `sft-math-hendrycks-math-train` (`EleutherAI/hendrycks_math` `train` split at `21a5633873b6a120296cce3e2df9d5550074f4a3`; test split and MATH-500 held out), with evaluation rows held back from that train pool.
- `out/` is committed byte-identically from the exact committed runner files (`SHA256SUMS.txt` and `run_summary.json` `code_sha256` verified by `verify_s60.py`).

## Reproduction & Verification

```bash
python -m pytest -q teams/10-post-training/results/study60_rc_muon_dr2/test_s60.py
python teams/10-post-training/results/study60_rc_muon_dr2/verify_s60.py \
  teams/10-post-training/results/study60_rc_muon_dr2/out
```

Expected output: `3 passed` and `STUDY60_VERIFY_PASS files=50 fits=24/24 evals=25/25 promote=False winner=B0`.
