# Study 18: Hybrid Muon vs AdamW Under Module-Frozen `FullFT_mlp` on Real Dry Run 2 (2 Seeds)

**Date:** 8 Dec 2026
**Scope:** Real Muon-pretrained `dryrun2-1234` checkpoint (`176.4M`, `408` `g5_mlp` matrices: `272` of `768x512` and `136` of `512x768`, `160,432,128` elements; plus `9` `--marker-rows` on AdamW `0.01`, `wd=0.0`), freezing attention, router, router bias, embeddings, and all non-marker head rows. Executed on `one cloud GPU` across `2` training seeds (`1234` and `4242`), `243` optimizer steps per arm (`batch=16`, `max_new=1536`, `32` greedy eval prompts, `15`-slice held-out BPB suite, `0` MBPP training rows).

---

## Decision Summary

1. **Keep `AdamW` (`lr=1e-4`) as the verified real Dry Run 2 `FullFT_mlp` SFT default.** Across both tested seeds (`1234` and `4242`), `AdamW_1e4` closed **`27/32` (`15.6%` rep)** and **`30/32` (`9.4%` rep)** turns with bounded worst-slice BPB regression (`+0.0955` and `+0.0963`, `3/15` slices `> +0.05` at step `243`, `2/15` at step `183`) and compact weight-change norm (`||Delta W||_F = 28.46` and `28.58`). Seed `1234` reproduced Study 16 (`#1623`, [study16_sst_vs_fullft_mlp](../study16_sst_vs_fullft_mlp/README.md)) to six decimal places (`Eval NLL = 5.237050`, `27/32` closed, `Delta BPB = -0.035686`, `max_slice = +0.095533`).
2. **Flag `sft_g5.py`'s default `--muon-lr 6e-3` as unsafe for SFT in this regime.** At `muon_lr=6e-3` (seed `1234`), `Hybrid Muon` closed `32/32` turns (`12.5%` rep) but regressed worst-slice held-out BPB to **`+0.2492`** (`+0.1536` worse than `AdamW_1e4`, `2.61x` higher worst-slice regression, `4/15` slices `> +0.05`), inflated weight-change norm `5.02x` (`142.82` vs `28.46`), regressed Eval NLL (`5.3260` vs `5.2370`), and pushed `eval_margin_to_spread` below the untrained Base model (`-1.2713` vs `-1.2518`).
3. **NLL and overall BPB dissociate sharply from generative turn closure under `Hybrid Muon`.** On both seeds (`1234` and `4242`), the preregistered fallback-selected `muon_lr=2e-3` beat `AdamW_1e4` on teacher-forced step-243 Eval NLL (`5.2304` vs `5.2370` and `5.2419` vs `5.2574`) and overall 15-slice Delta BPB (`-0.0512` vs `-0.0357` and `-0.0356` vs `-0.0309`) with matched worst-slice BPB (`+0.0959` and `+0.0951`), yet closed only **`12/32` (`62.5%` rep)** and **`11/32` (`65.6%` rep)** turns. Selecting an SFT optimizer on teacher-forced NLL and overall BPB alone would have mis-selected `Muon_2e3` on both seeds.
4. **Mechanistic geometry (`26.8x` stable-rank gap) and idle-expert skips.** Across both seeds, `Hybrid Muon` updates showed `26.8x` higher mean matrix stable rank (`103.52` and `104.02` vs `3.87` and `3.88` for AdamW) and nearly `2x` higher Shannon effective rank (`400.56` and `400.34` vs `219.04` and `219.32`), while top-90% spectral energy fraction (`spectral_r90_leak`) stayed tightly clustered (`0.959` AdamW vs `0.964-0.966` Muon). This is consistent with Newton-Schulz orthogonalization spreading update energy isotropically across many singular directions (requiring large total Frobenius norm before dominant-direction alignment suffices for turn closure). Separately, `skip_zero_grad=True` skipped **`855` to `1,083`** all-zero expert gradient tensors per 243-step Muon run, confirming active idle-expert protection on real Dry Run 2 batches.

---

## Experimental Setup & Pinned Inputs

- **Checkpoint & splits:** Real Muon-pretrained `dryrun2-1234` (`a4_train.jsonl`: `3,903` rows, SHA-256 `c39626735fe7c25f28821a6252e65df394201396d713460f781e4685f0e9b3e5`; `dev.jsonl`: `147` rows / `168,892` supervised targets, SHA-256 `29f69de4c467c27a80126b373c9820c6d7d40210225efe932a0406f7c7888538`; held-out `15`-slice BPB suite: `1,059` documents / `549,042` tokens / `1,125` windows of `2048`).
- **Trainer & optimizer pins:** `teams/10-post-training/capstone/sft_g5.py` (SHA-256 `70d931fa9e9844d06f630e863e20cfc6326929daf10e42e0ceac810a7ae9604b`) and `teams/10-post-training/capstone/hybrid_optim.py` (SHA-256 `8d71ac002752cb41f57cf9feb040c7711f2fb069a25d97d167e2d1cd8440590f`), with `skip_zero_grad=True`, `momentum=0.95`, `nesterov=True`, `ns_steps=5`, `wd=0.0`.
- **Single-variable parameter control:** Every arm trains the exact same `408` `g5_mlp` 2D matrices (`160,432,128` elements) plus `9` `--marker-rows` on AdamW (`marker_lr=0.01`). Frozen-parameter SHA-256, router weight checksum, router bias checksum, and optimizer routing passed before and after every arm.
- **Phase 2 deterministic selector:** After Phase 1 (seed `1234`, `muon_lr` in `{1e-3, 2e-3, 6e-3}`), the runner automatically selects the Muon LR for fresh seed `4242` by filtering to finite arms with `closed >= 24/32` and `eval_nll <= 5.2705` (DT reference) and picking lowest `max_slice`, falling back to lowest finite step-243 `eval_nll` if none pass both gates. Zero Muon arms passed both gates (`Muon_1e3`: `0/32`, `Muon_2e3`: `12/32`, `Muon_6e3`: NLL `5.3260 > 5.2705`), so fallback selected `muon_lr=2e-3`.
- **Motivation & external context:** Connected to Study 16 (`#1623`) and [arXiv:2611.03633](https://arxiv.org/abs/2611.03633) (margin-to-spread diagnostic computed over all `168,892` supervised dev targets).

---

## Results: Equal Update Budget (Step 243, 2 Seeds)

| Arm | Seed | Optimizer (MLP LR) | Eval NLL | Closed / 32 | Rep Rate | Mean Gen Tok | Overall Delta BPB | Worst-Slice Delta BPB | Slices > +0.05 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `Base` (step 0) | - | - | 5.732080 | 0 | 100.0% | 1527.25 | +0.000000 | +0.000000 | 0 |
| `AdamW_1e4_s1234` | 1234 | AdamW (`1e-4`) | 5.237050 | **27** | 15.6% | 272.22 | -0.035686 | +0.095533 | 3 |
| `Muon_1e3_s1234` | 1234 | Hybrid Muon (`1e-3`) | 5.332535 | 0 | 100.0% | 1527.25 | -0.047865 | +0.050190 | 1 |
| `Muon_2e3_s1234` | 1234 | Hybrid Muon (`2e-3`) | **5.230419** | 12 | 62.5% | 971.69 | **-0.051177** | +0.095906 | 3 |
| `Muon_6e3_s1234` | 1234 | Hybrid Muon (`6e-3`, default) | 5.325987 | 32 | 12.5% | 71.44 | -0.010560 | **+0.249157** | 4 |
| `AdamW_1e4_s4242` | 4242 | AdamW (`1e-4`) | 5.257417 | **30** | **9.4%** | 127.72 | -0.030854 | +0.096318 | 3 |
| `Muon_best_s4242` | 4242 | Hybrid Muon (`2e-3`) | **5.241935** | 11 | 65.6% | 1015.06 | **-0.035650** | +0.095091 | 3 |

---

## Results: First Observed Matched-Proficiency Crossings (Checkpoints `61, 122, 183, 243`)

All arms that reached either Eval NLL target first crossed at step `183`:

| Arm | Target `Eval NLL <= 5.2705` (DT ref) | Target `Eval NLL <= 5.2400` (Study 16 ref) |
|---|---|---|
| `AdamW_1e4_s1234` | Step `183`: NLL `5.2290`, `27/32` closed, Delta BPB `-0.0338`, max slice `+0.0905` (`2` slices `> +0.05`) | Step `183` (same checkpoint) |
| `Muon_1e3_s1234` | Unreached | Unreached |
| `Muon_2e3_s1234` | Step `183`: NLL `5.2359`, `6/32` closed, Delta BPB `-0.0514`, max slice `+0.0908` (`2` slices `> +0.05`) | Step `183` (same checkpoint) |
| `Muon_6e3_s1234` | Unreached | Unreached |
| `AdamW_1e4_s4242` | Step `183`: NLL `5.2646`, `28/32` closed, Delta BPB `-0.0259`, max slice `+0.0949` (`2` slices `> +0.05`) | Unreached |
| `Muon_best_s4242` | Step `183`: NLL `5.2551`, `8/32` closed, Delta BPB `-0.0337`, max slice `+0.0927` (`2` slices `> +0.05`) | Unreached |

At matched Eval NLL proficiency (step `183`), `AdamW_1e4` and `Muon_2e3` had virtually identical worst-slice BPB (`+0.0905` vs `+0.0908` on seed `1234`; `+0.0949` vs `+0.0927` on seed `4242`, both `2/15` slices `> +0.05`), while `AdamW_1e4` closed `27/32` and `28/32` turns compared with `6/32` and `8/32` for `Muon_2e3`.

---

## Mechanistic Geometry, Logit Margin & Optimizer Telemetry (Step 243)

Weight-change size (`||Delta W||_F`) and spectral rank diagnostics are reported separately from task quality metrics:

| Arm | `||Delta W||_F` | `r90` Energy Frac | Stable Rank (`mean`) | Effective Rank (`mean`) | Margin / Spread (`arXiv:2611.03633`) | Train Loop (s) | Optim (s) | Optim Share | Zero-Grad Skips |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Base` (step 0) | 0.000 | 0.000000 | 0.00 | 0.00 | -1.251828 | 0.00 | 0.00 | 0.0% | 0 |
| `AdamW_1e4_s1234` | 28.462 | 0.959051 | 3.87 | 219.04 | -1.198910 | 67.95 | 1.59 | 2.3% | 0 |
| `AdamW_1e4_s4242` | 28.578 | 0.958991 | 3.88 | 219.32 | -1.213089 | 67.04 | 1.58 | 2.4% | 0 |
| `Muon_1e3_s1234` | 27.211 | 0.965914 | 91.07 | 365.96 | -1.211934 | 70.39 | 5.02 | 7.1% | 1,083 |
| `Muon_2e3_s1234` | 51.408 | 0.965235 | 103.52 | 400.56 | -1.197847 | 70.61 | 5.04 | 7.1% | 942 |
| `Muon_best_s4242` | 51.482 | 0.965247 | 104.02 | 400.34 | -1.201405 | 70.65 | 5.21 | 7.4% | 912 |
| `Muon_6e3_s1234` | 142.819 | 0.964239 | 126.44 | 428.88 | -1.271253 | 69.75 | 5.03 | 7.2% | 855 |

- The shared FP64 base spectral cache achieved max Gram orthogonality error `3.33e-15` in `23.77 s` on `one cloud GPU`.
- Isolated synchronized optimizer-step benchmark on the exact `408` FP32 MLP shapes (`3` steps per path, bit-exact weights and momentum, `228` injected zero-grad skips): native Muon median `31.67 ms` vs tracked Muon guard median `15.63 ms` (recorded in `out/summary.json`).

---

## Transfer Limits

- Evaluated on real `dryrun2-1234` (`176.4M`, `408` MLP matrices, `243` steps, `2` seeds, `0` MBPP rows). Does not measure intermediate Muon LRs between `2e-3` and `6e-3`, non-zero weight decay, alternative LR schedules, or production-scale width and vocabulary.
- Results directly govern the `176.4M` Dry Run 2 SFT recipe and provide a concrete safety check against inheriting pretraining `--muon-lr 6e-3` into SFT without recalibration.

---

## Independent Verification (CPU)

```bash
(cd teams/10-post-training/results/study18_muon_vs_adamw_fullft_mlp && shasum -a 256 -c SHA256SUMS.txt)
python3 teams/10-post-training/results/study18_muon_vs_adamw_fullft_mlp/verify_study18.py
```

Artifacts in `out/` contain aggregate JSON metrics and SHA-256 digests only (no `generations.jsonl`, no weights, no raw dataset rows).
