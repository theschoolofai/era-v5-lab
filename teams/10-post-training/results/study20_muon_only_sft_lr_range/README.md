# Muon-Only SFT `--muon-lr` Safe Range, Weight Decay, and Soft Newton-Schulz Ablation on Real Dry Run 2

**Date:** 8 Dec 2026
**Scope (this regime only):** Real Muon-pretrained `dryrun2-1234` checkpoint (`176.4M`, `408` `g5_mlp` 2D matrices: `272` of `768x512` and `136` of `512x768`, `160,432,128` elements on `Muon` with `skip_zero_grad=True`, `momentum=0.95`, `nesterov=True`; plus `9` `--marker-rows` at `marker_lr=0.01`, `wd=0.0`), freezing attention, router, router bias, embeddings, and all non-marker head rows. Executed on `one cloud GPU`, `243` optimizer steps per arm (`batch=16`, `max_new=1536`, `32` greedy generations per arm, `15`-slice held-out BPB suite, `0` MBPP training rows), `2` training seeds (`1234` and `4242`) for `2e-3` and `3e-3` and `1` training seed (`1234`) for `1e-3`, `4e-3`, `4e-3+wd0.1`, `6e-3`, and `3e-3+ns1`.

> **Regime scope:** Every finding below holds for **this regime only** (`dryrun2-1234`, up to `2` seeds, `32` greedy generations per arm, `243` steps). It does not establish safe `--muon-lr` values at the production scale TSAI sets.

---

## Muon-Only Findings Summary (Replacing `#1683` Under the V5 Muon-Only Rule)

1. **Safe `--muon-lr` operating band in `sft_g5.py` for this regime: `3e-3` to `4e-3` (below the current `6e-3` default).**
   - Below `3e-3`: `1e-3` (`0/32` closed) and `2e-3` (`12/32` on seed `1234`, `11/32` on seed `4242`) under-close even though `2e-3` reaches low teacher-forced Eval NLL (`5.2304` and `5.2419`).
   - At `3e-3` (`2` seeds): achieves the lowest Eval NLL across the five-point LR sweep (`5.2279` on seed `1234`, `5.2200` at step `183`; `5.2437` on seed `4242`), cuts worst-slice BPB regression by `-0.1119` relative to default `6e-3` (`+0.1372` / `+0.1348` vs `+0.2492`), and closes `26/32` turns on seed `1234` and `19/32` (`21/32` at step `183`) on seed `4242`.
   - At `4e-3` (seed `1234`): reaches `29/32` closed turns (`21.9%` rep) at `+0.1771` worst-slice BPB (`-0.0720` below default `6e-3`).
   - At `6e-3` (`sft_g5.py` current default, seed `1234` only): closes `32/32` turns (`12.5%` rep) but degrades Eval NLL (`5.3260`), degrades `eval_margin_to_spread` below Base (`-1.2713` vs `-1.2518`), inflates weight-change norm to `142.82`, and spikes worst-slice BPB to `+0.2492`.
   - **Forgetting threshold disclosure:** Every turn-closing Muon arm (`2e-3` through `6e-3`) exceeds the `0.05` bpb per-slice limit in `sft/tests/forgetting.py` on `3` to `4` of `15` slices (`math`, `te`, `en`, `sci`), though `3e-3` to `4e-3` reduces worst-slice regression sharply compared with `6e-3`.
2. **Zero-extra-memory Muon weight decay (`wd=0.1` via `hybrid_optim.py`) improved `4e-3` on every measured metric (seed `1234`).** Applying decoupled multiplicative weight decay `0.1` to the `408` Muon matrices only (`marker_param` kept at `wd=0.0`, zero extra optimizer state tensors) improved `4e-3` at step `243` on Eval NLL (`5.2386` vs `5.2526`; `5.2217` at step `183`), repetition (`15.6%` vs `21.9%`), overall Delta BPB (`-0.0426` vs `-0.0314`), and worst-slice BPB (`+0.1652` vs `+0.1771`; `+0.1562` at step `183`), while matching `29/32` closed turns (`25/32` vs `22/32` already at step `122`).
3. **Soft Newton-Schulz (`ns_steps=1` at `3e-3`, seed `1234`) lowered update stable rank `26.8x` (`113.55 -> 4.23`) but under-stepped without LR rescaling.** At fixed `muon_lr=3e-3`, reducing Newton-Schulz iterations from `5` to `1` cut weight-change norm `5.2x` (`14.24` vs `74.52`), leaving the model under-trained (`5.3141` Eval NLL, `1/32` closed). It is not a drop-in at `lr=3e-3`.
4. **Idle-expert guard active across all 9 Muon runs:** `skip_zero_grad=True` skipped `819` to `1,083` all-zero expert gradient tensors per `243`-step run, confirming active idle-expert protection on real Dry Run 2 batches.

---

## Experimental Setup & Pinned Inputs

- **Model checkpoint & tokenizer pins (`dryrun2-1234`):**
  - `checkpoint.pt`: SHA-256 `03378a4e11c21182e474cae5332f744dd6b7acf7ba2615f1f8e4ce8c455f93ac`
  - `manifest.json`: SHA-256 `b9a9baa4b648add6bfdb1b294e52004abd2dd5f3fae8bd3247b66df9cd964124`
  - `summary.json`: SHA-256 `be354857da34af3566e2080b007a65cbddce7e01b692e610bf332ab4aeae08a0`
  - `tokenizer_p1536.json`: SHA-256 `e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b`
  - Combined input archive: `input_archive_sha256` `514f931f233ed08c5cf80cc69bdffa0c51d0685a0a343c90ca571df6c965f2f8`
- **Data & held-out pins (`0` MBPP rows):**
  - `a4_train.jsonl` (`3,903` rows): SHA-256 `c39626735fe7c25f28821a6252e65df394201396d713460f781e4685f0e9b3e5`
  - `dev.jsonl` (`147` rows / `168,892` supervised targets): SHA-256 `29f69de4c467c27a80126b373c9820c6d7d40210225efe932a0406f7c7888538`
  - `heldout_v1.jsonl` (`1,059` documents / `549,042` tokens / `1,125` windows of `2048`): SHA-256 `21c6e4b2df8dae9d69e254f4a00fc934d2a3c70f0675065a03724299d94312bb`
  - `heldout_v1_sources.jsonl`: SHA-256 `95585a25bdccb077130432d49b6427c5ff5f756d5b43b9c7033803326f65e0d6`
- **Trainer, optimizer & runner pins:**
  - `teams/10-post-training/capstone/sft_g5.py`: SHA-256 `70d931fa9e9844d06f630e863e20cfc6326929daf10e42e0ceac810a7ae9604b`
  - `teams/10-post-training/capstone/hybrid_optim.py`: SHA-256 `8d71ac002752cb41f57cf9feb040c7711f2fb069a25d97d167e2d1cd8440590f`
  - Per-arm configuration, deterministic Phase 2 selector, and exact `sft_g5.py` command builder: [`run_muon_sft_range.py`](run_muon_sft_range.py).
  - Independent checksum, invariant, matched-proficiency, and selector verifier: [`verify_muon_sft_range.py`](verify_muon_sft_range.py).
- **Frozen & routing checks:** Before and after every arm, frozen-parameter SHA-256 (`858edf1f...`), router weight checksum (`5c4704b2...`), all `8` router-bias buffers (`1eca1976...`), and optimizer routing (`408` Muon matrices / `160,432,128` elements, `skip_zero_grad=True`, `9` marker rows at `marker_lr=0.01`, `wd=0.0`) passed identically across all `9` runs.

---

## Results: Equal Update Budget (Step `243`, All 9 Muon-Only Arms)

| Arm | Seed | `muon_lr` | `wd` | `ns` | Eval NLL | Closed / 32 | Rep Rate | Mean Gen Tok | Overall Delta BPB | Worst-Slice Delta BPB | Slices > +0.05 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Base` (step 0) | - | - | - | - | 5.732080 | 0 | 100.0% | 1527.25 | +0.000000 | +0.000000 | 0 |
| `Muon_1e3_s1234` | 1234 | `1e-3` | `0.0` | 5 | 5.332535 | 0 | 100.0% | 1527.25 | -0.047865 | +0.050190 | 1 |
| `Muon_2e3_s1234` | 1234 | `2e-3` | `0.0` | 5 | 5.230419 | 12 | 62.5% | 971.69 | -0.051177 | +0.095906 | 3 |
| `Muon_2e3_s4242` | 4242 | `2e-3` | `0.0` | 5 | 5.241935 | 11 | 65.6% | 1015.06 | -0.035650 | +0.095091 | 3 |
| `Muon_3e3_s1234` | 1234 | `3e-3` | `0.0` | 5 | 5.227929 | 26 | 37.5% | 345.22 | -0.042807 | +0.137242 | 4 |
| `Muon_winner_s4242` | 4242 | `3e-3` | `0.0` | 5 | 5.243735 | 19 | 46.9% | 678.91 | -0.023296 | +0.134770 | 4 |
| `Muon_4e3_s1234` | 1234 | `4e-3` | `0.0` | 5 | 5.252551 | 29 | 21.9% | 219.41 | -0.031407 | +0.177141 | 4 |
| `Muon_4e3_wd01_s1234` | 1234 | `4e-3` | `0.1` | 5 | 5.238631 | 29 | 15.6% | 204.62 | -0.042557 | +0.165158 | 4 |
| `Muon_6e3_s1234` (default) | 1234 | `6e-3` | `0.0` | 5 | 5.325987 | 32 | 12.5% | 71.44 | -0.010560 | +0.249157 | 4 |
| `Muon_3e3_ns1_s1234` | 1234 | `3e-3` | `0.0` | 1 | 5.314071 | 1 | 100.0% | 1482.16 | -0.014366 | +0.069011 | 2 |

---

## Results: First Observed Matched-Proficiency Crossings (Checkpoints `61, 122, 183, 243`)

All arms that reached either Eval NLL target first crossed at step `183`:

| Arm | Target `Eval NLL <= 5.2705` (DT ref) | Target `Eval NLL <= 5.2400` |
|---|---|---|
| `Muon_1e3_s1234` | Unreached | Unreached |
| `Muon_2e3_s1234` | Step `183`: NLL `5.2359`, `6/32` closed, Delta BPB `-0.0514`, max slice `+0.0908` (`2` slices `> +0.05`) | Step `183` (same checkpoint) |
| `Muon_2e3_s4242` | Step `183`: NLL `5.2551`, `8/32` closed, Delta BPB `-0.0337`, max slice `+0.0927` (`2` slices `> +0.05`) | Unreached |
| `Muon_3e3_s1234` | Step `183`: NLL `5.2200`, `25/32` closed, Delta BPB `-0.0442`, max slice `+0.1291` (`4` slices `> +0.05`) | Step `183` (same checkpoint) |
| `Muon_winner_s4242` (`3e-3`) | Step `183`: NLL `5.2520`, `21/32` closed, Delta BPB `-0.0206`, max slice `+0.1319` (`4` slices `> +0.05`) | Unreached |
| `Muon_4e3_s1234` | Step `183`: NLL `5.2370`, `27/32` closed, Delta BPB `-0.0317`, max slice `+0.1669` (`4` slices `> +0.05`) | Step `183` (same checkpoint) |
| `Muon_4e3_wd01_s1234` | Step `183`: NLL `5.2217`, `27/32` closed, Delta BPB `-0.0423`, max slice `+0.1562` (`4` slices `> +0.05`) | Step `183` (same checkpoint) |
| `Muon_6e3_s1234` | Unreached | Unreached |
| `Muon_3e3_ns1_s1234` | Unreached | Unreached |

---

## Weight-Change Norm, Update Rank & Native Training-Loop Telemetry (Step `243`)

Weight-change size (`||Delta W||_F`) and spectral rank diagnostics are reported separately from task quality metrics:

| Arm | `\|\|Delta W\|\|_F` | `r90` Energy Frac | Stable Rank (`mean`) | Effective Rank (`mean`) | Margin / Spread | Train Loop (s) | Optim (s) | Zero-Grad Skips |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Base` (step 0) | 0.000 | 0.000000 | 0.00 | 0.00 | -1.251828 | 0.00 | 0.00 | 0 |
| `Muon_1e3_s1234` | 27.211 | 0.965914 | 91.07 | 365.96 | -1.211934 | 70.39 | 5.02 | 1,083 |
| `Muon_2e3_s1234` | 51.408 | 0.965235 | 103.52 | 400.56 | -1.197847 | 70.61 | 5.04 | 942 |
| `Muon_2e3_s4242` | 51.482 | 0.965247 | 104.02 | 400.34 | -1.201405 | 70.65 | 5.21 | 912 |
| `Muon_3e3_s1234` | 74.520 | 0.964799 | 113.55 | 415.95 | -1.204108 | 75.52 | 8.92 | 894 |
| `Muon_winner_s4242` (`3e-3`) | 74.672 | 0.964787 | 114.07 | 415.63 | -1.209033 | 77.04 | 9.06 | 864 |
| `Muon_4e3_s1234` | 97.272 | 0.964518 | 119.64 | 423.16 | -1.216996 | 74.52 | 8.87 | 852 |
| `Muon_4e3_wd01_s1234` | 99.394 | 0.967015 | 122.88 | 435.26 | -1.215332 | 77.04 | 9.31 | 819 |
| `Muon_6e3_s1234` | 142.819 | 0.964239 | 126.44 | 428.88 | -1.271253 | 69.75 | 5.03 | 855 |
| `Muon_3e3_ns1_s1234` | 14.244 | 0.964769 | 4.23 | 109.42 | -1.224855 | 74.89 | 6.90 | 1,053 |

Note: `Muon_{1e3,2e3,6e3}` and `Muon_2e3_s4242` were recorded in the first sweep (`optim_s ~ 5.0-5.2 s`); the five follow-up arms (`Muon_{3e3,4e3,4e3_wd01,3e3_ns1}` and `Muon_winner_s4242`) used the native `hybrid_optim.py` timed path (`optim_s ~ 8.9-9.3 s` for `ns=5`, `6.90 s` for `ns=1`). This PR makes no speedup claim on `capstone/hybrid_optim.py`.

---

## Independent Verification & Arm Reproduction Commands (CPU)

```bash
(cd teams/10-post-training/results/study20_muon_only_sft_lr_range && shasum -a 256 -c SHA256SUMS.txt)
python3 teams/10-post-training/results/study20_muon_only_sft_lr_range/verify_muon_sft_range.py
python3 teams/10-post-training/results/study20_muon_only_sft_lr_range/run_muon_sft_range.py --replay-selector --print-commands
```

Artifacts in `out/` contain aggregate JSON metrics and SHA-256 digests only (no `generations.jsonl`, no weights, no raw dataset rows).
