# Lab 5 1(c): KAS v2 head on the 1(b) pin, fused vs chunked loss at batch 1 and 2

The four loss/head arms run on the 1(b) pin's model and runner (`models/v4_kas.py`, `jobs/run_v4_baseline_1b.py`, `configs/v4_baseline_1b.yaml` unchanged, sha256 `d3e97dc2…`). Each arm changes one thing from the one before:

| Arm | `model.ce_impl` | What changes | KAS dropout masks per step |
|---|---|---|---|
| A | `chunked` | the 1(b) pin: `KASHead` in 8 checkpointed position chunks, NTP + 0.3 × MTP | 16 (one per head call) |
| A1 | `chunked_one_mask` | as A, but one mask per step, drawn once and passed to every head call (`KASHead.forward(hidden, keep)`) | 1 |
| B | `fold_chunked` | fold the head once per forward into `W` [V, d] + `b` [V] (Team 4's #1069, `models/kas_fold.py`), the same chunked CE on `h Wᵀ + b`; NTP and MTP share the fold | 1 |
| C | `fold_fused` | as B, with `linear_cross_entropy_fused` (the cached-gradient linear CE) instead of the chunked CE | 1 |

In training, A1, B and C draw the same mask from the same RNG state and give the same loss and gradients (`correctness/test_kas_fold.py`), so A → A1 measures the mask count alone.

## Setup

- RTX 5070 Ti 16 GB, power limit 300 W (the card's default); torch 2.14.1+cu130, triton 3.8.0, flash-linear-attention at V4's pin `d792da6`, V4 `Model1B` @ `2c18402e`.
- The 1(b) pin's shape: hidden 1024, 8 layers (DDDGDDDG), 4 mHC streams, MTP on, T = 2048, synthetic ids (the same batch every step), batch 2 (the pin) and batch 1.
- Median of 30 steps after 5 warm-up steps, every step synchronised. Seeds 1234 and 4321.
- All 16 runs at commit `73ba0c4e` on a clean tree (`git_sha`, `git_dirty: false` in each JSON), one process per run, run back to back on 30 Nov 2026, 23:47–23:56 IST.

```
cd teams/06-performance
for B in 2 1; do for S in 1234 4321; do for A in chunked chunked_one_mask fold_chunked fold_fused; do
  PYTHONPATH=. python jobs/run_v4_baseline_1b.py --seed $S model.ce_impl=$A data.batch=$B --out results/v4_1c/${A}_b${B}_s${S}.json
done; done; done
```

## Results (mean of the two seeds)

Batch 2 (4,096 scored tokens per step):

| Arm | Step ms | Seed spread ms | Scored tokens/s | vs A | Peak GiB | Head fwd ms | Head bwd ms | Head share of step |
|---|---|---|---|---|---|---|---|---|
| A, pin | 611.1 | 1.5 | 6,702 | 1.00× | 6.75 | 149.2 | 343.6 | 0.79 |
| A1, one mask | 615.6 | 0.0 | 6,653 | 0.99× | 6.75 | 147.2 | 345.2 | 0.79 |
| B, fold + chunked CE | 578.9 | 10.1 | 7,076 | 1.06× | 7.72 | 115.7 | 340.7 | 0.78 |
| C, fold + fused CE | 503.1 | 4.5 | **8,142** | **1.21×** | 8.02 | 351.5 | 24.4 | 0.74 |

Batch 1 (2,048 scored tokens per step):

| Arm | Step ms | Seed spread ms | Scored tokens/s | vs A | Peak GiB | Head fwd ms | Head bwd ms | Head share of step |
|---|---|---|---|---|---|---|---|---|
| A, pin | 321.3 | 2.0 | 6,374 | 1.00× | 4.84 | 70.6 | 180.0 | 0.78 |
| A1, one mask | 320.6 | 1.1 | 6,388 | 1.00× | 4.84 | 71.1 | 180.2 | 0.78 |
| B, fold + chunked CE | 317.1 | 1.9 | 6,458 | 1.01× | 6.33 | 57.2 | 191.8 | 0.78 |
| C, fold + fused CE | 287.1 | 0.1 | **7,133** | **1.12×** | 6.48 | 192.6 | 24.0 | 0.75 |

The fold itself takes 7.6 ms of forward in the step (B and C), and 28.8 ms forward + backward when timed alone.

- **Only the fused CE gives a real speed-up:** 1.21× at batch 2, 1.12× at batch 1. Folding alone (B) gives 1.06× and 1.01×.
- **The mask count does not matter for speed** (A1 vs A). It is kept because the fold needs one mask per step anyway.
- **C moves the head's gradient work into the forward:** the cached-gradient CE computes dW and dh while it computes the loss, so its head forward is 352 ms and its head backward 24 ms. Head forward + backward goes from 493 ms (A) to 376 ms (C) at batch 2.
- **The fold costs memory:** +1.27 GiB at batch 2 and +1.64 GiB at batch 1 (C vs A), for the [V, d] `W_fold`, its gradient and the CE's cached-gradient buffer. This is TSAI's open memory item for the fold path.
- **The head is still 74–79% of the step in every arm.** C at batch 2 (503 ms) is 1.46× the dense head's step in the 1(b) pin (345.6 ms).
- **Absolute times:** A runs at 611 ms here against 627.8 ms in the 1(b) pin, about 2.7% faster on the same code. The GPU was reseated and the machine restarted between the two sessions. Each arm is compared with the A runs from the same session, so the ratios hold, but don't compare these step times with `results/v4_1b/` directly. A's losses equal the pin's (19.42 → 2.93 and 19.48 → 3.24). The other arms draw their dropout masks from a different RNG sequence, so their losses differ. They are not a quality comparison (the batch repeats).

## The head's share of the step

`head_phase` in each JSON comes from 10 extra training steps after the timed ones, with CUDA events at:
- body forward;
- head forward (`head_loss`, NTP + MTP);
- head backward (from the start of `backward()` to the last gradient into the head's inputs or parameters);
- body backward;
- the optimizer.

Autograd runs the head's backward nodes before the body's (they were created later), so the head's backward ends before the first body gradient. Each run checks this on every step (`head_first_all_steps: true` in all 16), and `correctness/test_kas_fold.py` tests it for every arm.

`head_profile` is a cross-check of the forward split. It covers 2 steps under `torch.profiler` and compares the GPU time under the `kas_head_loss_fwd` label against all GPU activity in the trace. The head-forward share of GPU-busy time:
- A: 0.238 at batch 2;
- events: 149 / 611 = 0.244.

The traces, about 2 MB each, are not committed.

`head_timing.head_loss_ms` is the head + loss alone on random hidden states of the step's shape. It agrees with the in-step phases (e.g. A at batch 2: 491 ms alone, 493 ms in the step).

## Lab rule 6: gradient coverage

After one forward and backward pass, every run lists the same 41 trainable parameters without a gradient. This holds in all 16 runs: every arm, both batches, both seeds. So the list with the fused path on (C) equals the list with it off (A). All 41 are V4 body parameters explained in `models/v4_kas.py:V4_NO_GRAD` (memory injection, DeltaNet `b_proj` / `gk_proj`, the GSA indexer), the same list as the 1(b) pin. Every KAS head parameter (`W_out`, `beta`, `unigram`, `tok_u`, `tok_c`) gets a gradient in every arm. Each JSON has `grad_coverage.passed: true`.
