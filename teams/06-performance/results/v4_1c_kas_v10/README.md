# Lab 5 1(c): the fused KAS head kernel (kas_v10, #1167) in the V4 training step

**Status: bring-up numbers, not the official 1(c) result.** Same setup as the 1(b) pin and #1123: reduced shape (hidden 1024, 8 layers), a synthetic batch repeated every step, one 16 GB GPU, 2 seeds. The official numbers need the production shape TSAI sets, p1536 data and a lab GPU.

**Result: with kas_v10 as the loss head, the whole V4 training step runs 3.66× the pin's scored tokens/s at batch 2 and 3.54× at batch 1** (same session, mean of 2 seeds), at lower peak memory than the pin. The model is unchanged: same V4 body, same KAS head parameters, same loss (NTP + 0.3 × MTP, no softcap); only the kernel that computes the head and its loss changes. **The arms match at init only** (step 1); final losses after 35 steps differ widely (batch 2, seed 1234: A 2.93, C 2.62, D 2.76, D32 2.20; see Correctness below).

## Arms

The 1(b) pin's model, runner and config (`models/v4_kas.py`, `jobs/run_v4_baseline_1b.py`, `configs/v4_baseline_1b.yaml`, sha256 `d3e97dc2…`) with one change per arm in `model.ce_impl`:

| Arm | `model.ce_impl` | Head + loss | Masks per step |
|---|---|---|---|
| A | `chunked` | the 1(b) pin: `KASHead` in 8 checkpointed position chunks, fp32 | 16 |
| C | `fold_fused` | #1123's best: fold the head into `W` [V, d] + `b`, fused linear CE, fp32 | 1 |
| D | `kas_v10` | the fused KAS head + CE kernel (`kernels/kas_head/v10.py`, #1167): one `kas_head_ce_multi` call for NTP and MTP (one cell-table build), cell scores in bf16 with fp32 accumulation (the kernel's production setting, adopted by TSAI) | 1 |
| D32 | `kas_v10_fp32` | as D, cell scores in fp32 (the kernel's exact path) | 1 |

D and D32 pass `softcap=None`: the pin's KAS head has no softcap, so the loss is the pin's. A and C were rerun in this session, so every ratio is against the A runs of the same session (as #1123 advises: the absolute times move between sessions).

**Dtypes** (basis: mixed precision with fp32 accumulation, Ultra-Scale Playbook ch. 10 notes, `books/ultrascale/chapters/ch10_gpus_fusing_threading_mixing.md#0005`). The V4 body runs in bf16 as in the pin. In D the cell table and its GEMMs are bf16 with fp32 accumulation, and the softmax statistics and gradient sums are fp32 (#1167's PROOF.md). D32 keeps every head operation in fp32.

## Setup

- One 16 GB CUDA GPU; torch 2.14.1+cu130, triton 3.8.0, flash-linear-attention at V4's pin d792da6, V4 `Model1B` at commit 2c18402e.
- hidden 1024, 8 layers (DDDGDDDG), 4 mHC streams, MTP on, T = 2048, synthetic ids, batch 2 (the pin) and batch 1.
- Median of 30 steps after 5 warm-up steps. Seeds 1234 and 4321. All 16 runs at commit 3ea41863 of this branch on a clean tree (`git_sha`, `git_dirty: false` in each JSON), one process per run, back to back on 2 Dec 2026, 11:01–11:09 IST.

```
cd teams/06-performance
for B in 2 1; do for S in 1234 4321; do for A in chunked fold_fused kas_v10 kas_v10_fp32; do
  PYTHONPATH=. python jobs/run_v4_baseline_1b.py --seed $S model.ce_impl=$A data.batch=$B --out results/v4_1c_kas_v10/${A}_b${B}_s${S}.json
done; done; done
```

## Results (mean of the two seeds)

Batch 2 (4,096 scored tokens per step):

| Arm | Step ms | Seed spread ms | Scored tokens/s | Positions/s | Bytes/s | vs A | Peak GiB | Head fwd ms | Head bwd ms | Head share of step |
|---|---|---|---|---|---|---|---|---|---|---|
| A, pin | 614.8 | 2.7 | 6,662 | 6,662 | 52,407 | 1.00× | 6.75 | 146.0 | 340.8 | 0.79 |
| C, fold + fused CE | 502.3 | 5.1 | 8,155 | 8,155 | 64,146 | 1.22× | 8.02 | 350.1 | 24.5 | 0.74 |
| **D, kas_v10** | **168.2** | 0.5 | **24,358** | 24,358 | 191,605 | **3.66×** | **6.27** | 9.5 | 29.3 | 0.23 |
| D32, kas_v10 fp32 | 658.4 | 0.1 | 6,221 | 6,221 | 48,936 | 0.93× | 6.80 | 114.9 | 416.2 | 0.80 |

Batch 1 (2,048 scored tokens per step):

| Arm | Step ms | Seed spread ms | Scored tokens/s | Positions/s | Bytes/s | vs A | Peak GiB | Head fwd ms | Head bwd ms | Head share of step |
|---|---|---|---|---|---|---|---|---|---|---|
| A, pin | 320.6 | 0.6 | 6,389 | 6,389 | 50,323 | 1.00× | 4.84 | 71.0 | 180.0 | 0.78 |
| C, fold + fused CE | 287.6 | 0.0 | 7,121 | 7,121 | 56,089 | 1.11× | 6.48 | 192.6 | 24.0 | 0.75 |
| **D, kas_v10** | **90.6** | 0.2 | **22,596** | 22,596 | 177,993 | **3.54×** | **4.75** | 5.0 | 14.9 | 0.22 |
| D32, kas_v10 fp32 | 371.6 | 0.4 | 5,511 | 5,511 | 43,413 | 0.86× | 5.16 | 54.6 | 246.7 | 0.81 |

Head fwd / bwd and the head's share come from `head_phase` (CUDA events over 10 extra steps, as in #1123; `head_first_all_steps: true` in all 16 runs).

- **The 2× target of 1(c) is met with D:** 3.66× at batch 2 and 3.54× at batch 1 per scored token, the same per position and per byte (no padding, one tokenizer).
- **Why:** the head + loss falls from 487 ms (A) to 39 ms (D) at batch 2, and the head's share of the step from 79% to 23%. The step is now mostly the V4 body (body forward 31 ms, body backward 84 ms, optimizer 15 ms at batch 2 in D's `head_phase`).
- **Memory:** D's peak is 0.48 GiB below the pin at batch 2 and 0.09 GiB below at batch 1: the kernel never writes an [N, V] logit block. C's fold costs +1.27 / +1.64 GiB.
- **D32 is slower than the pin (0.93× / 0.86×).** The fp32 path is the kernel's exact path for tests (fp32 IEEE dots, smaller tiles), not a speed path. It shows that the speed comes from the bf16 cell table with fp32 accumulation, the setting TSAI adopted for production.
- **C reproduces #1123:** 1.22× / 1.11× here against 1.21× / 1.12× there; A's 614.8 ms against 611.1 ms there.

## Correctness

`correctness/test_kas_fold.py` (CUDA), with the V4 head + loss only:
- **Same results as the fold arm.** D and D32 give fold_fused's loss, both per-head losses and the gradients of every head parameter and both hidden states. This holds in eval mode, and in training from the same RNG state, so the same single dropout mask. Tolerances:
  - D32: 1e-4 loss, 1e-3 relative gradients.
  - D: #1167's own bf16 tolerances in `correctness/test_kas_v10.py`, 5e-3 loss per head at this small N and 3e-2 relative gradients (TSAI's gate). Per TSAI's ruling of 1 Dec, the loss gate is per head and the weighted sum gets the same gate scaled by its weight.
- **One mask per step.** D and D32 draw one dropout mask per step, like the fold arms.
- **Lab rule 6 on the head.** Every KAS head parameter gets a gradient.
- **Per-head losses don't change the loss.** The per-head losses in `parts` cost a host sync, so the runner reads them on the first step only. Turning them off leaves the loss bit-equal.

The full `correctness/` suite on the local 16 GB GPU: 1197 passed, 8 skipped, 12 xfailed, 1 failed. The failure, `test_vocab_pad.py::test_mask_under_autocast_bf16`, fails the same way on main at d5aaaf07: "DNNL does not support bf16/f16 backward on the platform with avx2_vnni_2", a CPU limit of this machine, unrelated to this change.

**Losses (arms match at init only).** The arms match at step 1 (init) only: D's first-step loss is within 4e-5 of C's, which uses the same single mask (19.41889 vs 19.41886 at seed 1234 and 19.48164 vs 19.48160 at seed 4321; D32 equals C to the digits printed; A differs by up to 3e-4 at 19.41876 / 19.48137 because it draws 16 masks per step). Final losses after 35 steps (`loss_last`) differ widely across arms: batch 2 seed 1234 gives A 2.93, C 2.62, D 2.76, D32 2.20 (seed 4321: 3.24, 3.33, 3.43, 4.08; batch 1 seed 1234: 0.51, 0.74, 0.64, 0.76; batch 1 seed 4321: 1.11, 1.40, 1.79, 1.57). This drift happens for the reason #1123's README gives ("Why the losses differ by step 30"): bf16 rounding in the body's backward, amplified by AdamW's first step and the repeated synthetic batch. The losses are not a quality comparison.

## Lab rule 6: gradient coverage

After one forward and backward pass, every one of the 16 runs lists the same 41 trainable parameters without a gradient. The list is identical with the fast path on (D, D32) and off (A, C). All 41 are V4 body parameters explained in `models/v4_kas.py:V4_NO_GRAD`, the same list as the 1(b) pin. Every KAS head parameter (`W_out`, `beta`, `unigram`, `tok_u`, `tok_c`) gets a gradient in every arm. Each JSON has `grad_coverage.passed: true`.

## What this test cannot tell

- **Scale.** This is a reduced shape (hidden 1024, 8 layers) on one 16 GB card with synthetic ids. At the production scale TSAI sets, the head's share of the step is smaller, so the step speed-up will be smaller than 3.6×.
- **Quality.** bpb: none, because the ids are synthetic.
- **The profiler traces** (`head_profile`, about 2 MB each) are not committed.
