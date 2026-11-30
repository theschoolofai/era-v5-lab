# A7 under dry run 2's precision, its threshold and cost, and an exact version (A7x)

Sourav Dhar (@sourav-dhar), Team 12 rotation, for #892 (design task 4). A7 is the idle-row mask from commit bb78dd5e; A7x is
the version in this folder's pull request. Every number below comes from a script here and its output file.

## What was measured

**1. A7 fires under bf16.** The router is computed in fp32 even under autocast (`model.py`: `autocast(enabled=False)` and
`.float()`). At dry run 2's MoE shape an idle expert's router row is 2.3e-8 to 2.7e-8 of the largest row, in fp32 and
under CPU bf16 autocast, over one micro-step or dry run 2's full step: about 40 times under A7's line (1e-6). Its own
matrices are exactly zero, which #919's guard catches. (`moe_rows.py`, `moe_rows.jsonl`)

**2. A live expert with one token comes close to the line.** One token routed to an expert, 4 target seeds, dry run 2's
MoE shape:

| Router row of the 1-token expert, relative to the largest | fp32 | CPU bf16 autocast |
|---|---|---|
| one micro-step (2,048 tokens) | 5.4e-6 to 3.4e-4 | 7.1e-6 to 3.4e-4 |
| dry run 2's optimizer step (8 micro-steps, 16,384 tokens) | **2.0e-6** to 1.2e-4 | **2.6e-6** to 1.2e-4 |
| idle expert, for comparison | 2.3e-8 to 2.6e-8 | 2.4e-8 to 2.7e-8 |

At dry run 2's own step, a live 1-token router row came within 2 times of A7's line in one seed of four. The largest row
grows with the tokens per step and a 1-token row does not, so with a larger batch such a row can fall under the line and be
frozen. (`moe_rows.py`, `moe_rows.jsonl`; the load column shows exactly 1 token for the expert and 0 for the idle one.)

A token that puts all its weight on one expert (p = 1.0 in fp32) gives that expert's router row a rounding-level gradient
too (2.5e-8), although the expert is in use. A7 freezes that row and its momentum; A7x (exact zeros only) does not, and the
row takes its normal momentum step. This is a behaviour difference between the two, not a fault of either.

**3. Only the router needs a row mask.** Newton-Schulz scales a small row up only in a wide matrix. A row at 1e-3 of the
others comes out at 16% of a full row in a 16 x 512 router and at 1.4% in a 512 x 768 matrix, but at 0.16% and 0.09% in
tall 768 x 512 and 4,096 x 64 matrices; a row at 1e-8 stays small everywhere (2e-6 at most). The idle router row moves
because its momentum decays by 0.95 per idle step and Newton-Schulz keeps scaling that row back up. An idle expert's own
matrices are all zero, so #919's guard covers them. (`ns_shape.py`, `ns_shape.jsonl`)

**4. Cost of the guards.** One Muon step on one L4 (torch 2.14.1+cu130), median of 20 steps after 5 warm-up (range in
brackets), CUDA events, one run per arm; synthetic gradients with 1 in 8 experts idle and idle router rows exactly zero;
routed-expert and router matrices only (no attention, no shared expert).

| Matrices | main | A6: #919's guard | A7: guard + row mask on every matrix | A7x: guard + exact row mask on the routers |
|---|---:|---:|---:|---:|
| dry-run-2-like: 8 layers x (16 experts x 3 + router), 512/768 (392) | 157.9 ms (156.6-160.8), 3.5 GiB | 162.9 ms (161.2-168.9), 3.3 GiB | 193.3 ms (190.2-204.3), 3.9 GiB | 163.8 ms (163.0-164.5), 3.3 GiB |
| A1-like: 1 layer x (128 experts x 3 + router), 3,072/768 (385) | 931.9 ms (925.1-935.7), 19.7 GiB | 872.8 ms (865.7-882.5), 18.5 GiB | out of memory (22 GiB GPU) | 879.2 ms (875.3-888.5), 18.5 GiB |
| many small matrices: 16 layers x (128 x 3 + router), 64/64 (6,160) | 145.3 ms (142.2-261.7) | 515.6 ms (505.8-626.1) | 497.1 ms (494.0-607.1) | 515.4 ms (511.2-625.0) |

Timed with `optim.py` sha256 `6065ae7a1aa88597...` (bb47ae2e plus A7x before the review fixes). The final `optim.py`
changes A7x's zero-row test from `norm > 0` to "every entry is zero" (`ne(0).any()`) and the docstrings; that version was
not timed, because the GPU workspace stopped before the rerun. The `guard_overhead.py` here adds the hash to each row and a
path guard for the container; the timed code is otherwise the same.

- A7 stacks the gradient and momentum of every matrix to build its mask: more time at dry run 2's shape, and out of memory
  for one A1-like layer (128 experts, fp32, unsharded) on a 22 GiB L4, where main and #919 fit. Design A1 (#906) places 16
  experts per GPU, so this is an upper bound on its per-GPU load.
- #919's guard is one host synchronisation per matrix (`count_nonzero()` in a Python `if`). With large matrices it saves
  more than it costs, because idle experts skip Newton-Schulz (the A1-like layer). With many small matrices the
  synchronisations dominate (the third case). One synchronisation per shape group would keep the saving.
- A7x costs the same as #919 within the run-to-run spread.

## How many experts are idle per step (for Team 6's design task 5)

An expert counts as idle when it gets no token in a whole optimizer step: the trainer's `expert_load` sums the step's
micro-batches, so a 0 means its matrices have an exactly-zero gradient and #919's guard skips their Newton-Schulz.
Out of 128 experts (8 layers x 16), `idle_counts.py` (`idle_counts.txt`) finds:

| Idle experts per optimizer step | dry run 2 (#869, every 50 steps) | A0 on Kaggle (every 5 steps) |
|---|---:|---:|
| mean over the run | 3.3 (2.6%) | 3.8 (3.0%) |
| steps 25-299 (the early collapse) | 9.6 (7.5%), at most 37 | 11.2 (8.8%), at most 66 |
| steps 300-799 | 0.7 (0.5%) | 0.11 (0.1%) |
| steps 800-1,221 | 2.8 (2.2%) | 1.5 (1.2%) |

With the cost table above: at dry run 2's expert shapes the guard costs more than it saves (+5.0 ms per Muon step with 1
in 8 experts idle, and the real share is lower); with large expert matrices it saves time.

## A7x

- `model.moe.gate_over_chosen: true`: the gates are a softmax over the chosen experts' logits, `exp z_i / sum over the
  chosen of exp z_k`, which is the softmax probability renormalised over the chosen, as before, up to fp32 rounding. An
  expert no token chose is then not in the graph, so its router row gets an exactly-zero gradient. At dry run 2's MoE shape
  (`exact_gate.py`, `exact_gate.jsonl`): the idle expert's router row goes from 2.3e-8 (fp32) and 2.5e-8 (CPU bf16
  autocast) of the largest row to exactly 0; a 1-token expert's row is unchanged (1.3265e-4 in fp32); the MoE output changes
  by at most 8.8e-8 of its largest value in fp32 and not at all under CPU bf16 autocast.
- `optim.mask_idle_rows: exact`: a router row whose gradient is exactly zero in every entry keeps its weight and momentum;
  every other row, however small its gradient, updates as before. Only the MoE routers (`*.moe.router.weight`) are
  row-masked; every other matrix is left to #919's guard, so `optim.skip_zero_grad: true` and the router on Muon are
  required. `true` (A7) is unchanged.
- Arms: `configs/arms/router_balance/guard_row_mask_exact.yaml` (A7x) and `sample_window_bias_guard_mask_exact.yaml`
  (A4b+A7x). Both switches are off by default, and with them off the numbers are unchanged. The trainer hashes every
  `harness/week2/*.py` into the run identity, so resuming a checkpoint across this change needs `--resume-allow-change`.
- Tests: `tests/test_router_exact_rows.py`. Planted bugs: `mutants.py`, `mutants.txt` (each one makes a test fail).

Laptop CPU, the real trainer for 2 steps per arm (`train_week2.py --smoke --stop-after 2 --smoke-seq-len 64
--smoke-batch-size 2 --expert-load-every 1`, 200 training and 10 held-out documents taken from `heldout_v1.jsonl`, as in
section 2 of `../test-log.md`), at `optim.py` sha256 `c9cf9674...`: base, A7x and A4b+A7x exit 0 with the same step-0
held-out bits per byte (1.4711). Base and A7x have the same losses at steps 1 and 2 (9.9999, 9.3754); A4b+A7x spreads the
choices at once (first layer, experts 0 to 5 at step 2: 12, 18, 5, 10, 22, 18, against 58, 52, 2, 0, 63, 0), as A4b does.

## What this does not show

- Training with A7x. It needs the same full-length run as A7 (section 7 of `../test-log.md`).
- The cost inside a real training step: the timings are one optimizer step on synthetic gradients, one run per arm.
- bf16 on a GPU: the bf16 numbers are CPU autocast. The router is fp32 under autocast either way.
- On bb78dd5e's message: "rows with a gradient update bit for bit as before" holds when no row is masked. When a row is
  masked the other rows change slightly, because Newton-Schulz no longer sees that row's stale momentum.
  `test_live_rows_match_the_reference_with_the_zero_row_removed` checks this with momentum, for A7 and A7x.

## Reproduce

From this folder, with the Team 5 test environment:

```bash
python ns_shape.py > ns_shape.jsonl
python exact_gate.py              # writes exact_gate.jsonl
python moe_rows.py                # writes moe_rows.jsonl (about 10 minutes on a laptop CPU)
python mutants.py                 # writes mutants.txt
python idle_counts.py > idle_counts.txt
modal run modal_guard.py          # one L4, about 10 minutes; writes guard_overhead.jsonl
```
