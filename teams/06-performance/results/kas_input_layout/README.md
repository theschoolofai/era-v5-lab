# KASInput opt-in layout `d_width`: evidence for TSAI's five items (10 Dec 16:24)

**Experimental** (TSAI 10 Dec): opt-in and off by default until TSAI has reproduced the tests and the matched bench. No speed or
quality claim, and no change to a production config or to Team 5's optimizer.

`KASInput(..., layout="d_width")` (or `KAS(..., input_layout="d_width")`) stores the input weight as one contiguous
`[D, width]` parameter, `table_dw`, so the identity codec reads it in place (row `byte*32 + pos`) and the `[L*256, width]`
lookup table is not rebuilt on every call. The default, `layout="width_d"`, is main's code path unchanged and
`projection.weight` keeps its name. Nothing selects `d_width` yet; no config or Trainer path is changed by this PR.

Code: class main `fed6faa57222457d384336973867e893d88911ef` plus the files listed in `SHA256SUMS.txt`
(`head_v5/embedding_head.py` sha256 `20d46fc1…`); these files are the ones in commit `15d8ea12` on `g6/w5-kasinput-layout`.
Run on one cloud GPU, torch 2.14.1, Python 3.12. Command: first line of `layout_fp32.log`.

## Status of the five items

| Item | Status | Evidence |
|---|---|---|
| 1. Same result, CPU and one GPU, 8k/16k/32k | Done: bit-equal on the GPU | `layout_fp32.log`, `input_layout_*.json`, CPU tests |
| 2. Checkpoint converter, bit-equal both ways; refused by name | Done (CPU): model state and optimizer state | `test_checkpoint_conversion_is_bit_equal_both_ways`, refusal tests, `test_resume_in_the_other_layout_with_converted_model_and_optimizer_state` |
| 3. Muon and polar_muon_adamw after the transpose; every shape-dependent scale | commits `605badc8`, `4c425043`, `6a223a23` (`results/muon_logical_layout/`) | the flag it reads: `table_dw.logical_transpose = True` |
| 4. Every reader of the weight, each tested | Done: list below | CPU tests named below |
| 5. Matched bench on the final config, total step time | Waits on the final config; will be added to this PR | none yet; no speed claim is made here |

## Item 1: same result

GPU (`check_input_layout.py`, every value from the command line, shown in `values_used`):
V 1,288,064, width 4096, codec onehot8192, fp32 weights (D12 master dtype), random rows, TST bags of 16, seed 0,
20 timed iterations after 5 warm-up. The two modules are built from the same seed, so their weights are equal.

| Tokens per call | forward: output, grad | forward_bags: output, grad |
|---|---|---|
| 8,192 | bit-equal, bit-equal | bit-equal, bit-equal |
| 16,384 | bit-equal, bit-equal | bit-equal, bit-equal |
| 32,768 | bit-equal, bit-equal | bit-equal, bit-equal |

Max abs and max rel difference are 0.0 everywhere; `all_pass: true`. The stated tolerance
(fp32 rtol 1e-5, atol 1e-6) was not needed on the GPU.

CPU (`correctness/test_kas_input_layout.py`): forward over fp32/bf16 x identity codec on/off x input residual on/off,
forward_bags over fp32/bf16 x identity on/off, and the einsum path the identity check falls back to under compile.
CPU tolerances: fp32 rtol 1e-5 / atol 1e-6, bf16 rtol 2e-2 / atol 2e-3 (on CPU the fp32 identity-codec gradients can
differ by 1 ulp between the layouts, and bf16 gradients are rounded). "Bit-equal" in this PR means the GPU run above and the
default layout against main; between the two layouts on CPU it is within these tolerances. `test_default_layout_is_main_bit_for_bit` loads main's `embedding_head.py`
from git and checks with `torch.equal` that the default layout gives the same outputs and gradients as main.
`test_init_keeps_the_global_rng` checks that both layouts leave the global RNG in the same state, so every parameter built after the input keeps its init.

Module forward + backward time from the same run and command (commit `15d8ea12`). A measurement, not a speed claim: it is not a
step time and not item 5.

| Tokens per call | width_d (main) | d_width |
|---|---|---|
| 8,192 | 43.6 ms | 17.8 ms |
| 16,384 | 60.5 ms | 34.9 ms |
| 32,768 | 96.2 ms | 69.8 ms |

## Item 2: checkpoint converter

`convert_input_layout(state_dict, prefix, to)` renames `projection.weight` <-> `table_dw` and transposes with
`.t().contiguous()`; it returns a new dict. Round trip width_d -> d_width -> width_d is `torch.equal` both ways.
It raises KeyError if the source key is missing or the target key already exists, and ValueError for an unknown layout.

A checkpoint in the other layout is never loaded silently: `KASInput._load_from_state_dict` raises a RuntimeError that
names `convert_input_layout`, with `strict=True` and `strict=False`, in both directions, and also at width == D where both
shapes are the same. Tested directly and through `KAS(input_layout="d_width")`.

Optimizer state (review, 10 Dec). The momentum of the input weight is kept in its stored shape (Muon `buf`, polar
`momentum_buffer`, AdamW `exp_avg` / `exp_avg_sq`), so it changes with the layout; polar's `second_momentum_buffer` is kept in
the logical shape and does not. When a param carries `logical_transpose`, `Optimizers.state_dict()` records which
(`logical_transpose_params`); without one the dict is as on main. `Optimizers.load_state_dict` refuses a state whose record
differs from the optimizer it is loaded into, naming `models.optim.convert_optimizer_layout`; this also covers width == D,
where the shapes match. `convert_optimizer_layout(state_dict, optimizers)` transposes the stored-shape tensors of exactly those
params. Test: 3 steps in one layout, save through `torch.save`, then 2 more steps in the same layout or, converted, in the
other one: same weights after the transpose (fp32 rtol 1e-5 / atol 1e-6), for adamw, muon and polar_muon_adamw, both
directions. Default layout: the Muon probe (`perfkit/muon_layout_probe.py hash`) gives the same weight hashes on main and on this branch (same torch, CPU fp32).
`correctness/test_optim_default_noncontiguous.py` steps unflagged parameters with non-contiguous gradients through main's
`models/optim.py` (from git) and this branch's, for adamw (loop, foreach), muon and polar_muon_adamw (loop, batched): parameters
and optimizer state are `torch.equal`. Only a `logical_transpose` parameter is cast and then made contiguous.

Whole-module pickles: a `torch.save(model)` written on main (no `layout` attribute) loads as the default layout with the width
of its projection, and its forward, forward_bags and gradients equal main's (`correctness/test_kas_input_old_pickle.py`).
State-dict checkpoints never needed this.

## Item 4: every reader of the weight

Searched class main for `projection.weight`, `KASInput`, `embedding_head` and `head_v5` imports.

Readers of this module's weight:

| Reader | With d_width | Test |
|---|---|---|
| `KASInput.forward` | reads `table_dw` in place (identity) or via the einsums | `test_forward_same_output_and_gradient` |
| `KASInput.forward_bags` | same | `test_forward_bags_same_output_and_gradient` |
| identity check under compile | einsum path on `table_dw.t()`; real `torch.compile` takes it | `test_einsum_path_of_d_width_as_under_compile`, `test_torch_compile_takes_the_einsum_fallback_and_matches_eager`, `test_path_taken_identity_in_place_non_identity_einsum` |
| `state_dict` / `load_state_dict` (also via `KAS`) | key `table_dw`; other layout refused by name | refusal and `KAS` wrapper tests |
| optimizer grouping | `table_dw` lands in the same optimizer and weight-decay group as `projection.weight`: Team 6 `build_optimizer` (adamw, muon, polar_muon_adamw) and Team 5's pinned V5 `groups.py` route by shape, not by a `.weight` suffix | `test_table_dw_gets_the_same_optimizer_group_as_projection_weight`, `test_table_dw_gets_the_same_group_in_team5_v5_optimizer` (a `.weight`-suffix decay rule makes the first fail) |
| optimizer scaling | `table_dw` carries `logical_transpose = True`; it is the same Parameter after a dtype cast and is listed by `named_parameters()`; the default layout has no flag | `test_optimizer_hook_logical_transpose_survives_casts_and_moves`; the update itself is item 3 |
| `head_v5` tools: `smoke_cpu.py`, `bag_fastpath/test_bags.py`, `gradient_coverage.py`, `bag_finished_run.py`, `bag_width4096_run.py` | build the default layout only, unchanged | `test_bags.py` in this run; `smoke_cpu.py` passes |

Readers of the checkpoint key `embedding.projection.weight` in other teams (KE2 `src/export/fold_check.py`, Team 10
`rl-loop/team5_adapter.py`, Team 12 `scripts/export_hf.py`) read Team 5's checkpoints. A d_width checkpoint has
no such key, so each of them stops with a KeyError or its own "no embedding.projection.weight" error rather than reading
the wrong layout. The path for them is `convert_input_layout(sd, "embedding.", to="width_d")` before export.
KE2's `check_docs_vs_code.py` imports Team 5's pinned `v5.model.embedding_head`, not this file.

A non-finite input weight shows up differently (review, 14 Dec). In the default layout the table rebuild is a matmul over
the whole weight, so one NaN entry made all 300 tokens of a CPU check non-finite. In d_width the identity codec reads cells in
place, so only tokens whose bytes read that cell are affected (none of the same 300), and the problem can go unnoticed for
longer. A finite check on `table_dw` (or on the loss) catches it; this PR adds none.

## Default layout hash against main (TSAI on #1799)

`results/kas_input_default_hash/`: `head_v5/kas_input_hash_probe.py` gives the same sha256 for every default-layout output and
gradient (forward and forward_bags; identity and random codec; residual off and on) on class main and on this branch, fp32 and bf16,
also at V 1,288,064 and width 4096.

## GPU pass on the final code

`results/kas_input_layout_gpu/`: every test of this PR with CUDA and `--all-configs` at commit `a2d67a7e` (315 passed, none
skipped or deselected, including item 3 at [4096, 8192] and Team 5's pinned optimizer), and item 1 again on that commit (bit-equal
at all three sizes).

## Files

- `tests.log`: 38 passed (`test_kas_input_layout.py`, `test_kas_input_rebuild.py`, `bag_fastpath/test_bags.py`) in the GPU run. Tests added after it are in the GPU pass on the final code (`results/kas_input_layout_gpu/`).
- `layout_fp32.log`, `input_layout_v1288064_w4096_fp32.json`: the GPU parity run.
- `SHA256SUMS.txt`: first line is the code (class main SHA plus each added file's sha256), then each result file.

`results/kas_input_rebuild/` is the measurement that led here (main's `embedding_head.py`, sha256 `9560967f…`):
rebuilding the lookup table costs about 25 ms per call at width 4096 whatever the token count; reading the weight's
transpose view in place takes 3.8x, 5.3x and 6.7x main's forward + backward time at 8,192, 16,384 and 32,768 tokens
(`input_rebuild_v2_v1288064_w4096_fp32.json`, `inplace_ms` / `full_ms`), so it was dropped.
