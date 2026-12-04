# T04 C16: 96 to 384 expert expansion with optimizer carry

**What it does.** Grows a V5 mixture-of-experts model from 96 to 384 experts per block without resetting the optimizer.
Every new expert is an exact copy of a parent: child `c` copies parent `c % 96`, so experts 0..95 stay themselves and
experts 96..383 are the second, third and fourth copies of 0..95. The child's router row is the parent's row. The child's
optimizer state is the parent's: the Muon momentum slice (`buf[c] = buf[parent]`; under ZeRO-1, `bufs[c] = bufs[parent]`)
and the router's AdamW moments (`exp_avg` and `exp_avg_sq` rows copied, the `step` counter kept). Nothing is reset. A fresh
production optimizer, built with the pinned Team 5 `build_groups` + `build_optimizers`, loads the expanded state after a
parameter-order check, and refuses to load if the optimizer config differs from the parent's.

**Why state dicts.** The production model code is not public. The production optimizer is (the team-05 review repo), and
its state is keyed by parameter position, so the expansion is written against the production layouts and discovers them
by name: `<moe>.experts.W_gate` and `W_up` are `[E, d, h]`, `W_down` is `[E, h, d]`, `<moe>.router.gate.weight` is
`[E, d]`. The module never sees a model class; it sees `state_dict()` keys, tensors and the optimizer's `param_groups`.

**Why a toy.** The proof needs a model to grow. `toy_moe.py` is a small MoE whose parameters classify exactly like
production under the pinned `groups.classify`: the three expert stacks land in `muon_experts` (batched Muon), the router
weight in `adamw_gates`, the 2-D embed and head in `muon`, the 1-D norm gains in `adamw_nodecay`. The test
`test_toy_moe_matches_production_groups` checks that partition. Sizes are inputs, never a production scale.

## Files

| File | What it is |
|---|---|
| `source.py` | Where the production optimizer comes from: a Team 5 review checkout (`KE2_V5_REVIEW_T05` or `--review`) or the pinned copy. Reports the sha256 of each pinned file against `PIN.json`. |
| `v5_pin/PIN.json` | Pin record: repo `theschoolofai/era-v5-review-team-05`, commit `a1591b66f1d06ecfa16bc6d9563c2de55a5876bd`, sha256 per file. |
| `v5_pin/v5/optim/groups.py`, `optim.py`, `ns_fast.py` | Byte-for-byte copies of the production optimizer at that commit (`__init__.py` files empty, as upstream). Read-only: never edited, never linted. |
| `toy_moe.py` | `ToyConfig`, `ToyMoE` in the production parameter layout, `loss_sum`, `make_batches`, `optimizer_config`, `train_step`. |
| `expand_experts.py` | The module: `Plan`, `MoELayer`, `parent_map`, `discover`, `make_plan`, `expand_model_state`, `optimizer_param_names`, `expand_optimizer_state`, `grow`, `verify_expansion`, `carry_records`. |
| `expert_growth_check.py` | The CPU proof. Primes a production optimizer, grows 96 to 384, verifies, binds Team 5's gate, runs 200 carried updates, writes `--json`. Prints `EXPERT_GROWTH_PASS` or `EXPERT_GROWTH_FAIL`. |
| `results/expert_growth_cpu.json` | The committed output of the proof run below. |
| `routing_diagnostics.py` | Rebuilds the proof run and inspects what happened to each parent's copies: which slots moved, lockstep pairs, unmoved copies against the grow-time snapshot, groups never routed to, router rows moved, router gradient on the first batch, distinct `W_gate` matrices. The command behind the finding below. |
| `results/routing_diagnostics_cpu.json` | The committed output of that script at the proof config. |
| `../tests/test_expert_growth.py` | 30 tests: pin integrity, toy partition, plan and discovery, state-dict surgery (including the ZeRO-1 layout), `grow` refusals, Team 5 gate (skipped until #1396 is on main), end-to-end proof at a small step count, routing diagnostics at a tiny size. |

`muon_zero.py` and `muon_overlap.py` are deliberately not pinned, so `zero1=True` or `overlap=True` against the pin is
not runnable here. The ZeRO-1 `bufs` layout (a dict keyed by expert id, one `[d, h]` or `[h, d]` tensor per owned expert)
was read from `muon_zero.py` at the pinned commit and is covered by unit tests on the state dict only
(`test_expand_optimizer_state_handles_zero1_bufs_layout`). No ZeRO run happens on CPU.

## Interface

```python
grown = expand_experts.grow(
    parent_model,            # nn.Module with the production parameter layout; left untouched
    parent_optimizers,       # production Optimizers, primed (at least one real step() so Muon has `buf`)
    build_grown_model,       # callable new -> nn.Module: same architecture with `new` experts per block
    opt_cfg,                 # the parent's optimizer config dict (build_optimizers cfg); a changed config is refused
    *,                       # everything below is keyword-only
    new=384,                 # required keyword: target expert count; a multiple of the old count, larger than it
    parent_of=None,          # optional c -> parent; default c % old
    groups_mod=groups,       # required keyword: the production v5.optim.groups module (from source.load_optim)
    optim_mod=optim,         # required keyword: the production v5.optim.optim module
)
grown.model        # the grown nn.Module, state loaded with strict=True
grown.optimizers   # a fresh production Optimizers that loaded the expanded state
grown.plan         # Plan(old, new, parent, layers): what was grown and from where
grown.names        # per optimizer, parameter names in flat param_groups order (the state_dict index space)
grown.report       # verify_expansion(...) output: {"checks": {...}, "pass": bool, "counts": {...}}
```

`grow` snapshots the parent's `state_dict()` and a deep copy of the optimizer `state_dict()`, discovers the MoE blocks,
checks the grown model's parameters sit on the parent's device and dtype, expands the optimizer state, loads the model
state, builds the fresh optimizer, checks its parameter order matches the parent's, loads the expanded optimizer state,
checks every `param_group` hyperparameter still equals what a fresh optimizer would have (so the saved state did not
smuggle in a different config), then runs `verify_expansion` and returns. Peak memory is one extra copy of the parent model
state, a deep copy of the parent optimizer state, and, transiently, the expanded grown tensors (weights and momentum at
the new expert count), on top of the parent and the grown model.

**Team 5 record shape.** `carry_records(model, optimizers, plan.layers)` returns `(experts, routers)` in the shape
#1396's `verify_expert_carry` consumes. `experts[(prefix, e, role)]` is `{"weight": <view of expert e's matrix>,
"state": {"buf": <view of its Muon momentum slice>}}` with `role` in `gate`, `up`, `down` and `prefix` the MoE module path
(`blocks.0.moe`). `routers[prefix]` is `{"weight": <the [E, d] router parameter>, "state": <its AdamW state dict: step,
exp_avg, exp_avg_sq>}`. Everything is a view into the live tensors, so the gate's storage-overlap checks see the real
buffers. The parent map for the gate is `{prefix: list(plan.parent)}`.

**A checkpoint on disk, no live model.** `make_plan(model_state, old, new)` builds the plan from a state dict;
`expand_model_state(model_state, plan)` returns the expanded model state (grown keys are new row-copied tensors, every
other entry is the same object); `optimizer_param_names(model, optimizers)` records the per-optimizer flat parameter
order; `expand_optimizer_state(optim_state, names, plan)` returns the expanded `Optimizers.state_dict()`. Untouched
entries in the optimizer state are the same objects as in the input, so deep-copy first if the parent optimizer stays
in use.

**Parent map rule.** `parent_map(old, new, parent_of)` requires `new` to be a larger multiple of `old`, every parent to
be an existing expert id, and `parent_of(c) == c` for `c < old`, so the original experts keep their slots. The default is
`c % old`, the lab convention Team 5's gate audits.

**Discovery.** A MoE block is three 3-D stacks named `.W_gate`, `.W_up`, `.W_down` under one module, with `old` experts,
plus `router.gate.weight` under the nearest enclosing module. Any other tensor under that module with `old` rows (a
router bias buffer, say) is row-copied the same way and listed in the plan as `extra`, so a per-expert buffer is never
left at the old size.

**What raises `ValueError`.** An unprimed optimizer (a grown parameter with empty or missing state). Wrong counts (`new`
not a larger multiple of `old`; a stack with a different expert count; a state tensor with a row count other than `old`).
A missing router under the MoE module. A `W_down` that is not `[E, h, d]` when `W_gate` is `[E, d, h]`, or a router not
`[E, d]`. A grown model whose optimizer orders parameters differently from the parent's. A changed optimizer config. A
grown parameter on another device or dtype than the parent's. A ZeRO-1 rank whose `bufs` lacks a parent (gather before
expanding). A state entry with an unsupported layout (anything that is not a tensor, a 0-dim counter or the `bufs` dict).

`build_grown_model(new)` must return the same architecture with `new` experts, same parameter names and registration
order, on the parent's device and dtype.

## Proof (CPU)

Command (Team 5's `expert_closure.py` from #1396, head `9bb7b1d4`, was placed at
`teams/05-architecture/lab5/readiness_r2/expert_closure.py` for the run and removed again afterwards; the proof binds
the gate from that path when the file exists):

```bash
uv run --python 3.11 --with-requirements teams/04-ke2/src/requirements.txt --with pytest python -B \
  teams/04-ke2/expert_growth/expert_growth_check.py --json teams/04-ke2/expert_growth/results/expert_growth_cpu.json
```

Console output:

```text
Muon: graph impl, eager compute (not on CUDA)
Muon: graph impl, eager compute (not on CUDA)
PASS source: {'matches_pin': True}
PASS primed: {'seconds': 0.204}
PASS expansion: {'seconds': 0.016}
PASS team5_gate: {'nonempty_experts': 768}
PASS parent_unchanged: {}
PASS continuation: {'completed_updates': 200, 'seconds': 4.799}
PASS state_after_training: {'nonempty_experts': 2304, 'n': 2304}
INFO step0: parent 3.306640 grown 3.053172 change -0.253468 (recorded, not gated; see step0.info)
INFO recovery: zero-slack return at step 0; min 1.301973 at step 173; 0/200 updates above the parent loss; loss at end 1.498018 (change -1.808622)
INFO routing: top-k within one parent 1.000 at step 0 -> 1.000 after training; distinct W_gate matrices 254 (expected 192 if the copy symmetry held, max 768)
INFO hardware: cpu, 6 threads; 24.0 ms per carried update at the toy size
EXPERT_GROWTH_PASS
```

On a checkout without #1396 the same command prints `INFO team5_gate: {'info': 'not run: ...'}` in place of the PASS line
and still ends in `EXPERT_GROWTH_PASS`, because an absent default gate file is INFO, not a failure; a `--closure` path
that points at a missing file is a FAIL.

Toy sizes: 2 blocks, d_model 16, hidden 8, vocab 64, seq 8, batch 4, top-2 routing, 96 experts grown to 384. The parent
is trained for 30 priming updates with the production optimizer before growing, then the grown model runs 200 carried
updates over 256 training batches (under one epoch); eval loss is the mean next-token NLL over 2 held-out batches (56
scored tokens). Training data is a learnable process (`make_batches`), so the loss floor is well below ln 64. Seed 1234,
fp32, torch 2.14.1, hardware type `cpu, 6 threads`.

Numbers from `results/expert_growth_cpu.json`:

| Quantity | Value |
|---|---|
| MoE blocks found | 2 (`blocks.0.moe`, `blocks.1.moe`), no `extra` tensors |
| Grown tensors / expert matrices / router rows | 8 / 2304 (384 x 3 x 2) / 768 (384 x 2) |
| Expansion checks | expert_copies 6 stacks, router_copies 2, untouched_weights 4, expert_momentum 2304 slices (none wrong, empty, aliased or non-contiguous), router_state, untouched_state 4: all pass |
| Team 5 gate (#1396 `verify_expert_carry`) | `interface_contract_verified` true; `copied_expert_muon_states` 2304; `copied_router_rows` 768; `independent_per_expert_momentum` true; 768 non-empty source experts |
| Step-0 loss: parent / grown / change | 3.306640 / 3.053172 / -0.253468 (relative 0.0767) |
| Recovery at zero slack (#1299 `check_recovery`) | returned at step 0; 0 of 200 updates above the parent loss |
| Minimum eval loss | 1.301973 at update 173 |
| Eval loss at update 200 | 1.498018 (change -1.808622 vs the parent) |
| Top-k within one parent (eval tokens) | 1.000 at step 0, 1.000 after 200 updates |
| Distinct `W_gate` matrices, summed over blocks | 192 at step 0 (= 96 x 2, symmetry intact), 254 after 200 updates, max 768 |
| Router AdamW `step` counter after training | 230 = 30 priming + 200 carried (both routers) |
| Muon `buf` of the 6 grown stacks | addresses unchanged across 200 updates, values changed (witness `blocks.0.moe.experts.W_gate`) |
| Parent model and parent optimizer after everything | sha256 unchanged (both) |
| Expert momentum present after training | 2304 of 2304 slices, finite, shaped like the weight |
| Time | priming 0.204 s; grow 0.016 s; 200 carried updates 4.799 s, 24.0 ms per update |

`test_team5_gate_accepts_the_carry` in the test file skips while `expert_closure.py` is absent from its lab path and
re-binds automatically once #1396 is merged to main. The proof's `--closure PATH` flag does the same for a copy placed
anywhere inside Team 5's `readiness_r2/` tree (the file imports its siblings relative to its own location).

## Recorded, not gated

1. **The step-0 change** (-0.253468 here) is structural, not numerical. With growth factor 4 >= top-k 2, every token's
   top-2 are two identical copies of one parent (the proof measures 1.000 of eval routing decisions), so the grown
   model effectively routes top-1 on the parent's best expert at step 0. No perturbation is applied, per #1396. The
   tolerance on this change is TSAI's; the JSON records `growth_factor`, `top_k`, both losses and the change.
2. **The recovery trace at zero slack** (returned at step 0, minimum 1.301973 at update 173, 1.498018 at update 200) is
   the toy's. It shows the carried optimizer trains the grown model without a restart; it says nothing about the proxy.

## Finding for TSAI

Under exact copies with identical momentum and no perturbation, the copy symmetry did not break in 200 updates. The
numbers below come from `results/expert_growth_cpu.json` (routing fractions, distinct counts) and from
`routing_diagnostics.py`, which rebuilds the proof run and compares every copy against a snapshot taken right after
`grow()`; its output is `results/routing_diagnostics_cpu.json` and its console block is in the Reproduce section.

- Top-k stayed 100% within one parent on the eval tokens after 200 updates (`routing.fraction_topk_within_one_parent`
  1.000 at step 0 and after training).
- Distinct `W_gate` matrices went from 192 to 254, that is 62 of the 192 (parent, block) pairs moved at all (30 in block
  0, 32 in block 1). In each of those 62 pairs exactly two of the four copies moved, slots `e` and `e+96`, and those two
  stayed bit-identical to each other in weights and momentum (62 of 62 pairs: same tokens, 0.5/0.5 routing weights,
  same gradient, same carried momentum). The other two copies, `e+192` and `e+288`, stayed bit-identical to the
  grow-time snapshot in weights and Muon `buf` (124 of 124), because the production Muon's idle-expert guard gives a
  zero-gradient slice no momentum, Newton-Schulz or decay update. The remaining 130 pairs did not move, consistent with
  never being routed to in these 200 batches (the script records every selected expert id during training: 130 groups
  never routed to, none moved without being routed, none routed without moving).
- The router received exactly zero gradient on the grown model (max |grad| 0.0 in both blocks on the first training
  batch, against 0.112 and 0.049 for the parent's two blocks on the same batch). With two identical copies selected,
  the softmax over the two equal logits is 0.5/0.5 and both experts return the same output, so the gradient through the
  selected logits cancels. Router rows still moved (344 of 384 per block), but only through the carried AdamW moments
  (zero gradient, moments decaying), and identically for all copies of a parent, so every top-2 decision is still a tie
  between copies after 200 updates.

Observation. On this toy the step-0 change is a routing collapse to top-1 within a parent's copies, not numerical
noise; TSAI may want the tolerance to reflect that. With growth factor >= top_k and no symmetry breaker, exact-copy
growth kept the model equivalent to the 96-expert parent routed top-1 for all 200 updates: two of each parent's four
copies moved in lockstep, two never moved, and the router received no gradient. Whether and how to break the tie is
TSAI's call; this module applies nothing.

Caveats. This is the toy: d_model 16, softmax over the selected logits only, no router noise, no load-balance or
auxiliary loss, no router bias, no capacity factor. `torch.topk` tie-breaking is a fixed pattern on CPU (lowest indices
first here) and may differ on CUDA. The production router's own symmetry breakers, if any, change this picture. What
breaks the symmetry in production is TSAI's decision; this module applies none.

## What TSAI supplies for the proxy run

- The proxy config or checkpoint (model code or a state dict in the production layout, plus the optimizer config the
  run used).
- The evaluation pin (which batches score the parent and the grown model).
- The recovery tolerance (`atol`/`rtol`) and criterion: `first_return` or `at_200` in #1396's
  `evaluate_recovery_trace`.

Needs GPU run. This proof is CPU-only by design: there is no `--device` flag, and the model and batches are built on
CPU. A GPU rerun at the proxy size needs `.to(device)` on the model and the batches, which is outside this proof's
scope. The state-dict surgery itself is device-agnostic (`index_select` on the tensor's own device).

## Reproduce

Tests (30 collected; the Team 5 gate test skips until #1396's file is on main):

```bash
uv run --python 3.11 --with-requirements teams/04-ke2/src/requirements.txt --with pytest python -B \
  -m pytest teams/04-ke2/tests/test_expert_growth.py -q -p no:cacheprovider
# 29 passed, 1 skipped
```

The proof (writes the JSON, prints the console block above):

```bash
uv run --python 3.11 --with-requirements teams/04-ke2/src/requirements.txt --with pytest python -B \
  teams/04-ke2/expert_growth/expert_growth_check.py --json teams/04-ke2/expert_growth/results/expert_growth_cpu.json
```

Proof flags: `--old --new --d-model --hidden --n-blocks --vocab --seq --batch --top-k --prime-steps --steps
--train-batches --eval-batches --seed` (defaults are the values above), `--review PATH` to run against a Team 5 review
checkout instead of the pin (also `KE2_V5_REVIEW_T05`), `--closure PATH` to bind Team 5's gate from a file that sits inside
its `teams/05-architecture/lab5/readiness_r2/` tree. The report records basenames only for both paths.

Routing diagnostics (same size and seed flags as the proof, minus `--closure`; writes the JSON and prints the block below):

```bash
uv run --python 3.11 --with-requirements teams/04-ke2/src/requirements.txt --with pytest python -B \
  teams/04-ke2/expert_growth/routing_diagnostics.py --json teams/04-ke2/expert_growth/results/routing_diagnostics_cpu.json
```

```text
blocks.0.moe: groups with 0/2/other copies moved 66/30/0; moved slots {'none': 66, '0 1': 30}; moved pairs bit-identical 30/30; unmoved copies identical to the snapshot (weights and buf) 60/60; never routed to 66; router rows moved 344/384, copies share one row True
blocks.1.moe: groups with 0/2/other copies moved 64/32/0; moved slots {'none': 64, '0 1': 32}; moved pairs bit-identical 32/32; unmoved copies identical to the snapshot (weights and buf) 64/64; never routed to 64; router rows moved 344/384, copies share one row True
router max |grad| on training batch 0: grown {'blocks.0.moe': 0.0, 'blocks.1.moe': 0.0}; parent {'blocks.0.moe': 0.11191146820783615, 'blocks.1.moe': 0.048878420144319534}
totals: 62 of 192 groups moved (two copies each, 62 pairs bit-identical), 130 unmoved (130 never routed to), 0 other; unmoved copies identical to snapshot 124 of 124; distinct W_gate matrices 254 (expected 192 if the symmetry held, max 768); cpu, 6 threads, 5.326 s for 200 carried updates
```

Slot `j` in the patterns means expert `e + j * 96`, so `0 1` is the parent itself and its first copy.

Test knobs (environment): `KE2_GROWTH_OLD`, `KE2_GROWTH_NEW` (defaults 96, 384), `KE2_GROWTH_D_MODEL`,
`KE2_GROWTH_HIDDEN`, `KE2_GROWTH_BLOCKS`, `KE2_GROWTH_STEPS` (carried updates in the end-to-end test, default 5),
`KE2_V5_REVIEW_T05` (review checkout instead of the pin).

Lint and format, our files only (never `v5_pin/`), with the lab config:

```bash
uvx ruff@0.14.2 check --config teams/04-ke2/src/ruff.toml teams/04-ke2/expert_growth/*.py teams/04-ke2/tests/test_expert_growth.py
uvx ruff@0.14.2 format --check --config teams/04-ke2/src/ruff.toml teams/04-ke2/expert_growth/*.py teams/04-ke2/tests/test_expert_growth.py
```

Pin integrity: `shasum -a 256 teams/04-ke2/expert_growth/v5_pin/v5/optim/*.py` must match `v5_pin/PIN.json`
(`test_pinned_source_matches_pin_json` checks the same thing).
