# KE-gram and depth-attention readiness checks

These files add CPU gates for the KE-gram interface in the public Team 4
review checkout and a standalone depth-attention module because that review
checkout does not contain depth attention. The KE-gram test imports the review
implementation without copying it. The depth-attention class uses the
`DepthAttention(n_layer, width, eps)`, `weights(layer, states)`, and
`mix(layer, states)` interface already used by the lab prototype.
The KE-gram source used for the CPU run was the public review-repo main commit
`f4af28ce7fe3e8423ff41893366d94c6ed4bf0f6`.

The checks accept `ReadinessConfig`; production batch size, sequence length,
width, layer count, vocabulary and dtype can be supplied after the 5 December
briefing. The current production KE-gram settings are order 3, layer `(1,)`,
join `pre_spread`, and `hash_slots=0`. The test also exercises order 2 to cover
the g2/g3 implementation path. This CPU test uses a small synthetic byte table
and checks shape, dtype, finite outputs, document resets and gradients. It is
not a training-quality result or a GPU speed result.
Depth-attention placement is an independent `attention_layer` setting; the
briefing has not supplied that value, so the benchmark requires it explicitly
in the normalized config instead of inferring it from KE-gram placement.

Run from the lab repository root, with the public review checkout available:

```sh
T4_REVIEW_REPO=/path/to/era-v5-review-team-04 \
  python -B -m pytest -p no:cacheprovider teams/04-ke2/tests/test_production_readiness.py -q
```

CPU check output:

```text
...........                                                              [100%]
11 passed in 1.69s
```

The pytest models two independent rank-local generator states and checks that
both ranks draw identical masks and reproduce the mask after generator-state
restore. For an actual two-process collective check, run:

```sh
T4_REVIEW_REPO=/path/to/era-v5-review-team-04 \
  torchrun --standalone --nproc_per_node=2 \
  teams/04-ke2/src/check_rank_mask.py
```

Both processes call the review `KASHead.begin_step(generator)`, then compare
masks with a CPU collective. This verifies identical rank-local RNG state and
mask generation; checkpoint persistence remains the trainer's responsibility.
The two-process launcher still needs a run in the approved distributed runtime;
the local Gloo TCPStore failed before process-group initialization completed.

## GPU timing script

`src/bench_arch_step.py` measures synchronized forward plus backward
for g2, g3, and the selected depth-attention layer. It requires a normalized
JSON object accepted by `ReadinessConfig`, plus a raw byte table whose row and
byte dimensions match it:

```sh
python teams/04-ke2/src/bench_arch_step.py \
  --review-root /path/to/era-v5-review-team-04 \
  --byte-table teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz \
  --config-json /path/to/production-readiness-config.json
```

The timing is a component forward/backward measurement, not a full trainer or
optimizer step. Run it on one available GPU and include the output with the
final production config. The GPU timing has not been run; the PR must say
`needs GPU run`. No GPU number is inferred from CPU timing.
