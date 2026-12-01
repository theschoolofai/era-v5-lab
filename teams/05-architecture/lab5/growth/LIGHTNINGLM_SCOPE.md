# LightningLM: what DT3 adopts, changes or leaves separate

Reference: [LightningLM V4 report](https://arxiv.org/html/2606.07404), especially
sections 4, 5, 7 and 9. This is a method/implementation map, not a claim to replicate
the report's complete system or to reproduce its measured gains.

| Principle / technique | Our implementation and evidence | Status / ownership boundary |
|---|---|---|
| Trained FFN inheritance | Run 1 partitions width1536 into 8x192 routed experts; Run 2 adds inherited width-256 shared channels | Run 1 has no shared expert; Run 2 has one always-on shared expert. Neither reproduces the complete report recipe |
| Depth mapping and terminal/head interface | Run 1: three maps, terminal wins this comparison; Run 2: terminal/interior outcomes are mixed | Implemented and screened; no universal winner claim |
| Target-keyspace transfer | Destination schema, roles, shapes, buffers and strict load checks | Implemented; full-scale sharded loading not demonstrated |
| Clone, perturb, protect | Uniform expert cloning and seeded perturbation screened | Clone/perturb and temporary protection are integrated in Run 2; all final policies fail routing concentration. Native GPU window replay is separately scoped |
| Role-aware expansion | Experts/router mapped explicitly; head and other roles not expanded by matching shape | Implemented; auxiliary architectures outside declared roles are rejected |
| Optimizer and resume discipline | TSAI shape-based hybrid, recorded transfer policy and bounded recovery | Used; optimizer policy follows TSAI rather than the report's optimizer choices |
| Reversible activation stack (section 4) | Baseline `reversible: false`; model has no reversible layer implementation | Not used in Runs 1–3. A separate bounded local midpoint + KAS V2 smoke test passed correctness checks and measured a context-dependent memory/time tradeoff; growth integration is deferred. See [the feasibility side note](GROWTH_STUDY.md#deferred-memory-option-reversible-midpoint-computation). The G6 config guard (#856) was not changed; midpoint computation changes the backbone, not a growth-script toggle |
| DroPE recalibration (section 5.3) | RoPE stays unchanged throughout our current comparisons | Not used in DT3. Coordinate stage/LR/reset interfaces with DT5b, context task11, G6 and G9 |
| Longer context | Current sequence remains 2048 | Not tested; schedule/loader/evaluation comes from the sequence/context lanes |
| Multiple residual/mixed streams | Existing lab stack kept | DT5 residual-stream study, not an implicit DT3 feature |
| TQP/quantized base and adapter flush (section 9) | Full FP32 state in screen; no adapter/base flush | Not used; would change trainable state and optimizer/restore semantics |
| Dynamic curriculum | Frozen data order/pool; no mixture transition during a paired arm | Not tested. Loader composition remains cross-team work, not a guarantee inferred from sampler settings |
| Realized composition audit | Token/byte/dedup/source pins exist | A mixture alarm/dashboard and per-batch domain guarantees are not established by our recovery checks |
| Kernel fusion, FP8 and communication overlap | Existing code paths only; rates/optimizer share measured | DT7/8 and G6; not invented or validated by our growth conversion |
| Utility-guided nonuniform cloning | No implementation | Optional later extension; current converter assumes uniform multiplicity, so not a cheap configuration switch |

## Interfaces to specify without duplicating other tasks

A positional/context change needs its own stage identity, remaining token budget,
learning-rate schedule, loader sequence/batch settings and G9 evaluation contract.
Do not combine it with a depth/expert/LR comparison and then attribute the result
to one variable. Preserve the owner-provided fraction, recalibration budget and
rate once agreed; DT3 does not invent those values as if they were measured.

Reversibility means reconstructing activations in backward; it is different from
being able to resume a checkpoint. It trades stored activations for recomputation
and must be compatible with routing randomness and sharding. Our successful
SIGKILL comparisons do not demonstrate reversible computation. These runs do not enable reversible training; separate feasibility prototypes do not establish support for the recorded experiment.

Treat a curriculum change, context change, new precision or quantized-state
transition as a new experimental boundary requiring validation and manifest pins.
Retain the original source checkpoint and record how new state is initialized.
No report-level throughput/memory saving is transferred to our hardware.

## Resource estimates: transparent assumptions, not measurements

For predominantly 2D FP32 parameters with one gradient and one Muon momentum
buffer, the dominant training-state floor is approximately **12 bytes/parameter**:
4 weight + 4 gradient + 4 momentum. AdamW's 1D moments, fixed tables, activations,
workspace, communication, temporary copies and allocator headroom add to it.
This ideal floor assumes perfect eight-way sharding and no replication.

| Generic total size | Dominant state/node | Ideal state/GPU, eight ways | Implication |
|---|---:|---:|---|
| 30B | 360 GB | 45 GB | Remaining space must cover every omitted term; not a fit proof |
| 100B | 1,200 GB | 150 GB | Reversibility alone cannot make FP32 resident state fit 8x80GB |

Units above are decimal GB. BF16 compute alone does not reduce FP32 resident
weights/gradients/momentum. Offload or state/precision changes need an explicit
TSAI/G7/G6 decision and measurement. Reversibility targets activation memory,
not the parameter-state floor. Do not assert a percentage memory saving or runtime
penalty without profiling the actual supported implementation.

A payload storing FP32 weights plus one dominant momentum buffer is roughly
8 bytes/parameter before metadata and extra states: about 240GB at 30B and 800GB
at 100B. This is an order-of-magnitude disk/write estimate, not a measured format
size, stall time or distributed checkpoint guarantee. Exclude gradients only
when the checkpoint writer demonstrably does so.

For any proposed recalibration or longer-context stage, use
`training seconds = loss targets / measured useful targets per second` on that
exact model/length/precision. Add measured evaluation/startup/write/idle time.
For g concurrent GPUs at aggregate rate R, GPU-hours are `g * targets / R / 3600`.
No DroPE rate or context-length multiplier has been measured here. Dense attention
compute may grow faster than linearly with length; projection/FFN work and kernel
memory behavior differ. Do not multiply the current 2048-token rate blindly.

The historical Run 1 rough planning interval (716-1139 useful targets/s) imply around
24-39 GPU-hours per 100M targets, training-step time only. A 1M pair/two seeds is
4M targets, roughly 1.0-1.6 GPU-hours before evaluation, but this is a planning
range from different stage shapes, not a measured follow-up. The full eleven-arm,
two-seed continuation matrix is 2.2B targets, roughly 537-854 GPU-hours plus
source work and omitted costs. Freeze fewer targeted comparisons only after an
allocation decision; do not describe reduced exposure as budget compliance.

See [current dependency register](OPEN_PR_DEPENDENCIES.md) for current integration; these historical resource estimates are not new measurements.
