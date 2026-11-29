# Current screen, defensible claims and failures

## Current follow-up: evidence pending

The [four-stage shared-channel study](FOUR_STAGE_SHARED_CHANNEL_STUDY.md) is the
current candidate. It keeps all stages below 100M parameters and restores the
fixed/domain-selected shared-channel and family-protection questions. Local
checks pass; corrected GPU qualification receipts and overnight results are
pending. The claims below concern the previous completed screen only.

## Previous completed experiment

Two seeds (1234/1235), lab model/KAS V2, pinned tokenizer/data/held-out artifacts,
FP32, sequence 2048, batch 2, microbatch 1. Dense source: about 1M loss targets.
Each continuation: about 200k, rounded to complete batches. Twelve stage/arm
choices per seed give 24 completed receipts. Models: 52.63M dense, 52.67M MoE,
73.15M depth-grown, 115.69M expanded. Official held-out scoring covers 1,059 docs,
15 slices and 3,775,551 original UTF-8 bytes. No large target model was trained.
See [RESULTS.md](RESULTS.md) for seed-level graphs and tables.

## Claim ledger

| We can claim now | Evidence boundary: we cannot claim |
|---|---|
| Destination keys/roles and model/optimizer transfer are implemented and tested | Every growth operator preserves the model function, or every unsupported architecture can be converted |
| Copy-reference equivalence holds in the stated untrained CPU diagnostic | Partitioned sparse upcycling or fixed-top-k cloning is function-preserving |
| Terminal-preserving depth beats interior-ending depth by 0.021330/0.018817 BPB in this screen | Terminal mapping always wins, or adding depth always beats continuing the smaller model |
| Expert expansion beats depth continuation by 0.017206/0.006899 BPB | Expansion is a practical win regardless of the 14%-15% throughput cost, memory increase and failed balance |
| Re-warm and expert perturbation have mixed effects across two seeds | A universal warm-up rule or perturbation setting has been identified |
| Sampled expanded loads reach 8x even share and up to 14 zero-token experts per layer | Routing is healthy; experts are permanently dead; the cause is proven to be sibling-family collapse |
| Eight trained-endpoint six-update SIGKILL continuations match recorded final state hashes | The historical training trajectory was interrupted/replayed, every conversion is hard-kill safe at target scale, or distributed recovery is validated |
| Main and exact #919 selected checkpoint/guard tests pass on the specified Kaggle runtime | Every runtime, the complete trainer or every FSDP/world-size configuration is certified |
| Our design sketches distribute expert counts evenly across eight GPUs | A1/B3 fit memory, meet throughput gates or are approved production configurations |

The trained upcycle partitions dense FFN width1536 into eight inherited width192
experts, top-2, with no shared expert. It reduces active FFN work. The dense/MoE
pair is not an equal-active-parameter architecture-discovery comparison. The
copy-reference mechanics diagnostic is a different operator; do not conflate it
with the trained partitioned upcycle. The initial router is an explicitly recorded
new role; expert matrices inherit trained weights rather than random initialization.

## Where the current screen fails or remains weak

| Item | Current finding | Consequence / next action |
|---|---|---|
| Router acceptance | 8x exceeds the brief's 5x line on both seeds | No-go for recommending this expanded routing recipe; test protection from #892 after persistence proof |
| Token protocol | 200k continuation targets versus required 100M-500M per growth step | Screening only; declare compute shortfall; a 1M follow-up would still be screening |
| Model-size protocol | Expanded screen is 115.69M, above 100M | Preserve old run; use the separate 89.70M final shape for new compliant-size comparisons |
| Source maturity | Dense source trained for only 1M targets | Cannot infer behavior after mature pretraining or eventual growth superiority |
| Family diagnostics | No joint top-k parent-family/co-selection trace | Individual expert imbalance does not establish its family-level mechanism; add this measurement before the protected-routing pair |
| Recovery curves | Current figures show final BPB, not a predeclared held-out recovery-time study | Do not claim fastest recovery or crossover token count; predeclare intermediate evaluation points and their cost for the next pair |
| Precision metadata | Frozen acceptance text says BF16 while resolved configs use FP32 | Retain erratum; do not edit frozen run or report it as BF16 |
| Production constraints | B3 remains above requested active ratio and lacks memory fit proof | Resolve with design/memory owners before a main-run recommendation |

Observed maxima are sampled, not an assertion that every layer fails at every
update. Paired quality effects are preliminary; two seeds do not establish a
stable ranking or statistical significance. Negative findings are results.

## What we deliver and what remains

Delivered: conversion pipeline, explicit depth/parent maps, strict loading,
optimizer-state policy, two-seed screen, measured step rate/memory/optimizer share,
negative router evidence, selected checkpoint qualification, trained-endpoint
engineering recovery, figures/tables and proposed target paths.

Required unfinished evidence: compliant full-budget comparisons; a usable
post-expansion routing policy; production-stage placement/fit and architecture
constraints. Protected-window CPU resume is now reported in #892 at 3f741ca6; our GPU and trained post-growth comparison remain unqualified. Historical-trajectory,
mid-conversion trained kill recovery and complete-trainer/distributed guarantees
are not substituted by the bounded continuation test. Additional LightningLM
features are classified in [LIGHTNINGLM_SCOPE.md](LIGHTNINGLM_SCOPE.md), not silently
added to this experiment or claimed as implemented.
