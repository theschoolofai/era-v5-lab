# Current-runtime GPU recovery results

1 December 2026. Tiny synthetic engineering qualification, not growth-quality evidence.

## Recovery result

Both seeds (1234/1235) pass dense, inherited shared-expert upcycle, depth growth and 8-to-16 expert growth on free GPU, PyTorch 2.11.0+cu130 / CUDA 13.0, FP32. The returned records report **132 passing checks across eight stage/seed cases**.

Every stage has a recorded SIGKILL return code of -9 after a native checkpoint at update four. Baseline and resumed runs finish at update eight with matching final-model summaries. Each MoE pause is inside the six-update routing window; the routing/loss/RNG/optimizer/data-position checks report exact continuation and ordinary routing resumes after the window. Nonzero Muon state at interruption is exercised.

The local audit verifies the expected source-manifest hash, all stage/check records, eight kill receipts, update/window boundaries and independent agreement of baseline/resumed final-model summary hashes. Native tensor payloads are not in this compact ZIP, so the local audit does not independently recompute their contents.

## Sampled GPU zero-utilization intervals

| GPU | Covered sampled seconds | Estimated zero-utilization seconds |
|---|---:|---:|
| 0 | 114.781 | 88.596 |
| 1 | 114.781 | 84.222 |

There are 110 sampling observations and zero reported probe errors. Local recomputation matches the returned arithmetic. Intervals over three seconds are excluded. These are coarse interval estimates from approximately one-second sampling over the entire qualification, including subprocess startup, CPU conversion, evaluation and checkpointing. They do not identify the cause of each wait, quantify exact GPU idle, or describe training-only utilization. They cannot be transferred to Runs 1-3.

## Evidence and boundaries

- [Audited receipts and source/archive hashes](evidence/current-runtime-gpu/verification.json)
- [Raw utilization samples and arithmetic](evidence/current-runtime-gpu/gpu-utilization.json)
- [Qualification scope and launch guide](CURRENT_RUNTIME_QUALIFICATION.md)

The uploaded evidence archive is pinned by SHA256 in verification.json. This closes GPU qualification for the tiny native-checkpoint path and probability-plus-bias window. It does not certify real-shard loader/DCP recovery, family-distinct C/D routing, arbitrary mid-update interruption, publication atomicity, quality at 49M-100M parameters, protocol-length exposure or EP8 execution. Interior-terminal repair remains documented but untrained.
