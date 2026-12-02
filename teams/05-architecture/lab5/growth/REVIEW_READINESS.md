# DT3 review checklist and evidence map

Status: 1 December 2026. #897 contains the study/evidence; [#1137](https://github.com/theschoolofai/era-v5-lab/pull/1137) contains the implementation and is ready for review. Neither status means TSAI has accepted the implementation or a learning rate.

## DT3 deliverables supplied

Each row says what exists and the limit of the evidence. These are submission checks, not production acceptance gates.

| Brief requirement | Status | Evidence and boundary |
|---|---|---|
| Read LightningLM and design the growth recipe | Delivered | [Study and source attribution](GROWTH_STUDY.md); [exact recipe](DT3_DELIVERY.md). Prior methods and local adaptations are distinguished. |
| Path from a small dense model to each target MoE | Delivered as a proposal | [Target-stage paths](DT3_DELIVERY.md#5-our-proposed-shared-expert-paths-to-both-target-scales). Shared variants are separately counted; B3 misses the active band/FP32 fit. Targets originate in the brief/#906, not a production-scale decision. |
| Upcycle inherited FFNs; clone/perturb, never random experts | Implemented and screened | [Conversion contract](DT3_DELIVERY.md#dense-ffn-to-experts). Trained channels are inherited; new router initialization is declared separately. No whole-function-preservation claim. |
| Grow depth and test candidate maps | Measured short screens | Run 1 tests three maps; Run 2 tests terminal/interior within each sharing branch. [Methods](GROWTH_STUDY.md), [results and plots](RESULTS.md). Rankings are not universal. |
| Explain an interior-ending winner/head interface | Handling procedure delivered | [Decision and proposed revalidation](DT3_DELIVERY.md#if-the-interior-ending-candidate-wins). The continuation head is trainable; optional terminal-repair quality has not been tested. |
| Grow experts | Implemented and screened | Trained 8-to-16 expansion with explicit parent/child maps and protection windows. Larger factors remain proposed. |
| Expand by role, not shape; strict target loading | Implemented with recorded checks | [Role/state contract](DT3_DELIVERY.md#strict-loading-lr-and-ordinary-resume); [checkpoint audit](evidence/run2-study/checkpoint-verification.json). Integrity is distinct from quality. |
| Kill/resume at every stage | Principal mechanisms covered | [Trained recovery](TRAINED_RECOVERY_RESULTS.md), twelve scoped transition records and [four-stage synthetic GPU recovery](CURRENT_RUNTIME_GPU_RESULTS.md). Not every arm/map, DCP or distributed case is certified. |
| Say how every stage maps onto eight GPUs | Mapping delivered | [Actual small-lineage and target-stage placement](DT3_DELIVERY.md#6-eight-gpu-placement-at-every-target-stage), [calculator/table](target_planning/TARGET_GROWTH_PATHS.md). DP8/EP8 are proposed placements; EP8 execution is not implemented or demonstrated. |
| LR reset/re-warm contribution to #893 | Completed early screens | [Run 1/3 handoff](LR_RESET_HANDOFF.md), [Run 3 tables/graphs](RUN3_LR_RESULTS.md). Mixed rankings; 5% remains a reference, not an optimum. |

## Evidence and integration checks completed

| Check | Recorded result |
|---|---|
| Run 1 result lineage | 24 original completion records, frozen study and matched result tables retained; originals indexed by path/hash |
| Run 2 ledger | 20 continuations, 55,030,260 aggregate targets, 345 recorded checks; all twenty returned checkpoints verified within their declared full/model-only scope |
| Run 3 LR audit | Six runs, 16,507,212 aggregate targets, 12,400 audit checks and separate initializer/final-state verification |
| Current synthetic GPU recovery | Two free GPU seeds, four stages each, 132 reported checks and eight audited SIGKILL receipts; utilization sampling reported separately |
| Evidence cleanup | Default audit checks retained records only (`archived_payloads_verified: 0`). Original archive bytes require `--verify-archive-source`. Display-redaction provenance is recorded separately. |
| Final implementation integration | #1114/#1116/#1117/#1118/#1119 merged into #1137. CPU G5: 640 passed, 16 skipped, 125 subtests; G10: 41 passed. See [integration scope](NATIVE_INTEGRATION.md). |

## Genuine validation limits

These are not old build/dependency waits and must not be marked complete by documentation alone.

| Limit | Current statement |
|---|---|
| Protocol exposure | Each growth step requires 100M-500M tokens. Our scientific screens are below it. |
| Routing quality | All final Run 2 policies fail concentration acceptance. DT4 owns tuning; DT3 retains the failed gate. |
| Target feasibility | Memory/placement are estimates; no executed eight-GPU fit, target throughput or distributed recovery claim. |
| Additional repair | Interior-terminal repair is a proposed follow-up, not a trained result. |
| Recovery breadth | Real-shard loader/DCP, C/D family-distinct GPU replay and arbitrary interruption/publication cases remain outside the scoped proofs. |
| Idle attribution | Runs 1-3 have no direct idle measurement. Later synthetic GPU utilization samples give coarse zero-utilization intervals, not causal wait attribution. |

## Review status

The dependency waits for #906/#991/#1006/#893 and the five follow-ups are closed. No new broad run is needed to explain the proposal. TSAI's review determines acceptance and any further evidence required; earlier approach comments are not approval.

**Plans do not state a production model scale.** This remains a **proposed solution, to be tested to TSAI's protocol at the production scale TSAI sets**.
