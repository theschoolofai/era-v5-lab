# Review checklist, integration and reproduction

<a id="review-readiness"></a>
<a id="review-readiness-dt3-review-checklist-and-evidence-map"></a>
## DT3 review checklist and evidence map

Status: 2 December 2026. #897 contains the study/evidence; [#1137](https://github.com/theschoolofai/era-v5-lab/pull/1137) contains the merged implementation. Merge does not turn the short screens into a validated learning-rate or production recipe.

<a id="review-readiness-dt3-deliverables-supplied"></a>
### DT3 deliverables supplied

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
| Kill/resume at every stage | Principal mechanisms covered | [Trained recovery](RECOVERY_EVIDENCE.md#trained-recovery-results), twelve scoped transition records and [four-stage synthetic GPU recovery](RECOVERY_EVIDENCE.md#current-runtime-gpu-results). Not every arm/map, DCP or distributed case is certified. |
| Say how every stage maps onto eight GPUs | Mapping delivered | [Actual small-lineage and target-stage placement](DT3_DELIVERY.md#6-eight-gpu-placement-at-every-target-stage), [calculator/table](target_planning/TARGET_GROWTH_PATHS.md). DP8/EP8 are proposed placements; EP8 execution is not implemented or demonstrated. |
| LR reset/re-warm contribution to #893 | Completed early screens | [Run 1/3 handoff](LR_RESET_HANDOFF.md), [Run 3 tables/graphs](RUN3_LR_RESULTS.md). Mixed rankings; 5% remains a reference, not an optimum. |

<a id="review-readiness-evidence-and-integration-checks-completed"></a>
### Evidence and integration checks completed

| Check | Recorded result |
|---|---|
| Run 1 result lineage | 24 original completion records, frozen study and matched result tables retained; originals indexed by path/hash |
| Run 2 ledger | 20 continuations, 55,030,260 aggregate targets, 345 recorded checks; all twenty returned checkpoints verified within their declared full/model-only scope |
| Run 3 LR audit | Six runs, 16,507,212 aggregate targets, 12,400 audit checks and separate initializer/final-state verification |
| Current synthetic GPU recovery | Two free GPU seeds, four stages each, 132 reported checks and eight audited SIGKILL receipts; utilization sampling reported separately |
| Evidence cleanup | Default audit checks retained records only (`archived_payloads_verified: 0`). Original archive bytes require `--verify-archive-source`. Display-redaction provenance is recorded separately. |
| Final implementation integration | #1114/#1116/#1117/#1118/#1119 merged into #1137. CPU G5: 640 passed, 16 skipped, 125 subtests; G10: 41 passed. See [integration scope](REVIEW_AND_REPRODUCTION.md#native-integration). |

<a id="review-readiness-genuine-validation-limits"></a>
### Genuine validation limits

These are not old build/dependency waits and must not be marked complete by documentation alone.

| Limit | Current statement |
|---|---|
| Protocol exposure | Each growth step requires 100M-500M tokens. Our scientific screens are below it. |
| Routing quality | All final Run 2 policies fail concentration acceptance. DT4 owns tuning; DT3 retains the failed gate. |
| Target feasibility | Memory/placement are estimates; no executed eight-GPU fit, target throughput or distributed recovery claim. |
| Additional repair | Interior-terminal repair is a proposed follow-up, not a trained result. |
| Recovery breadth | Real-shard loader/DCP, C/D family-distinct GPU replay and arbitrary interruption/publication cases remain outside the scoped proofs. |
| Idle attribution | Runs 1-3 have no direct idle measurement. Later synthetic GPU utilization samples give coarse zero-utilization intervals, not causal wait attribution. |

<a id="review-readiness-review-status"></a>
### Review status

The dependency waits for #906/#991/#1006/#893 and the five follow-ups are closed. No new broad run is needed to explain the proposal. TSAI's review determines acceptance and any further evidence required; earlier approach comments are not approval.

**Plans do not state a production model scale.** This remains a **proposed solution, to be tested to TSAI's protocol at the production scale TSAI sets**.

<a id="native-integration"></a>
<a id="native-integration-implementation-integration-and-evidence-scope"></a>
## Implementation integration and evidence scope

Historical integration checks from 1 December 2026 follow. This evidence PR does not modify the shared trainer. The implementation is [#1137](https://github.com/theschoolofai/era-v5-lab/pull/1137), subsequently merged on 2 December. The test counts below remain bound to their recorded pre-merge source.

<a id="native-integration-current-integration"></a>
### Current integration

Commit `3fc18adf` incorporates main `71604c484921255b1083014e9e2ecb6cfd0563c3` with normal merges, retaining the original command/import layout. It includes all five follow-ups:

| Follow-up | Preserved behavior |
|---|---|
| #1114 | Attention-score tracking is screen-only and off by default |
| #1116 | Leak checks cover the actual scored held-out file; preparation passes its hash |
| #1117 | Shared dropout mask across chunks, BF16 support and budget-based automatic head sizing |
| #1118 | Reports generate gate records; next-stage request checker reruns gates and refuses missing/stale/edited/FAIL/PENDING records, subject to the explicit lead/TSAI override contract |
| #1119 | Upstream rank-stream interface; native trainer and preparation retain their single-process limits |

The upstream report/gate/loader implementations are consumed rather than duplicated. Shared MoE.forward stays unchanged from main; growth-specific behavior is opt-in. Shape-based Muon/AdamW policy remains.

<a id="native-integration-final-cpu-checks"></a>
### Final CPU checks

- Complete G5 suite: **640 passed, 16 skipped, 125 passing subtests**.
- G10 route replay: **41 passed**.
- Commands and interpretation are recorded in #1137's `harness/GROWTH_IMPLEMENTATION.md`.

These validate the integrated CPU paths. They do not upgrade old GPU or scientific results to this revision, certify every optional hardware path, or constitute TSAI approval.

<a id="native-integration-recorded-runtime-evidence"></a>
### Recorded runtime evidence

[Trained recovery](RECOVERY_EVIDENCE.md#trained-recovery-results) and [tiny synthetic GPU recovery](RECOVERY_EVIDENCE.md#current-runtime-gpu-results) retain their original runtime/source scope. They are distinct from the final main-integration checks above. Native serialization and the G7 DCP/distributed path are not interchangeable claims.

The pre-split tree and every run's finer source/package pins are described in [REPRODUCTION_SCOPE.md](REVIEW_AND_REPRODUCTION.md#reproduction-scope). Exact older integration notes and dependency failures remain at [the immutable pre-cleanup snapshot](https://github.com/udisinghania/era-v5-lab/blob/c8b210715620fc143a6cd83f4ad6354bc991788d/teams/05-architecture/lab5/growth/NATIVE_INTEGRATION.md). Do not replay old bundles on arbitrary current source or treat their failed/passing tests as current statuses.

<a id="native-integration-remaining-boundaries"></a>
### Remaining boundaries

Protocol-length quality, routing health, interior-terminal repair quality and actual target execution remain unvalidated. The original source/role/load requirements remain part of the recipe. Plans do not state a production model scale; recommendations are a proposed solution, to be tested to TSAI's protocol at the production scale TSAI sets.

<a id="reproduction-scope"></a>
<a id="reproduction-scope-evidence-and-implementation-boundary"></a>
## Evidence and implementation boundary

TSAI requested separation of the study/evidence from trainer edits in [review 6119856996](https://github.com/theschoolofai/era-v5-lab/pull/897#pullrequestreview-6119856996).

<a id="reproduction-scope-this-pr-study-and-evidence"></a>
### This PR: study and evidence

#897 retains reports, measured records, figures, independent analysis/plotting tools, target arithmetic and archived launch notebooks. It adds no shared trainer/model/config/data changes and no training/checkpoint growth operators to main. Code behavior described in the reports is the behavior of the recorded source revisions, not an implementation approval or new main capability.

The separate implementation branch is `g5-lab5-growth-implementation`; its local checkout is isolated from this evidence branch. It now includes all five merged follow-ups. The final main merge is `3fc18adf`; CPU validation records 640 passes, 16 skips and 125 subtests, plus 41 G10 passes. The earlier split-only checks below are historical. No earlier approach comment is treated as implementation or LR approval.

<a id="reproduction-scope-reproduce-against-recorded-code"></a>
### Reproduce against recorded code

The complete pre-split tree is preserved at **`1bf32c34456c6a5c7a9256f8c42026a579d31e16`** ([source snapshot](https://github.com/udisinghania/era-v5-lab/tree/1bf32c34456c6a5c7a9256f8c42026a579d31e16)). Individual runs retain their finer original code/package pins, which take precedence for exact replay. Do not regenerate a frozen experiment package from the current evidence-only branch.

To inspect the complete pre-split implementation without replacing this checkout:

```sh
git worktree add --detach ../g5-growth-recorded-source 1bf32c34456c6a5c7a9256f8c42026a579d31e16
```

Use a fresh destination. The individual run guides name saved input/checkpoint archives and their hashes; tensor/data files are not in this evidence PR. Run 3's checkpoint verifier intentionally loads the harness from the supplied saved output bundle, not from this evidence-only branch. The CPU-only auditors and plotting tools that do not import the trainer can run here with their documented dependencies.

Historical integration and recovery results remain scoped to their original revisions. The split does not rerun, improve, or reinterpret the experiments. Protocol exposure remains unmet, routing remains a failed gate, and target placement remains a proposed estimate.

<a id="reproduction-scope-split-verification"></a>
### Split verification

At the initial split, the evidence checkout passed seven tool tests and verified 25 archived dependency records. All relative document file links resolve. The separate original-baseline implementation passes 73 focused tests and 37 subtests; this is not a compatibility claim against the newer main before rebase. No training was rerun for the split.

<a id="reproduction-scope-reviewer-cleanup"></a>
### Reviewer cleanup

The review tree retains the core source tables, audits, actual recovery proofs and PNG figures. [ARCHIVE_INDEX.md](ARCHIVE_INDEX.md) identifies optional historical material at its immutable source. All 24 completion records remain in one indexed collection, with every field checked against its exact original JSON. No numerical result or notebook contents changed.

<a id="reproduction-scope-display-only-redactions"></a>
### Display-only redactions

Hardware labels, contributor names and two personal paths in selected JSON records and archived notebooks were redacted for review; these files are display copies, not byte-identical run artifacts. [ARCHIVE_INDEX.json](ARCHIVE_INDEX.json) records original and displayed file hashes. Recorded identity hashes, receipt seals and checkpoint hashes still refer to the original artifacts. No new training or new measurement is implied. The Run 1 LR auditor checks the original manifest bytes from the recorded Git source, then verifies that the displayed manifest differs only in GPU/owner display metadata. That source commit must exist locally; no implicit fetch occurs. Notebook reproduction from a display copy is not an exact-source replay.
