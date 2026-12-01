# Review readiness: DT3 growth study

**Evidence-only PR after TSAI’s split request.** Trainer edits, growth operators and their tests are separated into `g5-lab5-growth-implementation`. Implementation descriptions and test results below refer to recorded revisions, not code landing in this PR. See [reproduction scope and frozen source](REPRODUCTION_SCOPE.md).

30 November 2026. This is a submission checklist, not production approval.

**Proposed solution, to be tested to TSAI's protocol.** As in approved #892, early screens may support a reviewable proposal when their scope, failed gates and untested components are explicit. The token requirement itself is not claimed met. Approval of #897 remains TSAI's decision.

## DT3 review checklist and file map

Checked boxes mean the document/evidence is supplied, not that every production gate passed. Each item states the experimental boundary. Plans do not state a production model scale: this is a proposed solution, to be tested to TSAI's protocol **at the production scale TSAI sets**.

- [x] **Read LightningLM and explain our growth strategy:** [GROWTH_STUDY.md, source motivations](GROWTH_STUDY.md#1-why-these-operations-and-these-papers) and [DT3 source attribution](DT3_DELIVERY.md#8-source-attribution). These distinguish inherited principles from our local adaptations.
- [x] **Path from dense to each target MoE:** [DT3_DELIVERY.md, section 5](DT3_DELIVERY.md#5-our-proposed-shared-expert-paths-to-both-target-scales). Two independent same-width dense sources and four stages per target; our shared variants are distinct from #906's zero-shared references. B3 misses the requested active band.
- [x] **Clone/perturb trained FFNs, never random experts:** [DT3_DELIVERY.md, dense conversion](DT3_DELIVERY.md#dense-ffn-to-experts). Selected dense channels, scaling and seeded perturbation are explicit; a fresh router is separately declared. Inheritance is not exact whole-function preservation.
- [x] **Test candidate depth maps:** [DT3_DELIVERY.md, mappings](DT3_DELIVERY.md#depth-mapping) and [depth comparison figure](figures/run2/depth.png). Run 1 and Run 2 compare maps with two seeds; outcomes depend on the experiment.
- [x] **Handle a better interior-ending model/head interface:** [DT3_DELIVERY.md, decision and repair](DT3_DELIVERY.md#if-the-interior-ending-candidate-wins). Head revalidation/adaptation is proposed; the terminal-repair follow-up has not run.
- [x] **Grow experts and expand by role:** [DT3_DELIVERY.md, expert growth](DT3_DELIVERY.md#expert-growth-and-protection). Parent/child maps and preserved head/shared/attention roles are specified; 8→16 is measured, larger target factors are proposed.
- [x] **Strict target-key loading and optimizer state:** [DT3_DELIVERY.md, state contract](DT3_DELIVERY.md#strict-loading-lr-and-ordinary-resume), [saved checkpoint verification](evidence/run2-study/checkpoint-verification.json), and [native integration](NATIVE_INTEGRATION.md). Tensor compatibility and integrity do not establish quality.
- [x] **Index kill/resume evidence for every stage:** [DT3_DELIVERY.md, section 4](DT3_DELIVERY.md#4-recovery-evidence-at-every-lineage-stage), [trained recovery results](TRAINED_RECOVERY_RESULTS.md), and [corrected transition qualification](evidence/shared-qualification-v1/README.md). Dense plus principal upcycle/depth/expert mechanisms have recorded proofs; not every arm/map or the newest runtime is individually certified. Run 2 checkpoint hashes are not new kill tests.
- [x] **Eight-GPU mapping at every stage:** [DT3_DELIVERY.md, section 6](DT3_DELIVERY.md#6-eight-gpu-placement-at-every-target-stage). This is the main human-readable placement table: dense DP8, then EP8, experts/GPU and per-stage memory.
- [x] **Reproduce the eight-GPU/parameter arithmetic:** [target table](target_planning/TARGET_GROWTH_PATHS.md), [machine-readable stage/maps/memory](target_planning/target-paths.json), and [calculator](target_planning/build_target_paths.py). Use `separate_shared_variant` rows for our proposal; `reference_zero_shared` rows are comparison references. Memory includes an assumed 20 GB activation allowance and excludes unmeasured scratch/communication. Neither target fit nor EP8 execution is demonstrated.
- [x] **Explain Run 1/Run 2 arms, outcomes and figures:** [GROWTH_STUDY.md](GROWTH_STUDY.md), [RESULTS.md](RESULTS.md), and [Run 2 provenance](evidence/run2-study/provenance.json). No decisive A–D winner; routing-health failure remains visible and DT4 owns remedy tuning.
- [x] **Separate LR handoff and current run:** [LR_RESET_HANDOFF.md](LR_RESET_HANDOFF.md). Run 1 is mixed; Run 3 is complete and audited: six cold-reset warm-up-length runs, with mixed rankings and no proven winner. [Tables and three graphs](RUN3_LR_RESULTS.md) are supplied.

**Eight-GPU estimates are target-stage plans. Our T4×2 experiments run independent seeds and do not implement or prove EP8.** Shared/common tensors are proposed as replicated; routed experts are distributed evenly across the eight GPUs.

### Still open in this review

- [x] Run 3 audit integrated: matching, six completions, LR schedules, endpoint/recovery/routing tables, graphs and checkpoint verification. No consistent winning fraction is inferred.
- [x] Final #1006/#893/#906 merge composed in isolation: baseline 617 passed, 14 skipped, 125 subtests. Growth preparation now consumes the upstream leak-report checker; final follow-up tests are recorded separately.
- [x] Complete tiny current-runtime native GPU recovery: both seeds, four stages, 132 reported checks and eight SIGKILL receipts. See CURRENT_RUNTIME_GPU_RESULTS.md; real-shard loader/DCP recovery remains untested.
- [ ] Validate target placement/memory, routing remedies and protocol-length quality before any production claim. These remain proposed validation, not prerequisites we claim already satisfied.

## Submission and integration status

| Review item | Status and next action |
|---|---|
| Complete DT3 recipe | Written in DT3_DELIVERY.md: inherited dense channels, clone/perturb, depth maps, interior-head handling, expert growth, role/key checks, state and eight-GPU placement. |
| Target source attribution | Brief plus corrected, merged #906 (8e45f2ab). Our always-on shared variants are independently counted; reference designs are not silently edited. B3 misses the active band and FP32 fit. |
| Run 1 and Run 2 findings | Main report, tables and figures exist. Preserve different budgets/packing/geometry; no pooled causal comparison or decisive A–D winner. |
| Input/result verification | Run 2 ledger 345 checks, twenty checkpoint payloads verified, selected repeated endpoint evaluations. Never call these twenty kill tests. |
| Recovery coverage | Two earlier dense records plus twelve transition qualification records. Interior maps, final A/B and newly composed GPU source are not independently certified. |
| LR handoff | Run 1 retained; Run 3 complete (0%/1%/5%, two seeds). Explicit cold reset; 0% lowest mean but paired rankings conflict. Five percent remains a provisional reference only. |
| Routing ownership | DT4 owns tuning. DT3 reports concentration/family failures and keeps progression conditional; no A7x quality claim. |
| Integration/default behavior | Main a485a151 composition: 580 passed, 12 skipped, 125 subtests, including #1084 and ordinary-trainer equivalence. Temporary #1006 stand-in contract checks: 18 passed, two skipped, ten subtests. Cross-team recheck: G10 route replay 41 passes, G9 model/scorer six, selected G7 eight, G8 36. Shared MoE.forward retains main’s source hash; growth runtime is explicit. CPU integration only; no fresh GPU qualification. |
| Loader wiring | #991 merged; #1006 is merged. Borrowed adapter/trainer/progress wiring is excluded from our code commit. Packed preparation explicitly requires #1006; no replacement loader. |
| Precision and systems | FP32 T4 measurements only; EP8/BF16/offload arithmetic is conditional. Direct idle time remains unmeasured. |
| Publishing | The PR description is updated; this linked checklist is the review entry point. Keep commits G5-only and retain the proposed/untested labels. |

## TSAI's earlier review points

- The two target scales come from the brief; #906 supplies worked reference geometries. DT3 proposes a shared growth variant, not production size selection.
- At approach base `8440077f24e89fab7d8baefa86d857ccd8c2978f`, `harness/week2/optim.py`, function `uses_muon`, restricted 2D membership to block matrices. Its docstring stated “The embedding projection, heads and norm gains stay on AdamW.” This is historical evidence of the mismatch, not a statement that it remains on main. Shape grouping and idle-gradient fixes subsequently landed separately; do not reintroduce the old grouping.
- Keep report prose free of em dashes and distinguish recorded histories from current implementation status.
- Each growth step has its own 100M–500M-token requirement. Our 2.75M continuations and the new LR screen remain below it; all recommendations retain the proposed-solution label.

## Run 3 evidence accepted and interpreted

- [x] Six completed runs, one initializer per seed, identical prefix/exposure plans and the three actual schedules verified. All initial optimizer groups are empty by declared policy.
- [x] Actual warm-up updates/targets, official held-out denominators, initial/final/recovery BPB, clipping, sampled routing, throughput, peak memory and time-weighted optimizer share recorded.
- [x] Both seeds and all failures reported. Rankings conflict; no optimal fraction claimed. Five percent is retained as the predeclared reference.
- [x] Compact hash-pinned records, reproducible tools, paired tables and three PNG/SVG figures included in [RUN3_LR_RESULTS.md](RUN3_LR_RESULTS.md).

Remaining gaps are final dependency composition, fresh integrated-runtime GPU recovery if commissioned, target estimates/fit, routing health and protocol exposure. Run 3 does not close those gaps.

No new broad growth experiment is needed merely to write a complete proposal. Fresh qualification, longer exposure and target execution remain separate future checks.

## Current merged interfaces

Packed preparation requires `--leak-check` and validates Data A coverage through the upstream checker. Historical screens are not retroactively certified. Attention-score tracking remains screen-only and off by default. Automatic gate checking with blocked next-stage production requests remains a follow-up, not an implemented claim.

## Current-runtime qualification handoff

[Qualification scope and launch guide](CURRENT_RUNTIME_QUALIFICATION.md): both seeds pass all four synthetic stages on CPU (132 checks). The hash-verified T4 x2 notebook completed on both seeds, with 132 reported passing checks and audited utilization logging; native checkpoints, real-shard loader recovery and DCP remain distinct scopes. Interior-terminal repair remains a documented, untrained proposal.

## Current-runtime GPU qualification, 1 December

[GPU recovery results](CURRENT_RUNTIME_GPU_RESULTS.md) supersedes earlier pending-GPU notes for the tiny native synthetic fixture only: both seeds pass four stages, with 132 reported checks and eight audited SIGKILL receipts. Sampled zero-utilization intervals are reported with their limits. Real-shard loader/DCP, C/D family-distinct replay, interior-terminal repair quality and production-scale execution remain unvalidated. Earlier trained recovery evidence keeps its original scope.
