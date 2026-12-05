# DT3: growth strategy, measured evidence and proposed target paths

**Evidence-only PR after TSAI’s split request.** Trainer edits, growth operators and their tests are separated into `g5-lab5-growth-implementation`. Implementation descriptions and test results below refer to recorded revisions, not code landing in this PR. See [reproduction scope and frozen source](REVIEW_AND_REPRODUCTION.md#reproduction-scope).

Status: 1 December 2026. Owner: @udisinghania. Scope: Design Task 3 and the agreed LR reset/re-warm slice of #893.

**Proposed growth solution, to be tested to TSAI's protocol.** Concrete components were evaluated in two-seed short screens. Run 2 has 2.75M requested targets per continuation, below the prescribed 100M-500M tokens for each growth step. All final policies fail the observed routing-concentration check. Target placement and fit are estimates, not executed distributed training.

## 1. Requirement-to-deliverable map

| Instruction | Delivered component | Evidence and limit |
|---|---|---|
| Read LightningLM and invent a growth strategy | Inherited four-stage lineage, controlled shared-channel selection and family-protection hypotheses | Adaptations, not a claim to have invented cloning or stochastic routing |
| Small dense model to each target MoE | Separate same-width A1/B3 stage paths below | Model shapes originate in the brief and DT1/2; final production size remains TSAI's decision |
| Upcycle FFNs; clone/perturb, never random experts | Trained dense-channel inheritance and seeded perturbation; one always-on shared expert | New router initialization is declared separately; selected-channel conversion is not function preserving |
| Grow depth and test mappings | Terminal/interior candidates trained in both branches, two seeds | Outcomes are mixed; no universal mapping winner |
| Better loss ending on an unfamiliar layer | Explicit decision and optional repair protocol below | Initial copied-head mismatch is a hypothesis; the head is trainable during continuation |
| Grow experts | Trained 8→16 expansion, explicit parent map | Different target expansion factors require separate validation |
| Expand by role, not shape | Named routed expert/router transformations; unchanged roles copied | Shared, attention and head tensors are not expanded merely because dimensions match |
| Strict key check | Target-driven tensor mapping, key/shape/dtype/finite checks, strict loading and receipts | Saved-artifact integrity verified; compatible tensors do not prove quality |
| Kill/resume at every stage | Earlier dense recovery plus corrected upcycle/depth/expert qualification | Stage-level coverage is not exhaustive arm/map coverage or new-main GPU qualification |
| Eight-GPU mapping at every stage | DP8 seed and proposed EP8 stage tables below | No EP8 token exchange, target throughput or target distributed recovery was executed |

## 2. The measured four-stage lineage

| Stage | Model | Stored parameters | Transition |
|---|---|---:|---|
| 1 | 8 layers, width 768, one FFN of width 1536; functionally dense | 52,628,257 | Reuse a genuinely trained, seed-matched source of approximately 1M targets |
| 2 | 8 routed experts, top-2, width 160; one shared expert of width 256 | 52,671,265 | Inherit dense channels; compare fixed and informed shared selection |
| 3 | 10 layers; same expert geometry | 62,910,241 | Compare terminal-ending and interior-ending maps |
| 4 | 16 routed experts, top-2; shared expert retained | 92,462,881 | Clone/perturb parents and compare family protection |

All stages use FP32, GQA 12 query / 4 KV heads at head dimension 64, KAS v2, sequence length 2048, and the same official held-out bytes. The dense source is reused, not retrained separately for each final policy.

### Shared inheritance and the four policies

| Policy | Shared selection at Stage 2 | Final-stage sampling window |
|---|---|---|
| A | First 256 trained dense channels per layer | Probability-plus-bias sampling |
| B | Training-calibrated cross-domain selection of 256 channels | Same sampling |
| C | Same trained fixed-shared parents as A | Sampling constrained to distinct ancestral families |
| D | Same trained informed-shared parents as B | Same family constraint |

All policies have an always-on, trainable shared expert and a protected sampling window. A/B are not unprotected controls. A/C share the same numeric expert-expansion initializer; B/D likewise. Evaluation and post-window training use the ordinary routing path.

The informed selector measures mean absolute SwiGLU activation times down-column norm, normalizes per layer/domain, then selects channels with the largest minimum normalized contribution across domains. Calibration uses frozen training-only windows from code, English, Indic, math and science; held-out data is forbidden. This is a contribution proxy, not causal importance or proof of common knowledge.

### Twenty continuations, not twenty independent algorithms

Each row below runs for both seeds 1234 and 1235: ten continuations per seed, twenty in total. Every continuation requests 2.75M scored targets, rounded to complete batches.

| Job per seed | Trained parent | Role |
|---|---|---|
| upcycle-fixed / A | Dense source | Fixed shared selection |
| depth-terminal-fixed / A | Trained fixed upcycle | Principal depth path |
| depth-interior-fixed / A | Same fixed upcycle | Diagnostic depth comparison |
| experts-fixed / A | Trained fixed terminal-depth parent | Final A |
| experts-fixed / C | Same parent and initializer as A | Final C |
| upcycle-informed / B | Same dense source | Informed shared selection |
| depth-terminal-informed / B | Trained informed upcycle | Principal depth path |
| depth-interior-informed / B | Same informed upcycle | Diagnostic depth comparison |
| experts-informed / B | Trained informed terminal-depth parent | Final B |
| experts-informed / D | Same parent and initializer as B | Final D |

## 3. Exact growth operations and state handling

### Dense FFN to experts

Divide the trained 1536-channel FFN into eight contiguous partitions of 192 channels; retain the first 160 channels of each partition for the routed branches. Transfer matching gate/up rows and down columns together. The audited reference mapping multiplies routed down projections by eight. Apply relative-RMS expert perturbation 0.01 using seed `seed+200000`; declare a fresh router with standard deviation 0.01 separately from inherited experts.

Copy the shared expert's selected gate/up/down channels directly from the trained dense source without shared-weight perturbation. The width-256 branch does not copy the complete width-1536 dense FFN. Shared/routed channels can overlap, and their outputs are additive: claim inheritance, not exact preservation of the parent function.

### Depth mapping

- Terminal: `[0,1,2,3,4,5,6,7,6,7]`.

- Interior: `[0,1,2,3,4,5,6,7,0,1]`.

Both preserve the original eight layers and add two copied positions. Preserve final norm/head roles. Copy eligible original optimizer state; reset momentum for newly repeated copies according to the receipt. Do not decide transfers solely from equal tensor dimensions.

### If the interior-ending candidate wins

At conversion, the copied head has not previously been trained on the new terminal representation. During our continuation, the head and the rest of the model remain trainable, so it is incorrect to say that the head still “never read” that representation after training.

Preserve an interior winner as a finding; do not discard it merely because it violates the terminal heuristic. Compare initial loss jump, recovery, final held-out BPB, stability and cost, rather than the last training loss alone. Run 2 predeclared the terminal parent for Stage 4 and retained it; selecting the alternative afterward would be a new comparison.

Proposed follow-up: compare the original interior map, the terminal map, and an explicit terminal repair such as `[0,1,2,3,4,5,6,7,0,7]` at equal depth, parameters and exposure. This repair changes computation and must be tested; it is not guaranteed function preserving. Use declared end-to-end recalibration with all required parameters trainable, not an unannounced head-only freeze. Adopt a different parent only after its interface/recovery and all gates pass. This repair comparison has not run.

### Expert growth and protection

For 8→16, use `parent(child)=child%8`; siblings are i and i+8. Inherit expert matrices and router rows, then perturb at relative RMS 0.001 with seed `seed+300000`. No additional factor-of-two output rescaling is applied. Copy attention, head and shared tensors by role; record router-bias handling and reset transformed optimizer roles explicitly.

The common protected window requests 275,000 targets and is converted into a recorded update boundary. Sampling uses clamped router probability plus balancing bias, while output gates retain normalized unbiased probabilities. C/D additionally prevent two selected children belonging to the same ancestral family during this window. This does not guarantee balanced family traffic or persistence after protection ends.

### Strict loading, LR and ordinary resume

Build from the complete target keyspace; require every target tensor to have an explicit inherited/new-role action. Check keys, shapes, dtypes, finite values and hashes, then load strictly. Never accept a missing tensor silently through `strict=False`.

Use native shape-based optimization: 2D matrices on Muon, scalar/1D parameters on AdamW, no Muon decay, no frozen 1D group or SGD. At structural growth start a named new schedule stage, retain cumulative exposure and migrate optimizer state by recorded role. Run 2 uses common 5% warm-up / 10% decay, Muon peak 0.006 and AdamW peak 0.001. Those settings are not established optima.

Ordinary resume restores model/optimizer, LR/stage progress, stream/manifest/skip position, RNG, traces and the protection window. It must not repeat conversion or restart warm-up. Model-only compacted intermediates cannot provide optimizer resume.

## 4. Recovery evidence at every lineage stage

| Stage | Existing evidence | Exact boundary |
|---|---|---|
| Dense | `evidence/trained-state-recovery/recovery-records.json`: dense comparison keys | Earlier trained-source six-update engineering continuation with actual SIGKILL; legacy data/code identity, not Run 2 endpoint replay |
| Upcycle | `evidence/shared-qualification-v1/recovery-records.json`: upcycle keys | A/B, both seeds, corrected short GPU qualification |
| Depth | Same qualification directory, `depth-terminal-{fixed,informed}` | Terminal A/B, both seeds; no dedicated interior-map interruption proof |
| Expert growth | Same qualification directory, `experts-{fixed,informed}` | C/D family-constrained paths, both seeds; not an independent proof for final A/B |

The corrected transition tests stop at update 2, interrupt update 3 after the first microbatch backward, resume, and compare against uninterrupted execution. Recorded checks include model, optimizer, loader, RNG, traces, routing and window state. Twelve transition receipts plus two earlier dense records cover the principal stage mechanisms. Their source/execution context must remain attached; all-pass booleans are not independently replayable tensor payloads.

Run 2 itself adds twenty verified saved artifacts, not twenty new kill tests. Eight final native checkpoints preserve resume fields; twelve intermediates were compacted to model-only files after their children completed. The later tiny native GPU qualification is separately recorded in [recovery evidence](RECOVERY_EVIDENCE.md#current-runtime-gpu-results). It does not certify the final main-integration revision, real-shard/DCP recovery or every arm/map.

## 5. Our proposed shared-expert paths to both target scales

Reference source: the Lab 5 brief sets the target bands. The Design 1/2 owner's merged #906 supplies reference geometries in `teams/05-architecture/docs/model_designs_v1.md` and `teams/05-architecture/scripts/model_design_search.py` (merge `8e45f2ab`). Its corrected B3 KV accounting is included. This is a study reference, not production approval.

Each target uses an independent same-width dense source; no unimplemented width-growth operator from the 52M proxy is implied. Target dense FFN width 12288 partitions into sixteen width-768 routed experts.

| Target | Stage 1 | Stage 2 | Stage 3 | Stage 4 |
|---|---|---|---|---|
| A1 | 8L / d3072 dense | 8L / E16 / top-8 / h768 | 32L / E16 | 32L / E128 |
| B3 | 8L / d4096 dense | 8L / E16 / top-6 / h768 | 40L / E16 | 40L / E256 |

For depth, proposed explicit maps are blocked repeats `floor(8*j/L)` or interleaved repeats `j%8`, with the principal candidates ending on source layer 7. They require proxy testing at the applicable attention period. For final expert growth, `parent(child)=child%16`: eight children per family for A1, sixteen for B3.

| Endpoint | Zero-shared reference total / active | Separate one-shared-expert variant total / active |
|---|---|---|
| A1 | 29.730B / 2.551B | 29.956B / 2.777B |
| B3 | 98.382B / 4.010B | 98.760B / 4.388B |

**Our DT3 proposal is the one-shared-expert variant**, retained at every MoE stage. The zero-shared endpoint is a DT2 comparison reference, not our intended endpoint. We own these proposed growth paths; they do not require @tanmays369 to add a shared expert or change #906. The shared variant uses width 768 and needs fresh training-only channel calibration. It is separately counted, not silently substituted for DT2's zero-shared reference. No operation for removing a trained shared expert has been tested. The shared variants have active ratios of approximately **9.27% for A1 and 4.44% for B3**. A1 remains within the brief’s 8-10% band; B3 fails the 2-3% band, as does its zero-shared reference. The B3 path is therefore a worked conditional growth proposal, not a design compliant with the brief's larger active-ratio band or a production recommendation. Reaching the requested band would require a separately counted architecture revision; it is not established by extrapolating our proxy.

## 6. Eight-GPU placement at every target stage

### Eight-GPU mapping of our measured small-model lineage

The table below maps the actual Run 2 model shapes, including the dense source. It is a proposed placement, not the execution topology of our free GPU x2 runs. Those GPUs each ran an independent seed with a complete model.

| Measured stage | Stored parameters/model | Proposed eight-GPU placement | Routed experts/GPU | Common/shared placement |
|---|---:|---|---:|---|
| Dense source, 8 layers | 52,628,257 | DP8: one complete model replica on each GPU; distinct data per rank and synchronized gradients | One dense FFN per layer on every replica | Full attention, embeddings and head replicated; no shared MoE expert |
| Upcycled MoE, 8 layers | 52,671,265 | EP8: distribute eight routed experts per layer over eight GPUs | 1 per layer | Attention, embeddings, head and one always-on shared expert per layer replicated |
| Depth-grown MoE, 10 layers | 62,910,241 | EP8: keep the same expert partition after layer mapping | 1 per layer | Common weights and shared expert replicated at all ten layers |
| Expanded MoE, 10 layers | 92,462,881 | EP8: distribute sixteen routed experts per layer over eight GPUs | 2 per layer | Common weights and shared expert replicated; checkpoint parent/child ownership explicitly |

DP8 does not split the dense model into eight parameter fragments: it replicates the full dense model and distributes data. Tensor/pipeline parallelism would instead partition its weights or layers, but requires a separate implementation and is unnecessary for this small model. EP8 requires token dispatch/combine, collective communication and ownership-aware gradient/optimizer handling; it is not enabled merely by choosing expert counts divisible by eight.

Run 2 used a global batch of two rows per independent seed. A conventional DP8 run with one row per rank would require at least eight rows per optimizer update, changing the batch/optimization comparison. This table therefore does not claim the frozen Run 2 schedule can be replayed unchanged on DP8. DP-to-EP transition would also need an explicit data/rank topology and checkpoint redistribution plan before execution. Neither topology transition nor distributed recovery was tested. Existing target-scale estimates below remain separate deliverables.

| Target / stage | Placement | Routed experts per GPU | Proposed common placement | FP32 reference / shared-variant GB per GPU |
|---|---|---:|---|---:|
| A1 dense | DP8 | Not applicable | Entire dense model replicated | 33.2 / 33.2 |
| A1 upcycle | Proposed EP8 | 2 | Attention/head/router/shared replicated | 23.7 / 24.4 |
| A1 depth | Proposed EP8 | 2 | Same | 34.2 / 36.9 |
| A1 final | Proposed EP8 | 16 | Same | 72.4 / 75.1 |
| B3 dense | DP8 | Not applicable | Entire dense model replicated | 38.8 / 38.8 |
| B3 upcycle | Proposed EP8 | 2 | Attention/head/router/shared replicated | 26.2 / 27.1 |
| B3 depth | Proposed EP8 | 2 | Same | 49.5 / 54.1 |
| B3 final | Proposed EP8 | 32 | Same | 185.9 / 190.4 |

All routed expert counts divide by eight. Owned expert matrices remain complete on their assigned GPU for Muon; routed tokens require dispatch/return communication and replicated common gradients require synchronization. An always-on shared expert is replicated in the proposed layout, not sent through the sparse expert dispatcher.

These estimates include an assumed 20 decimal GB activation allowance and count FP32 weights, gradients and optimizer state; they exclude unmeasured communication, optimizer scratch and fragmentation. A1's margin is not a demonstrated fit. B3 does not fit 80GB under this FP32 placement. Conditional BF16/offload alternatives in the calculator require actual resident dtype/offload support and explicit master-copy accounting; autocast alone does not establish them.

The current prototype is single-process and evaluates all expert branches before masking. It neither implements EP8 nor demonstrates constant compute at fixed top-k. Target throughput, memory and distributed recovery are unmeasured. The existing target calculator reproduces the arithmetic from the corrected canonical merged #906 files, retaining their source hashes; it does not establish target fit or a production decision. The stage tables above are our proposed placement, with shared/common weights replicated. Keep the source pin attached rather than silently replacing provenance.

## 7. Ownership boundary, decisions and validation limits

**DT4 owns router-balance tuning and its confirmation study.** DT3 owns documenting the traffic/family behavior caused by its growth operators and refusing to call a failed transition healthy. We retain the A-D growth comparisons already performed; no additional router-tuning arm is added here. The two-seed early screen in #1093 recommends A4b+A7 over A4b+A7x; A8 is not proposed. This is a DT4 recommendation, not a validated remedy for our growth lineage. At seed 1235, A4b+A7 still exceeds the router threshold through step 450 and has five dead experts from step 300. Our recorded growth and LR runs are unchanged and do not establish the effect of this remedy on a growth lineage. A7 carries the reported approximately 19% extra Muon-step time and additional memory at the main-run shape; this is not an end-to-end training overhead measurement. This remains a proposed solution, to be tested to TSAI's protocol, at the production scale TSAI sets. Its historical baseline predates #919; current main already skips exact-zero expert gradients. Do not relabel those old results as a comparison against current main. Sourav’s router-Muon amplification hypothesis is a possible mechanism, not a demonstrated explanation of Run 2. Router remedies remain a DT4 dependency.

Run 2 provides concrete comparisons, not a universal winner: C has the lowest descriptive mean BPB; D improves over B in both seeds; informed sharing alone is worse than A at both final endpoints. All final policies reach 8× even-share concentration somewhere in recorded loads and fail routing acceptance. Preserve that failure beside the BPB results. Require agreed recovery/evaluation, resume, router, memory and throughput gates before advancing a production lineage; do not fabricate thresholds from these short results.

Run 1's matched LR comparison is mixed. Run 2's common warm-up does not replace it. The completed six-run follow-up compared 0%, 1% and 5% warm-up after expert growth under an explicit all-group reset. Zero warm-up has the lowest mean, but rankings conflict across seeds; 5% remains a provisional reference, not an optimum. No protocol-length validation is claimed. See the LR handoff for the changed state policy.

Packed rows/document masks/EOS are the #890 contract. The mixture loader and trainer/checkpoint wiring are merged dependencies #991 and #1006. Earlier local/Kaggle experiments used staged revisions; current integration consumes their merged implementation, including mandatory leak-report validation. DT3 must consume those interfaces rather than replace them or claim ownership. The shard exporter is historical preparation and is not needed for the current pipeline.

Missing direct GPU idle measurement, target EP8 execution, unresolved target assumptions, failed router health and unmet token budgets remain explicit. DroPE, context extension, dynamic curriculum, reversibility, TQP and other owners' studies are not claimed as DT3 results.

## 8. Source attribution

- [LightningLM §5.1/§7.1](https://lightninglm.theschoolofai.in/): inherited FFN computation. Our selected-width shared branch differs from the full shared copy.

- [LightningLM §5.2](https://lightninglm.theschoolofai.in/): terminal representation/head interface; tested through explicit mappings, not assumed universal.

- [LightningLM §5.4/§7.2 and §7.4](https://lightninglm.theschoolofai.in/): target-keyspace and role-aware transfer.

- [LightningLM §5.5/§7.3](https://lightninglm.theschoolofai.in/): clone differentiation and starvation motivate measured protection.

- [Share First, Route What Remains, §II-B/II-C and §III-B](https://arxiv.org/html/2608.10392v1): motivation for choosing reusable computation; our cross-domain score is a local adaptation, not its full algorithm.

- [Orthogonal Growth, §3.1-3.3](https://arxiv.org/html/2510.08008v2) and [Expert Upcycling, §3.2-3.4](https://arxiv.org/html/2604.19835v2): copying depth and increasing expert count. Utility-guided unequal duplication is not implemented.

- [Warmstarting](https://arxiv.org/abs/2605.13405v2): motivates measuring recovery beyond the initial shock; its dense-model conclusions are not MoE guarantees.

- [Depth Delusion](https://arxiv.org/abs/2601.20994): architecture context; no target critical-depth optimum is established here.

The contribution is the controlled local combination and its measured outcomes, not novelty claims for the individual primitives. Architecture configs/reports from Qwen, Kolibri and DeepSeek supply wider interface context; they do not override TSAI's optimizer rule or establish undocumented growth procedures.

## 9. Run 2 artifact acceptance and remaining execution gaps

| Check | Evidence | Verdict / boundary |
|---|---|---|
| Complete trained comparison ledger | `evidence/run2-study/audit.json` | PASS: 20 continuations, 55,030,260 aggregate targets, 345 checks with no failures. Aggregate is not per-step or per-lineage exposure. |
| Returned checkpoint integrity | `evidence/run2-study/checkpoint-verification.json` | PASS: 20 files, eight native resume payloads and twelve model-only intermediates. Hash, tensor and recorded state checks passed; not a resume execution. |
| Independent repeated endpoint evaluation | `evidence/run2-study/evaluation-replay.json` | Two selected upcycle endpoints replayed twice on the laptop; scores reproduce within floating-point tolerance. Not all 20 endpoints and not an explanation of the late score swings. |
| Conversion lineage / roles / strict keys | Checkpoint verification, conversion receipts and study audit | Saved artifacts reconcile with recorded source, specification and lineage. No random replacement experts are claimed. |
| Dense interruption | Earlier two-seed trained-state recovery records | Recorded actual kill/resume, legacy execution identity. Does not certify current main. |
| Upcycle / depth / expert interruption | Twelve corrected GPU qualification records | Stage mechanisms covered for A/B upcycle, terminal A/B depth, final C/D expansion. Interior maps and final A/B do not each have a dedicated proof. |
| New Run 2 interruption proof | `audit.json`: `new_run_kill_resume_proofs=0` | NOT RUN. Saved endpoints must not be counted as new kill tests. |
| Routing health | Run 2 routing table/figure | FAIL: final policies reach 8× even share in logged loads. DT4 owns remedy testing; DT3 retains the failed gate. |
| Target shared paths and EP8 placement | Sections 5-6 | PROPOSED / CALCULATED. No distributed execution, target loss or demonstrated memory fit. B3 misses the requested active band. |
| LR reset / re-warm | `LR_RESET_HANDOFF.md`, Run 1 matched pair | Measured mixed two-seed result. Run 3 complete: six matched expert-growth continuations, cold reset in every arm. Mixed rankings, no universal winner. See RUN3_LR_RESULTS.md; no new interruption qualification is inferred. |
| Protocol exposure | Frozen budgets and actual ledger | UNMET: 2.75M requested per continuation is below 100M-500M per growth step. |
| Idle time | No direct idle instrumentation | UNMEASURED. Wall minus optimizer/training time is not an idle measurement. |

No new broad training is required to reconcile these artifacts. Closing the uncovered execution cases would require targeted qualification; closing protocol exposure requires additional training. These remain distinct from completing the written growth recipe.

## Current implementation and evidence scope

[#1137](https://github.com/theschoolofai/era-v5-lab/pull/1137) is merged. The historical pre-merge check at `3fc18adf` included all five follow-ups (#1114/#1116/#1117/#1118/#1119) integrated in `3fc18adf`. That historical CPU validation recorded 640 passes, 16 skips and 125 subtests, plus 41 G10 passes. Gate automation is merged; there is no remaining dependency wait for those PRs. These later checks do not change the source/runtime of the measured experiments.

[Tiny synthetic GPU recovery](RECOVERY_EVIDENCE.md#current-runtime-gpu-results) is complete on its recorded revision. [The review checklist](REVIEW_AND_REPRODUCTION.md#review-readiness) separates supplied deliverables from genuine validation limits. [The archive index](ARCHIVE_INDEX.md) preserves historical diagnostics and optional vector exports. No earlier approach comment is treated as implementation acceptance.
