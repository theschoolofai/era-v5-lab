# G5 growth study: Runs 1, 2 and 3 and the resulting proposal

**Evidence-only PR after TSAI’s split request.** Trainer edits, growth operators and their tests are separated into `g5-lab5-growth-implementation`. Implementation descriptions and test results below refer to recorded revisions, not code landing in this PR. See [reproduction scope and frozen source](REPRODUCTION_SCOPE.md).



Owner: @udisinghania. Design Task 3 and the agreed LR reset/re-warm slice of #893.



**Start with [the growth study](GROWTH_STUDY.md).** It explains why we ran two experiments, every arm's parent/control, what changed between runs, the paper-derived ideas, results and remaining failures. It includes lineage diagrams, comparison tables and evidence-backed figures.



Run 1 trained dense sources and screened upcycling, depth mappings, expert expansion and LR re-warm. Run 2 reused those exact dense checkpoints, added always-on inherited shared computation, and compared fixed/informed channel selection with temporary family protection. These are two related experiments, not one pooled comparison.



Run 2 completed 20 continuations across two seeds. C has the lowest mean BPB narrowly; D improves over B in both seeds; there is no decisive overall winner. Every final policy still fails routing concentration after protection. Negative and mixed results are part of the contribution.



**Proposed growth solution, to be tested to TSAI's protocol.** Both studies are below the required 100Mâ€“500M tokens per growth step. Run 1's final expansion also exceeds 100M parameters. No production quality, target fit or universal warm-up policy is established.



**Looking for eight-GPU placement?** Open [DT3_DELIVERY.md, section 6](DT3_DELIVERY.md#6-eight-gpu-placement-at-every-target-stage). For every requirement and its evidence location, use the [DT3 review checklist and file map](REVIEW_READINESS.md#dt3-review-checklist-and-file-map). The table is a placement/memory proposal, not an eight-GPU test result.



**Run 3 is complete:** Run 3 completed: six cold-reset Arm A expert-growth continuations, 676 updates each and 16,507,212 aggregate targets. 1% wins seed 1234, 0% wins seed 1235 and the descriptive mean. Rankings conflict; retain 5% as the predeclared provisional reference, not a proven optimum. All updates clip; every run fails logged routing concentration. See [Run 3 results and graphs](RUN3_LR_RESULTS.md).



## Reading map



| Document | Purpose |
|---|---|
| [GROWTH_STUDY.md](GROWTH_STUDY.md) | Main report: questions, experimental design, all arms, findings and interpretation |
| [RUN3_LR_RESULTS.md](RUN3_LR_RESULTS.md) | Six-run LR tables, recovery/stability/routing figures, metrics, hashes and reproduction commands |
| [RESULTS.md](RESULTS.md) | Detailed numeric results and engineering evidence, with Run 1/Run 2 identities separated |
| [DT3_DELIVERY.md](DT3_DELIVERY.md) | Complete requirement map, operators, head-interface handling, recovery coverage and both target paths / eight-GPU placement |
| [LR_RESET_HANDOFF.md](LR_RESET_HANDOFF.md) | Completed Run 1/Run 3 comparisons, mixed rankings and explicit optimizer-state boundaries |
| [REVIEW_READINESS.md](REVIEW_READINESS.md) | Submission checks, current evidence boundaries and integrated Run 3 results |
| [OPEN_PR_DEPENDENCIES.md](OPEN_PR_DEPENDENCIES.md) | Scoped upstream dependencies; not additional DT3 assignments |
| [target_planning/README.md](target_planning/README.md) | Provisional target arithmetic and source-pin boundary |
| [kaggle/README.md](kaggle/README.md) | Historical frozen launcher instructions, not approval to overlay them over current main |
| [Recorded qualification](evidence/shared-qualification-v1/README.md) | Scope of earlier short GPU recovery qualification, distinct from Run 2 quality measurements |



## Reproduce the figures



```text

python teams/05-architecture/lab5/growth/plot_growth_results.py

python teams/05-architecture/lab5/growth/plot_growth_study.py --run2-zip PATH_TO_EVIDENCE_ZIP

```



The second command verifies the exact Run 2 ZIP, exports compact tables and writes PNG/SVG figures with input/output hashes. Neither command trains a model. Figures are descriptive observations, not confidence intervals or full-budget evidence.



## Current implementation boundary



The frozen studies retain their original source identities. The cleaned opt-in implementation passes 580 G5 tests and 125 subtests on main `a485a151` (12 skips), including #1084 and an actual ordinary-trainer/main equivalence check. Shared `MoE.forward` remains exactly main for G10 source-pin compatibility; explicit growth runtime is separate. The focused G10 route-replay and G9 scorer checks also pass. [Native integration](NATIVE_INTEGRATION.md) records the fixes and CPU-only boundary.



#890 supplies packed rows/document masks/EOS; #991 is merged. #1006 still owns the G5 mixture adapter/trainer/checkpoint wiring. Our implementation excludes that borrowed wiring, reports the dependency explicitly and passed a temporary stand-in contract composition with it. No competing adapter or shard exporter is shipped.



Superseded planning/status pages were removed after consolidation into the main study and delivery map. Their historical versions remain in commit `2193296d`. Operator manuals and measured evidence remain available. The main study, delivery map and results provide the current interpretation. Target approval, failed routing, missing direct idle measurement, distributed qualification and full-token evidence remain open.



## Compact historical evidence



`evidence/archived-records.json` preserves 90 auxiliary recovery logs/receipts and unused per-arm routing extracts, including failed attempts, with original paths, byte counts, SHA256 and exact UTF-8 contents. These records are consolidated, not discarded. The eight actual kill proofs, per-stage comparisons, verification/runtime records, all 24 Run 1 result rows/receipts and the routing files used by the plots remain directly accessible.



Verify: `python teams/05-architecture/lab5/growth/read_archived_evidence.py`. Restore original auxiliary paths beneath a new folder: add `--restore-to NEW_DIRECTORY`. This reconstructs text evidence only, not deleted checkpoint tensors.



Historical optimizer/checkpoint dependency probes are separately consolidated in `evidence/dependency-qualification.json` (25 files). Their summary is [GPU_RUNTIME_QUALIFICATION.md](GPU_RUNTIME_QUALIFICATION.md). Verify or restore using the same archive reader with `--bundle dependencies`. The actual trained-stage recovery proofs remain directly accessible.


## Dependency reconciliation, 30 November

#906, #1006 and #893 are merged in main. Current integration supersedes earlier pending-dependency notes above; historical experiment pins remain historical. Target calculations now read canonical corrected #906 files. Packed growth preparation consumes #1006 and requires a matching `--leak-check` report. No historical run is retroactively certified. Plans do not state a production model scale. This is a proposed solution, to be tested to TSAI's protocol at the production scale TSAI sets.

## Current-runtime qualification handoff

[Qualification scope and launch guide](CURRENT_RUNTIME_QUALIFICATION.md): both seeds pass all four synthetic stages on CPU (132 checks). The hash-verified T4 x2 notebook completed on both seeds, with 132 reported passing checks and audited sampled GPU-utilization logging; native checkpoints, real-shard loader recovery and DCP remain distinct scopes. Interior-terminal repair remains a documented, untrained proposal.

## Current-runtime GPU evidence received

[GPU recovery results and utilization](CURRENT_RUNTIME_GPU_RESULTS.md): both T4 seeds pass four synthetic stages. This closes the scoped native GPU recovery check; interior-terminal repair, real-shard/DCP recovery, routing remedies and production-scale validation remain separate.

## Current-runtime GPU qualification, 1 December

[GPU recovery results](CURRENT_RUNTIME_GPU_RESULTS.md) supersedes earlier pending-GPU notes for the tiny native synthetic fixture only: both seeds pass four stages, with 132 reported checks and eight audited SIGKILL receipts. Sampled zero-utilization intervals are reported with their limits. Real-shard loader/DCP, C/D family-distinct replay, interior-terminal repair quality and production-scale execution remain unvalidated. Earlier trained recovery evidence keeps its original scope.
