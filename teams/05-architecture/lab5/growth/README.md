# G5 growth study: Run 1, Run 2 and the resulting proposal

Owner: Udit Singhania. Design Task 3 and the agreed LR reset/re-warm slice of #893.

**Start with [the growth study](GROWTH_STUDY.md).** It explains why we ran two experiments, every arm's parent/control, what changed between runs, the paper-derived ideas, results and remaining failures. It includes lineage diagrams, comparison tables and evidence-backed figures.

Run 1 trained dense sources and screened upcycling, depth mappings, expert expansion and LR re-warm. Run 2 reused those exact dense checkpoints, added always-on inherited shared computation, and compared fixed/informed channel selection with temporary family protection. These are two related experiments, not one pooled comparison.

Run 2 completed 20 continuations across two seeds. C has the lowest mean BPB narrowly; D improves over B in both seeds; there is no decisive overall winner. Every final policy still fails routing concentration after protection. Negative and mixed results are part of the contribution.

**Proposed growth solution, to be tested to TSAI's protocol.** Both studies are below the required 100M–500M tokens per growth step. Run 1's final expansion also exceeds 100M parameters. No production quality, target fit or universal warm-up policy is established.

## Reading map

| Document | Purpose |
|---|---|
| [GROWTH_STUDY.md](GROWTH_STUDY.md) | Main report: questions, experimental design, all arms, findings and interpretation |
| [RESULTS.md](RESULTS.md) | Detailed numeric results and engineering evidence, with Run 1/Run 2 identities separated |
| [DT3_DELIVERY.md](DT3_DELIVERY.md) | Complete requirement map, operators, head-interface handling, recovery coverage and both target paths / eight-GPU placement |
| [LR_RESET_HANDOFF.md](LR_RESET_HANDOFF.md) | Mixed Run 1 evidence; new 0%/1%/5% expert-growth screen and its explicit optimizer reset |
| [REVIEW_READINESS.md](REVIEW_READINESS.md) | Submission checks, current evidence boundaries and pending result integration |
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

The frozen study retains its original source identity. The local branch now contains merged main plus an uncommitted Run 2 patch; 118 focused tests and 47 subtests passed. This does not qualify the composed source on GPU or turn recorded checkpoint fields into an interruption proof.

#890 supplies the packed-row/document-mask/EOS contract. #991/#1006 are the mixture-loader and trainer/checkpoint-wiring dependencies awaiting main merge per the current handoff. Earlier experiments used staged versions. DT3 consumes those interfaces; it does not replace their code or introduce another shard exporter.

Superseded planning/status pages were removed after consolidation into the main study and delivery map. Their historical versions remain in commit `2193296d`. Operator manuals and measured evidence remain available. The main study, delivery map and results provide the current interpretation. Target approval, failed routing, missing direct idle measurement, distributed qualification and full-token evidence remain open.

## Compact historical evidence

`evidence/archived-records.json` preserves 90 auxiliary recovery logs/receipts and unused per-arm routing extracts, including failed attempts, with original paths, byte counts, SHA256 and exact UTF-8 contents. These records are consolidated, not discarded. The eight actual kill proofs, per-stage comparisons, verification/runtime records, all 24 Run 1 result rows/receipts and the routing files used by the plots remain directly accessible.

Verify: `python teams/05-architecture/lab5/growth/read_archived_evidence.py`. Restore original auxiliary paths beneath a new folder: add `--restore-to NEW_DIRECTORY`. This reconstructs text evidence only, not deleted checkpoint tensors.

Historical optimizer/checkpoint dependency probes are separately consolidated in `evidence/dependency-qualification.json` (25 files). Their summary is [GPU_RUNTIME_QUALIFICATION.md](GPU_RUNTIME_QUALIFICATION.md). Verify or restore using the same archive reader with `--bundle dependencies`. The actual trained-stage recovery proofs remain directly accessible.
