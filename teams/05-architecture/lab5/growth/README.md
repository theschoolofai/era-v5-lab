# G5 growth study: review entry point

Owner: @udisinghania. Design Task 3 and the LR reset/re-warm slice of #893.

**This PR contains the study and evidence.** Shared trainer edits, growth operators and implementation tests are separated into #1137. Historical test/behavior claims describe their recorded source revisions, not implementation approval or code being added to main by this PR.

## Read in this order

| Question | Read |
|---|---|
| What did we test, why, and what did we learn? | [Growth study and experiment map](GROWTH_STUDY.md) |
| Where is each DT3 requirement covered? | [Recipe and requirement/evidence map](DT3_DELIVERY.md) |
| What are the measured comparisons? | [Run 1/2 results](RESULTS.md) and [Run 3 LR results](RUN3_LR_RESULTS.md) |
| What passed recovery checks? | [Trained recovery](RECOVERY_EVIDENCE.md#trained-recovery-results) and [current-runtime GPU qualification](RECOVERY_EVIDENCE.md#current-runtime-gpu-results) |
| How do we propose placing every stage on eight GPUs? | [DT3 placement table](DT3_DELIVERY.md#6-eight-gpu-placement-at-every-target-stage) and [target arithmetic](target_planning/TARGET_GROWTH_PATHS.md) |
| What can be reproduced and what remains untested? | [Review checklist](REVIEW_AND_REPRODUCTION.md#review-readiness) and [frozen reproduction scope](REVIEW_AND_REPRODUCTION.md#reproduction-scope) |
| Where did older diagnostics and vector exports go? | [Immutable archive index](ARCHIVE_INDEX.md) |

## Findings and limits

Run 1 screens inherited upcycling, depth maps, expert growth and LR re-warm. Run 2 reuses the exact dense parents, adds an always-on shared expert, and compares fixed/informed channel selection with temporary family protection. Run 3 compares 0%/1%/5% warm-up after expert expansion with an explicit cold reset. Budgets, packing and geometry differ across runs; their absolute BPB is not a controlled cross-run comparison.

There is no decisive A-D winner. Informed sharing alone loses at both final endpoints; family protection helps that lineage but does not prevent later concentration. LR rankings conflict; 5% remains a provisional reference. Routing health fails and remains a gate. Negative and mixed results are retained.

**Plans do not state a production model scale.** Each growth step requires its own 100M-500M-token budget; the quality screens remain below it. Recommendations are a **proposed solution, to be tested to TSAI's protocol at the production scale TSAI sets**. Eight-GPU placement is estimated, not executed. Interior-terminal repair, real-shard/DCP recovery and target-scale quality remain unvalidated.

## Machine evidence kept in this PR

| Evidence | Purpose |
|---|---|
| `evidence/kaggle-screen-v1/frozen-study.json`, `results/audit.json`, `results/stages.csv` | Run 1 frozen specification, all 24 result rows and matched comparisons |
| `results/completion-receipts.json` under the same Run 1 results folder | All 24 original completion records, including parent links and payload hashes |
| `evidence/lr-reset-v1/` | Original paired manifests and metrics for Run 1's LR comparison |
| `evidence/run2-study/` | Run 2 ledger, source tables, checkpoint verification and evaluation replay |
| `evidence/lr-length-v1/` | Run 3 audit, source tables, actual schedules and checkpoint verification |
| `evidence/trained-state-recovery/` | Eight trained-stage comparisons and actual kill receipts, with runtime/plan/source identities |
| `evidence/shared-qualification-v1/` | Twelve separately scoped transition qualification records and their source metadata |
| `evidence/current-runtime-gpu/` | Audited eight-case synthetic GPU qualification and raw utilization samples |

## Verify without training

```sh
python teams/05-architecture/lab5/growth/audit_review_evidence.py
python teams/05-architecture/lab5/growth/audit_lr_reset_evidence.py
```

The default reviewer audit checks records only (`archived_payloads_verified: 0`): the completion records, trained/transition/GPU recovery records and recorded Run 2/3 audit verdicts. It does not rerun training, regenerate quality evidence or verify excluded checkpoint tensors. Add `--verify-archive-source` to check every archived file and receipt against the preserved Git source. Analysis/plotting tools retain their documented dependencies; source tables remain directly available.

The recorded notebooks and their input/code hashes are unchanged. They use their frozen bundles, not arbitrary current main. See [reproduction scope](REVIEW_AND_REPRODUCTION.md#reproduction-scope) before replay. PNG figures remain embedded; vector exports and superseded diagnostics are linked at the immutable source instead of expanding the main review tree.

Reviewer copies contain display-only redactions. Recorded hashes refer to original run artifacts; see [redaction scope](REVIEW_AND_REPRODUCTION.md#reproduction-scope-display-only-redactions) and [original/review hashes](ARCHIVE_INDEX.json).

## Compact evidence layout

The 36 individual transition, trained-recovery and Run 1 LR manifest/receipt files are preserved verbatim in three indexed collections. Each entry retains its original logical path, exact committed text and SHA256. Numerical tables, figures, metrics and notebook paths are unchanged. [The archive index](ARCHIVE_INDEX.json) records every mapping. Guide sections are combined in [recovery evidence](RECOVERY_EVIDENCE.md), [review and reproduction](REVIEW_AND_REPRODUCTION.md) and [Kaggle reproduction](kaggle/README.md). The default audits check collected records; they do not rehash excluded checkpoint payloads.
