# #897 current-study results template: NOT RESULTS YET

Current background experiment: two seeds,2.75M requested targets per continuation,20 continuations, totalapproximately55M excluding dense-source history and engineering replays. Exact rounded counts must come from returned receipts. Do not fill missing outputs with estimates or qualification BPB.

## Run inventory

| Seed | Stage | Arm | Status | Exact targets | Final full-heldout BPB | Step targets/s | Peak GiB | Optimizer % |
|---|---|---|---|---|---|---|---|---|
| 1234 | upcycle-fixed | A | PENDING_OUTPUT | TBD | TBD | TBD | TBD | TBD |
| 1234 | depth-terminal-fixed | A | PENDING_OUTPUT | TBD | TBD | TBD | TBD | TBD |
| 1234 | depth-interior-fixed | A | PENDING_OUTPUT | TBD | TBD | TBD | TBD | TBD |
| 1234 | experts-fixed | A | PENDING_OUTPUT | TBD | TBD | TBD | TBD | TBD |
| 1234 | experts-fixed | C | PENDING_OUTPUT | TBD | TBD | TBD | TBD | TBD |
| 1234 | upcycle-informed | B | PENDING_OUTPUT | TBD | TBD | TBD | TBD | TBD |
| 1234 | depth-terminal-informed | B | PENDING_OUTPUT | TBD | TBD | TBD | TBD | TBD |
| 1234 | depth-interior-informed | B | PENDING_OUTPUT | TBD | TBD | TBD | TBD | TBD |
| 1234 | experts-informed | B | PENDING_OUTPUT | TBD | TBD | TBD | TBD | TBD |
| 1234 | experts-informed | D | PENDING_OUTPUT | TBD | TBD | TBD | TBD | TBD |
| 1235 | upcycle-fixed | A | PENDING_OUTPUT | TBD | TBD | TBD | TBD | TBD |
| 1235 | depth-terminal-fixed | A | PENDING_OUTPUT | TBD | TBD | TBD | TBD | TBD |
| 1235 | depth-interior-fixed | A | PENDING_OUTPUT | TBD | TBD | TBD | TBD | TBD |
| 1235 | experts-fixed | A | PENDING_OUTPUT | TBD | TBD | TBD | TBD | TBD |
| 1235 | experts-fixed | C | PENDING_OUTPUT | TBD | TBD | TBD | TBD | TBD |
| 1235 | upcycle-informed | B | PENDING_OUTPUT | TBD | TBD | TBD | TBD | TBD |
| 1235 | depth-terminal-informed | B | PENDING_OUTPUT | TBD | TBD | TBD | TBD | TBD |
| 1235 | depth-interior-informed | B | PENDING_OUTPUT | TBD | TBD | TBD | TBD | TBD |
| 1235 | experts-informed | B | PENDING_OUTPUT | TBD | TBD | TBD | TBD | TBD |
| 1235 | experts-informed | D | PENDING_OUTPUT | TBD | TBD | TBD | TBD | TBD |

## Paired hypotheses

Report differences separately per seed; do not invent significance. Negative right-minus-left BPB favors right. Both data-prefix and LR/batch/heldout controls must match. Family comparisons additionally require the same parent and numeric initializer.

| Comparison | Right minus left | Seed1234 | Seed1235 | Controls verified | Interpretation |
|---|---|---|---|---|---|
| Shared selection, ordinary sampling | B-A | TBD | TBD | TBD | Pending |
| Shared selection, family sampling | D-C | TBD | TBD | TBD | Pending |
| Family protection, fixed shared | C-A | TBD | TBD | TBD | Pending |
| Family protection, selected shared | D-B | TBD | TBD | TBD | Pending |
| Depth, fixed shared | interior-terminal | TBD | TBD | TBD | Pending |
| Depth, selected shared | interior-terminal | TBD | TBD | TBD | Pending |

## Required figures

- Observed BPB versus continuation targets, including step0 conversion damage and recovery; mark actual evaluation points.
- Layerwise maximum/even expert share and evenness over time; show5x failure line and protection end. Sparse log sampling cannot prove absence of intermediate peaks.
- Parent-family coverage and sibling co-selection during and after protection.
- Useful throughput, allocated memory, optimizer fraction and separately measured phase times. Batch fetch is not measured GPU idle.

## Evidence/status ledger

| Item | Status now | Evidence / closure |
|---|---|---|
| Corrected model-size range, two seeds | VERIFIED_DESIGN |52.63M,52.67M,62.91M,92.46M; verify manifests match |
| Strict inherited transfer and role maps | QUALIFIED_MECHANICS | Existing local tests and recorded GPU proofs; not arbitrary architecture support |
| Corrected qualification | RECORDED_PASS |20 continuations/12 new-transition kill proofs; qualification ZIP hashed/audited |
| Current trained graph | PENDING | Require20completion receipts, not visible START/PASS console alone |
| Current router acceptance | PENDING | Earlier screens/qualification show sampled collapse; do not infer healthy routing from mechanics PASS |
| Current BF16 evidence | UNTESTED | FP32 T4study; no BF16 extrapolated result |
| Same-environment recovery | BOUNDED_PASS | Original dense evidence separate; new transition proofs recorded; trained endpoint replay separate |
|8-GPU target execution / fit | UNTESTED | Provisional EP8/DP8 calculations only |
| Direct idle measurement | UNMEASURED | Report limitation; do not substitute wall-minus-step |
|100M-500M per growth step | UNMET |2.75M continuations are screening; aggregate55M is not compliance |
| LR re-warm conclusion | INCONCLUSIVE_OLD_SCREEN | See LR_RESET_HANDOFF.md; currentA-D holds LRcommon |
| Target architecture approval | PENDING_REVIEW | #906 approval withdrawn; arithmetic pin retained |

## Audit checklist before publishing

1. Read run-outcome/seed summaries, verify exact graph/steps/targets; labelpartial/failure explicitly.
2. Verify descriptor/manifest/source/checkpoint hashes and actual heldout1059docs/3775551bytes. Small evidence ZIP cannot independently rehash excluded model payloads.
3. Verify EOS/packing/data-prefix, controls and family initializer provenance per paired comparison.
4. Separate qualification16doc curves, oldscreen, newscreen, trained-endpoint recovery and target estimates.
5. Show negative results, costs, missing measures and deviations from named reference checks.
6. Keep proposed architecture/recipe decisions distinct from measured findings and TSAI approval.
