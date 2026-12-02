# DT3 dependency and ownership status

Checked 1 December 2026. This register covers dependencies that directly affect the growth study; other teams' research remains outside DT3 ownership.

| Dependency | Status | Consequence |
|---|---|---|
| #890 packed-row contract | Merged | Document masks/positions and EOS follow the shared contract |
| #991 loader, #1006 trainer/checkpoint wiring | Merged | Consume upstream interfaces; no competing loader |
| #906 architecture study | Merged | Canonical reference geometries; shared variants separately counted; TSAI owns production scale |
| #893 recipe study | Merged | Our Run 3 warm-up contribution remains a separately scoped cold-reset screen |
| #1084 router regression changes | Merged | Included in implementation integration; historical baselines retain their older revisions |
| #1114/#1116/#1117/#1118/#1119 | All merged and integrated | Screen-only tracking, scored-heldout guard, dropout-safe chunking, gates and rank-loader interfaces are included in #1137 |
| #1137 growth implementation | Ready for review | Final CPU integration: 640 passes, 16 skips, 125 subtests; G10 41 passes. Review is not approval. |
| DT4 router remedies (#892, #1093) | A4b+A7 recommended over A7x in the two-seed early screen | Not a complete router-gate pass: seed 1235 remains over threshold through step 450, with five dead experts from step 300. Not tested on our growth lineages; our routing failure remains visible. Reported A7 cost is approximately 19% extra Muon-step time plus memory, not full-step overhead. No remedy acceptance inferred. |
| DT3 optional head repair/target execution | Proposed validation | No new training/EP8 execution is claimed |

[Current integration details](NATIVE_INTEGRATION.md), [submission checklist](REVIEW_READINESS.md), and [frozen source scope](REPRODUCTION_SCOPE.md) provide the current state. The older broad PR inventory remains in the pinned history; it is not an up-to-date list of merge blockers.
