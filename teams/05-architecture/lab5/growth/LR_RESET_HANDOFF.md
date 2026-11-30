# LR reset/re-warm handoff for #893

Prepared from the earlier frozen #897 screen; no new training or messages sent. Native metrics and manifest hashes were checked against completion receipts.

## Tested comparison

Post dense-to-MoE:52,671,265 parameters,8 layers, width 768,8 routed experts/top2, width 192, no shared. Within each seed, both arms inherit the same dense parent, conversion policy, batch, data order and rounded target exposure. Muon peak0.006, AdamW peak0.001, WSD10% decay to0. Only warmup changes:5% versus0%.

| Seed | Targets | Updates | Warm-up updates / targets | BPB re-warm | BPB no re-warm | Re-warm minus no re-warm |
|---|---:|---:|---|---:|---:|---:|
| 1234 | 200175 | 146 | 7 / 7931 | 1.738613 | 1.742600 | -0.003987 |
| 1235 | 201014 | 133 | 7 / 9497 | 1.762183 | 1.735050 | +0.027133 |

## Defensible conclusion

Re-warm helps one seed and hurts the other. No universal winner or production LR setting is established. These52.67M arms satisfy the size band; their approximately200k continuations fail the100M-500M-token budget. The original115.69M expansion violates size but is NOT the source of this LR comparison.

## Proposed state contract, not a validated target-scale recipe

- Structural growth starts a new stage schedule at its declared step0 and retains cumulative lineage token accounting.
- Copy unchanged tensor momentum; reset transformed/new roles according to conversion receipts. Do not conflate LR reset with resetting all optimizer state.
- Resume restores LR/stage progress, model/optimizer, loader and RNG. It must not repeat growth conversion or re-warm.
- Completed Run 2 fixes warmup at 5% for every arm. It supplies no new matched warm/no-warm comparison.
- Separate evidence still needed for LR policy at later depth/expert stages and target sizes. No hyperparameter transfer or critical-batch conclusion is established.
- Deepjyoti's different-model control cannot replace this converted-parent control. A smaller router step is a distinct follow-up and retains Muon under TSAI's rule.

Raw source paths and SHA256 are in evidence/lr-reset-v1/audit.json. Existing report reference: #897 RESULTS.md and evidence/kaggle-screen-v1/results/REPORT.md.

Reproduce from repository root: `python teams/05-architecture/lab5/growth/audit_lr_reset_evidence.py`. This checks the frozen manifest/metrics digests, matched settings, parent receipt and exposure. Full model payloads are not included.

## Returned Run 2 and remaining LR inference

Both old warm-up runs finish above their own initial BPB; no-warm recovers in seed 1235 only. The earlier approximately 200k-target pair has only start/end evaluations, so it does not characterize recovery curves. Mixed outcomes are retained as a valid result, not replaced by a favorable seed.

## Follow-up screen: 0%, 1% and 5% after expert growth

The user is launching a six-run Kaggle package: Arm A, seeds 1234/1235, 2.75M requested targets per continuation. It uses the trained Run 2 terminal-depth parents (62.91M), expands 8→16 experts (92.46M), and varies only the warm-up fraction within each seed. Muon peak 0.006, AdamW peak 0.001, common 10% decay and the same probability-plus-bias window remain fixed. This is a warm-up-length comparison, not peak-rate tuning or a new router study.

**All optimizer groups explicitly start with empty state in all six runs.** The depth parents were compacted to model-only; their original momentum is unavailable. This differs from Run 2’s role-wise migration and must not be described as its exact continuation. Prepared code reconstructs the original packed prefix and checks the converted weight receipts; each seed’s settings share one initializer, optimizer state, RNG and exposure. This comparison estimates the warm-up effect conditional on a full optimizer reset.

No additional GPU qualification was requested. Package syntax, ledger hashes and input file pins were checked locally; these are not executed GPU evidence. The package has been handed off for launch; completion, runtime, matching-prefix assertions and all result claims await returned files. The current package’s exact pins are in its `PACKAGE.json` and `OVERLAY_HASHES.json`.

Selection rule: compare recovery over tokens, final held-out BPB, gradient spikes/clipping, routing and measured cost for both seeds. Do not select from the best single seed. A consistent benefit can support a provisional tested value; conflicting rankings mean no clear winner, with 5% retained as the declared reference. Do not transfer a result at expert growth to dense upcycling, depth growth or target sizes without further evidence. Routing tuning remains DT4-owned.

Proposed solution, to be tested to TSAI's protocol. No follow-up outcomes are claimed yet.

Current proposal: a structural transition starts a declared new schedule; ordinary resume restores its saved position. There is no empirically established universal re-warm fraction. Keep “proposed solution, to be tested under TSAI's protocol” beside unvalidated LR choices.
