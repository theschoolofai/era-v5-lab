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
- Current A-D fixes warmup at5% for every arm. Its eventual results address shared channels/routing, not a new warm/no-warm comparison.
- Separate evidence still needed for LR policy at later depth/expert stages and target sizes. No hyperparameter transfer or critical-batch conclusion is established.
- Deepjyoti's different-model control cannot replace this converted-parent control. A smaller router step is a distinct follow-up and retains Muon under TSAI's rule.

Raw source paths and SHA256 are in evidence/lr-reset-v1/audit.json. Existing report reference: #897 RESULTS.md and evidence/kaggle-screen-v1/results/REPORT.md.

Reproduce from repository root: `python teams/05-architecture/lab5/growth/audit_lr_reset_evidence.py`. This checks the frozen manifest/metrics digests, matched settings, parent receipt and exposure. Full model payloads are not included.
