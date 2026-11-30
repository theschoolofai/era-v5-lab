# LR reset/re-warm handoff for #893

This handoff covers the historical Run 1 matched pair and the completed Run 3 warm-up-length screen. Native metrics, manifests, initializer matching and returned payloads were audited. These are distinct experiments, not a pooled comparison.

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
- @deepjyotisaha's different-model control cannot replace this converted-parent control. A smaller router step is a distinct follow-up and retains Muon under TSAI's rule.

Raw source paths and SHA256 are in evidence/lr-reset-v1/audit.json. Existing report reference: #897 RESULTS.md and evidence/kaggle-screen-v1/results/REPORT.md.

Reproduce from repository root: `python teams/05-architecture/lab5/growth/audit_lr_reset_evidence.py`. This checks the frozen manifest/metrics digests, matched settings, parent receipt and exposure. Full model payloads are not included.

## Returned Run 2 and remaining LR inference

Both old warm-up runs finish above their own initial BPB; no-warm recovers in seed 1235 only. The earlier approximately 200k-target pair has only start/end evaluations, so it does not characterize recovery curves. Mixed outcomes are retained as a valid result, not replaced by a favorable seed.

## Run 3 completed: 0%, 1% and 5% after expert growth

Run 3 completed: six cold-reset Arm A expert-growth continuations, 676 updates each and 16,507,212 aggregate targets. 1% wins seed 1234, 0% wins seed 1235 and the descriptive mean. Rankings conflict; retain 5% as the predeclared provisional reference, not a proven optimum. All updates clip; every run fails logged routing concentration.

| Warm-up | Seed 1234 BPB | Seed 1235 BPB | Descriptive mean | Warm-up updates |
|---|---:|---:|---:|---:|
| 0% | 1.454209 | **1.489816** | **1.472013** | 0 |
| 1% | **1.451904** | 1.499611 | 1.475758 | 7 |
| 5% | 1.452887 | 1.494577 | 1.473732 | 34 |

**State policy:** trained 62.91M Run 2 terminal-depth weights expand 8→16 experts to 92.46M. All optimizer groups reset in every new arm; original parent momentum was unavailable. This is not Run 2’s role-wise migration. Within each seed, converted weights, initializer/RNG, packed prefix, batch, routing window and target exposure match. Peaks remain Muon 0.006 and AdamW 0.001, common decay 10%. No A7x/A8 or peak-rate sweep is mixed in.

Actual warm-up exposure: 1% = seven updates, 28,312 / 28,542 targets; 5% = 34 updates, 138,249 / 138,745 targets. Final BPB improves from each run’s initial value, but 1% and 5% each improve one seed and hurt the other versus 0%. Only five held-out evaluations were logged, so quality during the brief warm-up itself is unresolved. The first observed concentration breach is update 70, after protection ends at 68.

See [complete Run 3 results](RUN3_LR_RESULTS.md), [recovery](figures/run3/recovery.png), [early gradients/LR](figures/run3/stability.png), [routing/family observations](figures/run3/routing.png) and [compact evidence](evidence/lr-length-v1/audit.json). Initializers and all six final native checkpoints passed separate CPU integrity/state checks; this adds no kill/resume proof.

The stage contract remains: structural growth starts a declared schedule, ordinary resume restores its position. No empirically established universal warm-up fraction or optimizer-state policy follows. The existing mixed Run 1 result remains valid. Plans do not state a production model scale. Any transfer remains a **proposed solution, to be tested to TSAI's protocol**, **at the production scale TSAI sets**.
