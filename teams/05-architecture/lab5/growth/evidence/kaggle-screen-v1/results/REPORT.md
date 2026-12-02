# Kaggle DT3 screening evidence audit

Preliminary FP32 screening; no production or full-budget quality claim.

Completion receipts: 24. Verified referenced text files: 72. Missing referenced payloads: 24.
Audit issues: 0.

| Stage | Seed | Targets | Final BPB | Useful tok/s | Peak GiB | Optimizer % |
|---|---:|---:|---:|---:|---:|---:|
| dense | 1234 | 1000121 | 1.709178 | 1013.1 | 7.55 | 19.5 |
| dense | 1235 | 1000486 | 1.732638 | 1023.7 | 7.55 | 19.6 |
| dense_control | 1234 | 200175 | 1.792762 | 996.9 | 7.55 | 19.7 |
| dense_control | 1235 | 201014 | 1.740028 | 1060.1 | 7.55 | 19.4 |
| moe_copy | 1234 | 200175 | 1.740526 | 1078.9 | 7.87 | 11.4 |
| moe_copy | 1235 | 201014 | 1.747199 | 1138.7 | 7.87 | 11.6 |
| moe | 1234 | 200175 | 1.738613 | 1078.0 | 7.87 | 11.4 |
| moe | 1235 | 201014 | 1.762183 | 1135.4 | 7.87 | 11.8 |
| moe_no_rewarm | 1234 | 200175 | 1.742600 | 1077.6 | 7.87 | 11.5 |
| moe_no_rewarm | 1235 | 201014 | 1.735050 | 1134.8 | 7.87 | 11.7 |
| moe_control | 1234 | 200103 | 1.706939 | 1078.3 | 7.88 | 11.4 |
| moe_control | 1235 | 202584 | 1.729953 | 1048.5 | 7.87 | 12.0 |
| depth_stack | 1234 | 200103 | 1.735384 | 817.3 | 9.60 | 12.1 |
| depth_stack | 1235 | 202584 | 1.727381 | 788.0 | 9.60 | 12.8 |
| depth_terminal | 1234 | 200103 | 1.709195 | 816.7 | 9.60 | 12.1 |
| depth_terminal | 1235 | 202584 | 1.722413 | 787.8 | 9.60 | 12.8 |
| depth_interior | 1234 | 200103 | 1.730525 | 817.7 | 9.59 | 12.1 |
| depth_interior | 1235 | 202584 | 1.741230 | 787.8 | 9.60 | 12.8 |
| depth_control | 1234 | 200119 | 1.728165 | 840.3 | 9.60 | 11.5 |
| depth_control | 1235 | 200143 | 1.730846 | 884.6 | 9.60 | 12.1 |
| experts_clone | 1234 | 200119 | 1.803145 | 718.5 | 11.30 | 10.9 |
| experts_clone | 1235 | 200143 | 1.716900 | 767.8 | 11.41 | 11.2 |
| experts | 1234 | 200119 | 1.710959 | 715.9 | 11.51 | 11.2 |
| experts | 1235 | 200143 | 1.723946 | 760.9 | 11.52 | 11.9 |

## Paired screening differences

Negative BPB delta favors the arm. Matched means parent/order/exposure only; architecture can change compute.

| Arm minus reference | Seed | BPB delta | Matched |
|---|---:|---:|---|
| moe_copy - dense_control | 1234 | -0.052236 | True |
| moe - moe_copy | 1234 | -0.001913 | True |
| moe - moe_no_rewarm | 1234 | -0.003987 | True |
| depth_stack - moe_control | 1234 | +0.028445 | True |
| depth_terminal - depth_interior | 1234 | -0.021330 | True |
| experts - experts_clone | 1234 | -0.092185 | True |
| experts - depth_control | 1234 | -0.017206 | True |
| moe_copy - dense_control | 1235 | +0.007171 | True |
| moe - moe_copy | 1235 | +0.014983 | True |
| moe - moe_no_rewarm | 1235 | +0.027133 | True |
| depth_stack - moe_control | 1235 | -0.002572 | True |
| depth_terminal - depth_interior | 1235 | -0.018817 | True |
| experts - experts_clone | 1235 | +0.007047 | True |
| experts - depth_control | 1235 | -0.006899 | True |

## Limits

- FP32 screening; 200k continuation targets, below required 100M per growth step.
- Final expert model exceeds 100M parameters.
- Checkpoint tensors unavailable in evidence-only download; payload hashes cannot be reverified.
- Resume proofs are eight-update ordinary stop/resume, not per-growth SIGKILL.
- Throughput uses unique final-history step times, excludes setup/evaluation/checkpoint idle time.
- Expert loads are sampled; parent-family use and sibling co-selection cannot be reconstructed from marginal expert counts.

## Interpretation

- Terminal-preserving depth mapping beats the interior-ending map on both seeds
  by 0.021330 and 0.018817 BPB. This is preliminary support for preserving the
  output-head interface, not a universal depth-growth rule.
- Re-warm versus no re-warm is mixed: -0.003987 and +0.027133 BPB. Do not recommend
  re-warm from these short results alone.
- Perturbed versus copy-only expert expansion is mixed: -0.092185 and +0.007047
  BPB. Perturbation alone is not a demonstrated fix for clone-family starvation.
- Expert expansion improves BPB versus same-parent continuation on both seeds
  (-0.017206 and -0.006899), but useful throughput drops roughly 14-15% and peak
  allocated memory rises from 9.60 to 11.51-11.52 GiB. It also exceeds 100M parameters.
- Expanded runs reach 8 times the even share and 14 zero-token experts in a sampled
  layer on both seeds. This violates the brief's 5-times-share criterion. It is
  a negative routing result, not a successful balanced growth recipe. Loads are
  sampled observations; do not infer persistent dead experts from a single sample.
- Ordinary dense-prefix resume proofs pass all recorded fields on both seeds;
  per-stage hard-kill recovery remains unproven by these downloaded artifacts.

Latest final-attempt metrics contain complete histories. Earlier attempts are
not added again, avoiding duplicated tokens and timing. Older INCOMPLETE
progress.json files remain beside valid final completed.json receipts; the latter
are authoritative only after seal, parent, budget and referenced-file checks.

Conversion-receipt hashes verified: 22/22. Checkpoint tensor contents remain unavailable.
