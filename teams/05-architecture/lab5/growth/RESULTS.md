# Growth study results: Runs 1, 2 and 3

Read [the experimental narrative](GROWTH_STUDY.md) for methods and arm ancestry. This page contains all three runs' result tables and figures. Each comparison is within its own run/seed; architecture, packing, budget and state policy differ across runs. Lower BPB is better. These short screens do not meet the prescribed 100M-500M tokens per growth step.

- [Run 1](#run-1-growth-operators-and-matched-controls): operators, depth maps and initial LR comparison; no shared expert.
- [Run 2](#run-2-completed-four-stage-shared-channel-screen): inherited sharing and temporary family protection.
- [Run 3](#run-3-lr-warm-up-after-expert-growth): matched warm-up lengths after expansion with cold reset.

## Run 1: growth operators and matched controls

Run 1 uses different architecture and exposure, including an old expanded model above the size band. Preserve its quantitative findings and failures without relabeling them as Run 2. The separate 52.67M LR pair is in-band but remains short.

These are preliminary two-seed FP32 screening results and bounded recovery tests.
They do not satisfy the required 100M to 500M targets per growth step. The expanded
screen has 115.69M parameters, above the 100M ceiling. Keep the original run intact.

### Held-out comparisons

![Two-seed BPB differences](figures/bpb-comparisons.png)

Negative delta favors the first arm. Each comparison matches parent, data order
and exposure within a seed. Architecture changes can change active compute.
No seed averaging or statistical significance is claimed.

| Arm minus reference | Seed 1234 BPB delta | Seed 1235 BPB delta |
|---|---:|---:|
| Copy upcycle - dense continuation | -0.052236 | +0.007171 |
| Perturbed upcycle - copy upcycle | -0.001913 | +0.014983 |
| Re-warm - no re-warm | -0.003987 | +0.027133 |
| Stack depth - MoE continuation | +0.028445 | -0.002572 |
| Terminal depth - interior depth | -0.021330 | -0.018817 |
| Perturbed experts - clone-only experts | -0.092185 | +0.007047 |
| Expanded experts - depth continuation | -0.017206 | -0.006899 |

Terminal-preserving depth beats interior-ending depth on both seeds. Re-warm and
expert perturbation are mixed. Expansion improves BPB against its continuation
control on both seeds, with greater cost and failed router balance. These are
screening findings, not selected production settings.

### Speed, memory and optimizer cost

![Growth throughput and allocated memory](figures/growth-cost.png)

| Stage | Seed | Parameters | Targets | Final BPB | Useful targets/s | Peak GiB | Optimizer % of step |
|---|---:|---:|---:|---:|---:|---:|---:|
| dense | 1234 | 52,628,257 | 1,000,121 | 1.709178 | 1013.1 | 7.55 | 19.5 |
| dense | 1235 | 52,628,257 | 1,000,486 | 1.732638 | 1023.7 | 7.55 | 19.6 |
| moe | 1234 | 52,671,265 | 200,175 | 1.738613 | 1078.0 | 7.87 | 11.4 |
| moe | 1235 | 52,671,265 | 201,014 | 1.762183 | 1135.4 | 7.87 | 11.8 |
| depth_terminal | 1234 | 73,149,217 | 200,103 | 1.709195 | 816.7 | 9.60 | 12.1 |
| depth_terminal | 1235 | 73,149,217 | 202,584 | 1.722413 | 787.8 | 9.60 | 12.8 |
| experts | 1234 | 115,690,273 | 200,119 | 1.710959 | 715.9 | 11.51 | 11.2 |
| experts | 1235 | 115,690,273 | 200,143 | 1.723946 | 760.9 | 11.52 | 11.9 |

Throughput is total unique-step targets divided by summed step time. Evaluation,
startup, writes and idle time are excluded. It is not end-to-end throughput.
Memory is peak allocated memory; it is not a production fit estimate.

### Router balance: failed screen

![Per-layer expert load ratio](figures/expanded-router-load.png)

The heatmaps show every logged layer/update for the perturbed expanded-expert
arms. The colorbar marks the brief's 5x line. Both seeds reach 8x, with up to
14 zero-token experts in a sampled layer. Do not describe this as balanced
growth. Per-expert marginal loads cannot reconstruct parent-family co-selection.

### Recovery from trained endpoints

| Stage | Seed | Imported nonzero Muon buffers | Kill exit | Resumed final update | Recorded state hashes |
|---|---:|---:|---:|---:|---|
| dense | 1234 | 60 | -9 | 6 | Equal |
| depth_terminal | 1234 | 346 | -9 | 6 | Equal |
| experts | 1234 | 628 | -9 | 6 | Equal |
| moe | 1234 | 236 | -9 | 6 | Equal |
| dense | 1235 | 60 | -9 | 6 | Equal |
| depth_terminal | 1235 | 352 | -9 | 6 | Equal |
| experts | 1235 | 631 | -9 | 6 | Equal |
| moe | 1235 | 236 | -9 | 6 | Equal |

All eight new six-update engineering continuations pass. Kill occurs after
backward at update three; restore uses committed update two. Recorded model,
optimizer, RNG, stream, next batch, trace and identity hashes match the
uninterrupted continuation. Final payloads were deleted after comparison, so
the returned text audit checks recorded hashes, not independently reloaded
final tensors. This does not replay the original training trajectory or certify
the full native trainer, G7 DCP, interrupted conversion or distributed recovery.

### Reproduce and inspect

```powershell
python teams/05-architecture/lab5/growth/plot_growth_results.py
```

PNG and SVG files are generated from committed evidence; `figures/provenance.json`
records source and output hashes. Plotting requires Matplotlib and NumPy only.
No training is performed.

- [Full screening audit and all 24 stage/seed results](evidence/kaggle-screen-v1/results/REPORT.md)
- [Trained-state recovery results and limitations](RECOVERY_EVIDENCE.md#trained-recovery-results)
- [Checkpoint/GPU qualification](https://github.com/udisinghania/era-v5-lab/blob/c8b210715620fc143a6cd83f4ad6354bc991788d/teams/05-architecture/lab5/growth/GPU_RUNTIME_QUALIFICATION.md)
- [Remaining follow-up, budget and recovery obligations](https://github.com/udisinghania/era-v5-lab/blob/c8b210715620fc143a6cd83f4ad6354bc991788d/teams/05-architecture/lab5/growth/FOLLOWUP_AND_RECOVERY.md)

## Run 2: completed four-stage shared-channel screen

Twenty continuations completed across two seeds, with 2.75M requested scored targets per continuation and whole-batch rounding: **55,030,260 aggregate targets in 6h44m** on T4x2, FP32. The source dense checkpoints are reused and their approximately 1M-target training histories are additional lineage cost, not erased or multiplied per arm.

The four stages contain 52,628,257 → 52,671,265 → 62,910,241 → 92,462,881 parameters. This satisfies the experiment size band. The continuation token budget remains below TSAI's protocol. See [the complete recipe](DT3_DELIVERY.md) for each operation and the twenty-job inventory.

### Final expert-growth endpoints

Lower full-held-out BPB is better; all final models have 92,462,881 parameters.

| Policy | Shared initialization / protection | Seed 1234 | Seed 1235 | Mean |
|---|---|---:|---:|---:|
| A | Fixed / probability-plus-bias sampling | 1.444757 | 1.488989 | 1.466873 |
| B | Informed / same sampling | 1.457626 | 1.493469 | 1.475548 |
| C | Fixed / distinct-family sampling | 1.442925 | 1.489593 | 1.466259 |
| D | Informed / distinct-family sampling | 1.449878 | 1.488220 | 1.469049 |

C has the lowest mean narrowly, not a decisive win. Its mean advantage over A is 0.000615 BPB and its direction changes across seeds. D improves over B in both seeds by 0.007748 / 0.005249 BPB, but does not consistently beat the fixed-shared alternatives. Informed selection alone is worse than A at both final endpoints. Two seeds do not establish statistical significance or a production policy.

![Run 2 matched expert-growth recovery](figures/run2/recovery.png)

*Matched exposure within each seed; curves compare final A-D policies, not Run 1 versus Run 2.*

### Depth mappings

| Branch / seed | Terminal-ending BPB | Interior-ending BPB | Interior minus terminal |
|---|---:|---:|---:|
| Fixed / 1234 | 1.539673 | 1.540194 | +0.000520 |
| Fixed / 1235 | 1.531657 | 1.528192 | -0.003465 |
| Informed / 1234 | 1.549900 | 1.538571 | -0.011329 |
| Informed / 1235 | 1.533445 | 1.533458 | +0.000013 |

The result is mixed. The final branches retain the predeclared terminal parent; we do not retrospectively choose the lowest short-run candidate. The copied head is unfamiliar with the new terminal representation at conversion, but trains during continuation. The delivery map specifies further validation/repair if an interior candidate is adopted.

![Run 2 depth-map recovery](figures/run2/depth.png)

*Terminal/interior preferences differ by sharing branch and seed. Stage 4 retains the predeclared terminal parent.*

### Routing failure and cost

Every final policy reaches 8x even-share load somewhere in recorded layer/batch observations. The family constraint prevents sibling co-selection in all 80 recorded protected layer/batch observations, but concentration returns after the window. Zero-load experts are batch observations, not proof of permanent death. Engineering PASS is not router acceptance.

Step throughput is approximately 1,876-1,936 targets/s for upcycling, 1,693-1,755 for depth, and 1,512-1,578 for expert growth. Peak allocation is approximately 7.66 / 8.48 / 9.79 GiB. Final-stage per-continuation wall rates are approximately 1,060-1,115 targets/s; these are not whole-pipeline rates including all preparation/calibration. Arithmetic mean optimizer fractions span about 7.84%-10.64% across runs. Direct GPU idle time is unmeasured.

![Run 2 sampled load concentration](figures/run2/routing.png)

![Run 2 sibling co-selection](figures/run2/families.png)

*Family protection prevents sibling co-selection during its window, but does not establish lasting balance.*

The prototype evaluates all experts before masking. Logical fixed top-k is not evidence of constant actual training compute. No target-scale throughput or memory fit is extrapolated from these numbers.

### Integrity and evaluation replay

Evidence ZIP SHA-256: `9756c5adeddef1e1ddadfa6788622bf06b85f163ad2bf0b593222094529164c9`.

The local analysis passed 345 checks of code hashes, raw summaries/metrics, matched exposure and BPB arithmetic. Every full-held-out evaluation scores 549,042 tokens against 3,775,551 original UTF-8 bytes. All 20 downloaded checkpoint files passed 244 CPU integrity/state checks; eight retain full resume fields and twelve are intentionally model-only after compaction.

Repeated evaluation of seed-1234 fixed-upcycle endpoint gives BPB 1.927246787585543 twice; informed gives 1.6787853996660747 twice. Each pair has exactly equal summed NLL and unchanged model state. free GPU / PyTorch 2.5.1 replay differs from Kaggle's endpoint by about 1.54e-8 / 6.16e-10. This supports endpoint repeatability across the tested environments, not an exact-runtime resume proof. The late upcycle swings remain training-time observations with an unresolved cause; discarded penultimate checkpoints were not replayed.

The scoped audit, source tables, checkpoint verification and evaluation replay are published under `evidence/run2-study/`. Large raw archives and tensor payloads remain separately saved inputs, identified by their hashes.

### Claims and limits

We have concrete inherited growth comparisons, role/strict-transfer machinery and recorded recovery coverage. We do not establish superiority to staying at the parent or training the final model from scratch: the current screen lacks the corresponding matched ungrown/scratch controls. All target paths and interface repairs remain proposed; full-token, distributed-fit and router-health requirements are unfulfilled.

## Run 3: LR warm-up after expert growth

| Warm-up | Seed 1234 BPB | Seed 1235 BPB | Descriptive mean | Warm-up updates |
|---|---:|---:|---:|---:|
| 0% | 1.454209 | **1.489816** | **1.472013** | 0 |
| 1% | **1.451904** | 1.499611 | 1.475758 | 7 |
| 5% | 1.452887 | 1.494577 | 1.473732 | 34 |

No consistent two-seed winner; zero warm-up has the lowest descriptive mean. Retain 5% only as the declared provisional reference. Six runs, all groups cold-reset, 16,507,212 aggregate targets. Every step clips and all runs fail routing concentration. [Full Run 3 report and graphs](RUN3_LR_RESULTS.md) explains matching, metric scope and the remaining limits.

![Run 3 measured BPB recovery](figures/run3/recovery.png)

*Five held-out points per run; behavior during the seven- or 34-update warm-up is not resolved.*

![Run 3 gradients and LR schedules](figures/run3/stability.png)

*0%/1%/5% warm-up means 0/7/34 updates. All groups cold-reset; Muon/AdamW peaks remain 0.006/0.001. Clipping occurs at every update.*

![Run 3 routing and family observations](figures/run3/routing.png)

*All arms first breach 5x in the update-70 sample after protection ends at 68. Sampling does not locate exact collapse onset; warm-up does not repair routing health.*

## Recovery and integration are separate evidence

[Trained-stage recovery](RECOVERY_EVIDENCE.md#trained-recovery-results) and [tiny synthetic GPU recovery](RECOVERY_EVIDENCE.md#current-runtime-gpu-results) test restoration mechanics, not growth quality. The latter records 132 reported checks/eight SIGKILL receipts and sampled GPU utilization. Direct idle for Runs 1-3 remains unmeasured.

Implementation is separate in [#1137](https://github.com/theschoolofai/era-v5-lab/pull/1137): all five follow-ups are integrated and CPU validation records 640 passes, 16 skips and 125 passing subtests, plus 41 G10 tests. These later checks do not retroactively change the experimental source revisions.

Plans do not state a production model scale. Recommendations remain a proposed solution, to be tested to TSAI's protocol at the production scale TSAI sets.
