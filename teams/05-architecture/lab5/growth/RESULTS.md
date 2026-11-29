# DT3 results: figures and evidence tables

These are preliminary two-seed FP32 screening results and bounded recovery tests.
They do not satisfy the required 100M to 500M targets per growth step. The expanded
screen has 115.69M parameters, above the 100M ceiling. Keep the original run intact.

## Held-out comparisons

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

## Speed, memory and optimizer cost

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

## Router balance: failed screen

![Per-layer expert load ratio](figures/expanded-router-load.png)

The heatmaps show every logged layer/update for the perturbed expanded-expert
arms. The colorbar marks the brief's 5x line. Both seeds reach 8x, with up to
14 zero-token experts in a sampled layer. Do not describe this as balanced
growth. Per-expert marginal loads cannot reconstruct parent-family co-selection.

## Recovery from trained endpoints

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

## Reproduce and inspect

```powershell
python teams/05-architecture/lab5/growth/plot_growth_results.py
```

PNG and SVG files are generated from committed evidence; `figures/provenance.json`
records source and output hashes. Plotting requires Matplotlib and NumPy only.
No training is performed.

- [Full screening audit and all 24 stage/seed results](evidence/kaggle-screen-v1/results/REPORT.md)
- [Trained-state recovery results and limitations](TRAINED_RECOVERY_RESULTS.md)
- [Checkpoint/GPU qualification](GPU_RUNTIME_QUALIFICATION.md)
- [Remaining follow-up, budget and recovery obligations](FOLLOWUP_AND_RECOVERY.md)
