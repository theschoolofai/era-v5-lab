# Run 3: LR warm-up length after Arm A expert growth

**All six runs completed. No consistent warm-up winner across the two seeds.** These are cold-optimizer-reset early screens, not a production recommendation.

**proposed solution, to be tested to TSAI's protocol.** Plans do not state a production model scale. Any transfer is a proposal for validation **at the production scale TSAI sets**.

## Final held-out BPB

| Warm-up | Seed 1234 | Seed 1235 | Descriptive mean | Warm-up updates |
|---|---:|---:|---:|---:|
| 0% | 1.454209 | 1.489816 | 1.472013 | 0 |
| 1% | 1.451904 | 1.499611 | 1.475758 | 7 |
| 5% | 1.452887 | 1.494577 | 1.473732 | 34 |

1% is best in seed 1234; 0% is best in seed 1235. Zero warm-up has the lowest mean, but the paired signs disagree. Versus 0%, 1% changes BPB by -0.002305 / +0.009795 and 5% by -0.001323 / +0.004761. With two seeds these means do not establish an optimum or statistical significance.

Follow the predeclared decision rule: **retain 5% as the provisional reference when rankings conflict**, not as a proven winner. No main-run recipe change is justified by this screen alone. All three settings finish below their initial BPB in both seeds.

![Measured held-out observations](figures/run3/recovery.png)

Five held-out evaluations per run: updates 0, 169, 338, 507, 676. Lines guide the eye; intermediate BPB is unmeasured. The first post-growth evaluation is later than either warm-up boundary, so quality/recovery during the 7- or 34-update warm-up cannot be resolved.

## Matching and scope

The 92,462,881-parameter stage expands trained terminal-depth weights from 8 to 16 routed experts (top-2) and retains one width-256 shared expert. Routed width is 160, depth ten and model width 768. Seeds are 1234/1235; FP32, T4×2, two packed rows of length 2048 and microbatch one. Every group starts with empty optimizer state. This does not reproduce Run 2 momentum migration.

Each run completed 676 updates. Seed 1234 has 2,751,723 scored targets per arm; seed 1235 has 2,750,681. Aggregate: **16,507,212**. Muon peak 0.006, AdamW peak 0.001, common 10% decay and 68-update probability-plus-bias routing window. No family constraint, A7x, A8, z-loss or batch sweep is added.

**12,400 audit checks passed**: original code ledger, per-seed initializer hashes, matched config/control fields, data-prefix and exposure plans, raw/result row agreement, every per-step LR, routing-window activity and held-out BPB denominators/arithmetic. Separate CPU checkpoint verification also passed **9,824 checks** over two initializers and all six final native checkpoints: cold optimizer state, trained inherited tensors, final model hashes, finite model/optimizer tensors, identity, sampler position and window/lineage. This is integrity/state evidence, not a new interruption replay. No new resume or kill test is inferred from saved states.

## Stability, routing and cost

![Early gradients and LR schedule](figures/run3/stability.png)

Clip threshold 1.0 fires at **all 676 updates in every run**. Warm-up does not remove clipping in this setup; early gradient norms reflect the fixed clip/optimizer/data regime and cannot be pooled with another model or batch.

| Seed / warm-up | Warm-up targets | Max gradient norm | Useful targets/s | Peak GiB | Optimizer share | Last zero-load slots / 160 |
|---|---:|---:|---:|---:|---:|---:|
| 1234 / 0% | 0 | 29.84 | 1555 | 9.79 | 9.5% | 92 |
| 1234 / 1% | 28,312 | 25.14 | 1551 | 9.79 | 9.6% | 77 |
| 1234 / 5% | 138,249 | 26.68 | 1551 | 9.79 | 9.6% | 79 |
| 1235 / 0% | 0 | 23.97 | 1494 | 9.79 | 10.8% | 49 |
| 1235 / 1% | 28,542 | 24.03 | 1499 | 9.79 | 10.6% | 58 |
| 1235 / 5% | 138,745 | 26.83 | 1498 | 9.79 | 10.7% | 50 |

Every run reaches **8× even-share** in sampled expert loads. Last load samples are at update 670, not the final update 676. Zero-load slots are batch-level expert/layer observations, not proof of permanently dead experts. LR warm-up is not a routing-health fix here; DT4 owns routing remedies.

Useful throughput uses summed training-step time, excluding evaluation/setup/checkpoint overhead. Optimizer share is time-weighted within each run. Direct GPU idle is unmeasured. Notebook logs show approximately 2h12m total execution after startup, not including queue wait.

## Growth-family diagnostics

All six runs first breach the 5× even-share line in the **update-70 sample**, immediately after the common window ends at 68. With ten-update sampling, this is an observed boundary, not the exact collapse onset. The maximum reaches 8× in every run.

![Sampled concentration and sibling selection](figures/run3/routing.png)

The shaded region is the approximate 275k-target sampling window. Sibling co-selection is measured from actual selected expert IDs over valid token/layer observations, not reconstructed from marginal loads. It is not constrained in Arm A. Lines connect sampled batches; unlogged peaks are unknown.

| Seed | Last sample: 0% siblings | 1% siblings | 5% siblings |
|---|---:|---:|---:|
| 1234 | 13.44% | 10.69% | 4.28% |
| 1235 | 13.59% | 11.96% | 12.19% |

At the last sampled batch, 5% has fewer sibling co-selections than 0% in both seeds. That descriptive endpoint does not establish healthy routing, persistent specialization or a warm-up winner: every run still fails concentration, and BPB rankings conflict.

## Reproduce

From the repository root, with the saved Run 3 output folder (including its source files, initializer and native checkpoint payloads):

```text
python teams/05-architecture/lab5/growth/audit_lr_run3.py --root PATH_TO_SAVED_RUN3_OUTPUT --out NEW_AUDIT_DIRECTORY
python teams/05-architecture/lab5/growth/verify_lr_run3_checkpoints.py --root PATH_TO_SAVED_RUN3_OUTPUT --audit NEW_AUDIT_DIRECTORY/audit.json --out NEW_AUDIT_DIRECTORY
python teams/05-architecture/lab5/growth/plot_lr_run3.py
```

The first command verifies the exact frozen package and writes matched-control/metrics tables; the second reads saved tensors on CPU without training or resume. The third rebuilds the three PNG/SVG figures from committed audited tables and writes input/output hashes. Plotting needs Matplotlib and NumPy; checkpoint inspection needs PyTorch. Scripts do not launch training or alter source inputs. Exact package/evidence hashes are in [provenance](evidence/lr-length-v1/provenance.json). The retained `package.json` is the original pre-run build manifest: its `NOT_RUN` / `SKIPPED_BY_USER` flags record preparation and the omitted qualification, not the returned training completion status. Returned completion is recorded in `audit.json` and the native-checkpoint verification.

## Files and limits

[Audit](evidence/lr-length-v1/audit.json), [endpoints](evidence/lr-length-v1/endpoints.csv), [held-out observations](evidence/lr-length-v1/evaluations.csv), [training observations](evidence/lr-length-v1/training.csv) and [routing observations](evidence/lr-length-v1/routing.csv) hold the compact audited records. [Checkpoint verification](evidence/lr-length-v1/checkpoint-verification.json) records the separate CPU state/hash checks. The audit commands regenerate the full per-check outcomes externally; repetitive per-step assertion lists are not duplicated in the PR. No source inputs or returned payloads were modified.

Only two seeds; 2.75M requested targets per growth continuation is below 100M–500M. No optimizer-policy comparison, production-scale transfer or new integrated-main GPU qualification is established. Sparse held-out sampling and persistent routing collapse limit interpretation. No fourth broad run is justified by these results alone.
