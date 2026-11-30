# Current status and historical state-transfer note



The original note below is historical. Its optimizer-grouping blocker and statement that CUDA replay is unverified are superseded by later bounded evidence. They must not be read as the current status.



- Historical initial mechanics: tiny CPU conversion/migration/checkpoint tests described below.

- Earlier trained screen:24 receipts, two seeds, short budgets; its expanded115.69M model is outside the size band. The re-warm pair itself is52.67M and has mixed results.

- Corrected shared-channel candidate:52.63M->52.67M->62.91M->92.46M. Two-seed GPU qualification records20 continuations and12 new-transition SIGKILL proofs. These are engineering results, not trained-endpoint or distributed certification.

- Current background2.75M-per-continuation study: running as reported by the owner; outputs not yet received. Lost interactive output is not counted as completed evidence.

- Shared all 2D Muon/1D AdamW grouping is in the tested candidate; the old embedding-AdamW mismatch is historical. New changes cannot be assumed covered by prior tests.

- Same-machine checkpoint replay is different from surviving deletion of a temporary Kaggle session. Background execution/version outputs do not constitute off-machine mid-run checkpoint backup.

- Target paths remain provisional because #906 approval was withdrawn. Token-budget compliance, distributed fit, idle instrumentation and current trained results remain open.



## Historical note retained for provenance



# Optimizer transfer, stage checkpoints and recovery



State-transfer and local checkpoint machinery are implemented and tested. **Native trainer integration and production training readiness are not yet established.** Checks use tiny synthetic CPU fixtures, with the unchanged lab model, Muon class, AdamW, sampler and atomic payload writer.



## Growth transition



`growth_optimizer.py` verifies the conversion receipt against its source and converted target before migrating state. It audits complete membership: every 2D matrix uses Muon, every 1D parameter AdamW, no Muon decay, SGD, frozen or omitted parameters. Wrong-shaped/nonfinite optimizer buffers are rejected.



- Unchanged roles keep state, including head/input Muon buffers and 1D AdamW moments/counters.

- Partitioned/perturbed FFNs, changed routers, expanded experts and additional depth copies reset state explicitly. The first occurrence of each source layer keeps its state; additional copies reset.

- Every target parameter has a copy/reset receipt. Source state is not aliased. Target group settings remain those declared for the new stage; old group LR values are not copied silently.

- The fixture carries sampler/RNG across transitions. Target construction preserves Torch RNG; conversion noise uses private per-key generators.

- New stages start at step zero with a declared schedule, retaining cumulative token exposure. This differs from ordinary resume.



`checked_native_optimizer` calls and audits the existing factory; it substitutes no implementation. The inspected local factory fails with:



```text

embedding.projection.weight: 2D parameter must use muon, got adamw

```



The recovery fixture instantiates the existing lab Muon/AdamW classes with TSAI's shape membership. This is test-only composition, not a patch or certification of `train_week2.py` grouping. Pin the authoritative update before compliant native training.



## Same-stage checkpoint and resume



`growth_checkpoint.py` binds checkpoints to stage/run, model, schedule, artifacts, data, code, environment and lineage. It saves model/static KAS buffers (including derived nonpersistent head buffers), complete optimizer state and named group order, sampler cursor/order/private RNG, CPU/CUDA RNG where initialized, Python/NumPy RNG, step/token accounting, caller trace and next-batch identity.



The existing native writer publishes an immutable payload; an atomic JSON manifest commits last. Identical completed payloads are reused. Wrong identity/checksum, roles/shapes/dtypes, group settings, LR progress, sampler or static buffers are rejected. Pending router counters cannot masquerade as completed-update checkpoints.



Resume restores the saved WSD point and all state, without conversion, momentum reset or restarted warmup. This is **single-writer local machinery**, not Team 7 distributed/fenced checkpoint validation, cross-device replay or partial-accumulation recovery.



## Verification



**56 unit tests pass:** 44 model-conversion and 12 state/checkpoint checks. A separate-process checker also hard-kills workers and verifies **18 paths across eight stages**:



| Stage | Resume paths |

|---|---:|

| Functional dense | 2 |

| Sparse upcycle | 4 |

| Depth: terminal stack | 2 |

| Depth: interposed | 2 |

| Depth: interior ending | 2 |

| Expert growth with re-warm | 2 |

| Expert growth without re-warm | 2 |

| Combined depth/expert path | 2 |



Every stage tests early and stable committed checkpoints containing nonzero Muon buffers. The no-warm arm has no warmup. Upcycling also tests kills after payload publication/before manifest commit and after commit. Replay uses the previous committed checkpoint and reuses the complete orphan payload where applicable.



Resumed and uninterrupted runs match **exactly** for model/optimizer/sampler/RNG hashes, progress/loss/LR traces and next batch. Resume never invokes the stage bootstrap/conversion again. This is same-environment deterministic CPU evidence; CUDA replay is unverified.



The tiny fixture uses eight updates per stage with 50% warmup and 25% decay to exercise boundaries quickly. These are not training-recipe recommendations or the required 49M–100M architecture experiments. No compatible trained 52.6M source, BPB, head/router recovery or throughput result is established.



## Reproduce from repository root



```powershell

python teams/05-architecture/tests/test_week2_growth_state.py -v

python teams/05-architecture/harness/check_growth_recovery.py --work-root C:/path/work --out C:/path/evidence

```



The checker starts hidden Windows child processes, keeps checkpoints/logs in a new work directory, and emits `growth-recovery-evidence.json`, recording the native-factory audit separately. No GPU job, sustained training or Kaggle upload starts.



Next: native experiment-runner integration, authoritative optimizer update, real data/held-out preparation, BPB/recovery and performance instrumentation. Both final target-model recipes and main-run readiness remain separate deliverables.


## Dependency reconciliation, 30 November

#906, #1006 and #893 are merged in main. Current integration supersedes earlier pending-dependency notes above; historical experiment pins remain historical. Target calculations now read canonical corrected #906 files. Packed growth preparation consumes #1006 and requires a matching `--leak-check` report. No historical run is retroactively certified. Plans do not state a production model scale. This is a proposed solution, to be tested to TSAI's protocol at the production scale TSAI sets.
