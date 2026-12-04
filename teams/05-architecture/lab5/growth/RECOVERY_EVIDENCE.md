# Recovery evidence and qualification

<a id="current-runtime-gpu-results"></a>
<a id="current-runtime-gpu-results-current-runtime-gpu-recovery-results"></a>
## Current-runtime GPU recovery results

1 December 2026. Tiny synthetic engineering qualification, not growth-quality evidence.

<a id="current-runtime-gpu-results-recovery-result"></a>
### Recovery result

Both seeds (1234/1235) pass dense, inherited shared-expert upcycle, depth growth and 8-to-16 expert growth on free GPU, PyTorch 2.11.0+cu130 / CUDA 13.0, FP32. The returned records report **132 passing checks across eight stage/seed cases**.

Every stage has a recorded SIGKILL return code of -9 after a native checkpoint at update four. Baseline and resumed runs finish at update eight with matching final-model summaries. Each MoE pause is inside the six-update routing window; the routing/loss/RNG/optimizer/data-position checks report exact continuation and ordinary routing resumes after the window. Nonzero Muon state at interruption is exercised.

The local audit verifies the expected source-manifest hash, all stage/check records, eight kill receipts, update/window boundaries and independent agreement of baseline/resumed final-model summary hashes. Native tensor payloads are not in this compact ZIP, so the local audit does not independently recompute their contents.

<a id="current-runtime-gpu-results-sampled-gpu-zero-utilization-intervals"></a>
### Sampled GPU zero-utilization intervals

| GPU | Covered sampled seconds | Estimated zero-utilization seconds |
|---|---:|---:|
| 0 | 114.781 | 88.596 |
| 1 | 114.781 | 84.222 |

There are 110 sampling observations and zero reported probe errors. Local recomputation matches the returned arithmetic. Intervals over three seconds are excluded. These are coarse interval estimates from approximately one-second sampling over the entire qualification, including subprocess startup, CPU conversion, evaluation and checkpointing. They do not identify the cause of each wait, quantify exact GPU idle, or describe training-only utilization. They cannot be transferred to Runs 1-3.

<a id="current-runtime-gpu-results-evidence-and-boundaries"></a>
### Evidence and boundaries

- [Audited receipts and source/archive hashes](evidence/current-runtime-gpu/verification.json)
- [Raw utilization samples and arithmetic](evidence/current-runtime-gpu/gpu-utilization.json)
- [Qualification scope and launch guide](RECOVERY_EVIDENCE.md#current-runtime-qualification)

The uploaded evidence archive is pinned by SHA256 in verification.json. This closes GPU qualification for the tiny native-checkpoint path and probability-plus-bias window. It does not certify real-shard loader/DCP recovery, family-distinct C/D routing, arbitrary mid-update interruption, publication atomicity, quality at 49M-100M parameters, protocol-length exposure or EP8 execution. Interior-terminal repair remains documented but untrained.

<a id="current-runtime-qualification"></a>
<a id="current-runtime-qualification-current-runtime-recovery-qualification"></a>
## Current runtime recovery qualification

This opt-in engineering check uses the current G5 trainer, model, optimizer factory, growth operators and native checkpoint path. It leaves training defaults and Runs 1-3 unchanged.

<a id="current-runtime-qualification-what-runs"></a>
### What runs

Two independent seeds (1234/1235), one free GPU each, FP32. Eight updates per stage: trained functional dense, inherited dense-channel MoE with an always-on shared expert, terminal-preserving depth growth, then 8-to-16 expert growth. This is a tiny width-16 synthetic fixture, not a 49M-100M quality experiment.

For every stage, run an eight-update baseline; run four updates, write a native checkpoint, pause the worker and hard-kill its process; resume the saved state to update eight. In MoE stages, update four lies inside the six-update probability-plus-bias sampling window. Updates seven/eight exercise ordinary routing after the window.

Compare exact model/optimizer/data-position/RNG/loss/routing traces, stage identity and lineage. Confirm nonzero Muon state at interruption. Conversion uses strict loading, audited role-aware migration and receipts. The upcycle explicitly enables the post-growth sampling policy without changing inherited source tensors.

<a id="current-runtime-qualification-inputs-and-launch"></a>
### Inputs and launch

Attach only `g5-current-runtime-qualification.zip` as a Kaggle dataset. Import `g5-current-runtime-qualification.ipynb`, select free GPU x2, then Save Version / Run All. No old data archive or trained checkpoint download is needed. The notebook verifies archive and per-file hashes before launching. Python dependencies: PyTorch, NumPy, PyYAML and pytest; it uses the provided Kaggle environment and does not replace PyTorch.

The evidence ZIP is written in a finally block on success or Python-level failure. A hard platform termination can still prevent that export; use a saved background version. Download `g5-current-runtime-evidence.zip` after completion. The 30-minute notebook cap is a limit, not a measured completion estimate.

<a id="current-runtime-qualification-explicit-boundaries"></a>
### Explicit boundaries

- Synthetic token bytes and a patched KAS prior initializer are test fixtures. No official held-out BPB, real-data inheritance quality or trained-study checkpoint replay is claimed.
- This checks native checkpoints, not G7 DCP/distributed recovery, the packed mixture loader on GPU, arbitrary mid-update crashes or checkpoint-publication atomicity.
- The family-distinct C/D override is not enabled here. Existing historical family-constraint checks retain their original scope.
- The notebook additionally samples nvidia-smi utilization at approximately one-second intervals. Estimated zero-utilization duration excludes gaps over three seconds and includes startup/evaluation/checkpointing. It is not an exact idle measurement or wait-cause attribution.

Tables record process elapsed, summed step/batch-fetch/optimizer time and GPU memory where available. Direct GPU idle remains unmeasured; elapsed minus training time is not labelled idle.
- Target eight-GPU fit, interior-head adaptation and protocol-length quality remain proposed validation.

<a id="current-runtime-qualification-interior-ending-head-procedure"></a>
### Interior-ending head procedure

The proposed follow-up retains the interior-ending result, compares it with the terminal map and a declared terminal-repair map at equal depth/parameters/exposure, and trains all required parameters during recalibration. Compare initial jump, recovery, final BPB, stability and cost, then revalidate gates before changing the parent. No unannounced head-only freeze is introduced. This comparison is documented in DT3_DELIVERY.md and has not run.

<a id="current-runtime-qualification-evidence-status"></a>
### Evidence status

GPU execution is complete for both seeds; see [GPU results](RECOVERY_EVIDENCE.md#current-runtime-gpu-results). CPU results are recorded separately after execution. Existing study evidence is not rewritten or upgraded by this qualification.

<a id="current-runtime-qualification-completed-cpu-rehearsal"></a>
### Completed CPU rehearsal

Both seeds pass all four stages: 132 comparisons across eight stage/seed cases, using the final driver. Compact records are in [current-runtime-cpu](https://github.com/udisinghania/era-v5-lab/blob/c8b210715620fc143a6cd83f4ad6354bc991788d/teams/05-architecture/lab5/growth/evidence/current-runtime-cpu/provenance.json). These CPU records remain separately scoped; the later GPU result is linked above.

<a id="current-runtime-qualification-corrected-self-contained-package"></a>
### Corrected self-contained package

The corrected archive includes the canonical `experiments/plan_v1.md` read by configuration provenance and the shared `teams/04-ke2/fixtures/kas_v2/kas_v2_fixture.npz` read by KASCodec. Both are consumed unchanged. The first archive omitted these dependencies; a plan-only repair is superseded. ZIP and extracted-dataset layouts are both supported with per-file hash checks.

<a id="current-runtime-qualification-returned-gpu-evidence"></a>
### Returned GPU evidence

Both free GPU seeds pass all four stages (132 reported checks, eight SIGKILL receipts). [GPU results](RECOVERY_EVIDENCE.md#current-runtime-gpu-results) records the independent receipt audit and sampled utilization. This does not upgrade real-shard/DCP or growth-quality claims.

<a id="trained-recovery-results"></a>
<a id="trained-recovery-results-trained-state-sigkill-recovery-audited-results"></a>
## Trained-state SIGKILL recovery: audited results

**PASS: eight comparisons**, four trained stage endpoints and two seeds.

Runtime: Torch 2.11.0+cu130, CUDA13.0, independent free GPU per seed.

| Stage | Seed | SIGKILL exit | Replay final step | State checks |
|---|---:|---:|---:|---|
| dense | 1234 | -9 | 6 | PASS |
| depth_terminal | 1234 | -9 | 6 | PASS |
| experts | 1234 | -9 | 6 | PASS |
| moe | 1234 | -9 | 6 | PASS |
| dense | 1235 | -9 | 6 | PASS |
| depth_terminal | 1235 | -9 | 6 | PASS |
| experts | 1235 | -9 | 6 | PASS |
| moe | 1235 | -9 | 6 | PASS |

<a id="trained-recovery-results-what-passed"></a>
### What passed

Each continuation imports verified trained weights and optimizer state, retaining
real nonzero Muon momentum, the sampler and source RNG. It uses a new declared
six-update schedule with two-update warm-up and positive peak rates. An actual
SIGKILL occurs after update three backward, before optimizer update. Restore
starts from atomically committed update two and finishes six without resetting
warm-up. All recorded model, optimizer, CPU/CUDA/Python/NumPy RNG, stream, next
batch, trace, step and identity hashes match the uninterrupted branch. Weights
change from the imported trained source. Imported source hashes match the eight
previously verified checkpoint payloads.

<a id="trained-recovery-results-evidence-verification"></a>
### Evidence verification

Archive SHA256: `c413926509d153f05b194ae3fe9a1e52b061f8eeaa106cade2fb8910f6dd1e7f`.
Plan SHA256: `45b42a1bb0b7812d755973fd34540ebb63a5982d648b658c462c630863235640`.

Verified 228 archived source/asset hashes. The declared KAS fixture NPZ is absent
from this text-only archive; its hash is independently verified against the
original uploaded package. Source hashes in every import identity, comparison
plan pins, signal records, stage completion steps and per-seed summaries agree.
Earlier failed packaging attempts remain in logs; they are not counted as passes.

See `evidence/trained-state-recovery/verification.json`, per-stage comparisons,
kill proofs, import receipts and runtime/plan/source manifests.

<a id="trained-recovery-results-limits"></a>
### Limits

- Six-update new engineering continuations from trained endpoints; not replay of historical screening trajectories.
- Single-process per seed; independent free GPUs, not distributed execution.
- Controlled kill after backward at step 3; restore committed step 2. No interrupted conversion-write claim.
- Final replay tensor payloads were deliberately removed after comparison; audit checks recorded equal hashes rather than independently rehashing final tensors.
- No full-budget quality result or routing recovery established.

<a id="trained-recovery-results-auxiliary-record-storage"></a>
### Auxiliary record storage

Primary comparisons and `kill-proof.json` files remain at their original paths. Auxiliary logs and historical diagnostic bundles are available through [the immutable archive index](ARCHIVE_INDEX.md). The review cleanup adds no recovery claim and changes no retained proof hash.
