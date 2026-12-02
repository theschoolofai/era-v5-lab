# Current runtime recovery qualification

This opt-in engineering check uses the current G5 trainer, model, optimizer factory, growth operators and native checkpoint path. It leaves training defaults and Runs 1-3 unchanged.

## What runs

Two independent seeds (1234/1235), one free GPU each, FP32. Eight updates per stage: trained functional dense, inherited dense-channel MoE with an always-on shared expert, terminal-preserving depth growth, then 8-to-16 expert growth. This is a tiny width-16 synthetic fixture, not a 49M-100M quality experiment.

For every stage, run an eight-update baseline; run four updates, write a native checkpoint, pause the worker and hard-kill its process; resume the saved state to update eight. In MoE stages, update four lies inside the six-update probability-plus-bias sampling window. Updates seven/eight exercise ordinary routing after the window.

Compare exact model/optimizer/data-position/RNG/loss/routing traces, stage identity and lineage. Confirm nonzero Muon state at interruption. Conversion uses strict loading, audited role-aware migration and receipts. The upcycle explicitly enables the post-growth sampling policy without changing inherited source tensors.

## Inputs and launch

Attach only `g5-current-runtime-qualification.zip` as a Kaggle dataset. Import `g5-current-runtime-qualification.ipynb`, select free GPU x2, then Save Version / Run All. No old data archive or trained checkpoint download is needed. The notebook verifies archive and per-file hashes before launching. Python dependencies: PyTorch, NumPy, PyYAML and pytest; it uses the provided Kaggle environment and does not replace PyTorch.

The evidence ZIP is written in a finally block on success or Python-level failure. A hard platform termination can still prevent that export; use a saved background version. Download `g5-current-runtime-evidence.zip` after completion. The 30-minute notebook cap is a limit, not a measured completion estimate.

## Explicit boundaries

- Synthetic token bytes and a patched KAS prior initializer are test fixtures. No official held-out BPB, real-data inheritance quality or trained-study checkpoint replay is claimed.
- This checks native checkpoints, not G7 DCP/distributed recovery, the packed mixture loader on GPU, arbitrary mid-update crashes or checkpoint-publication atomicity.
- The family-distinct C/D override is not enabled here. Existing historical family-constraint checks retain their original scope.
- The notebook additionally samples nvidia-smi utilization at approximately one-second intervals. Estimated zero-utilization duration excludes gaps over three seconds and includes startup/evaluation/checkpointing. It is not an exact idle measurement or wait-cause attribution.

Tables record process elapsed, summed step/batch-fetch/optimizer time and GPU memory where available. Direct GPU idle remains unmeasured; elapsed minus training time is not labelled idle.
- Target eight-GPU fit, interior-head adaptation and protocol-length quality remain proposed validation.

## Interior-ending head procedure

The proposed follow-up retains the interior-ending result, compares it with the terminal map and a declared terminal-repair map at equal depth/parameters/exposure, and trains all required parameters during recalibration. Compare initial jump, recovery, final BPB, stability and cost, then revalidate gates before changing the parent. No unannounced head-only freeze is introduced. This comparison is documented in DT3_DELIVERY.md and has not run.

## Evidence status

GPU execution is complete for both seeds; see [GPU results](CURRENT_RUNTIME_GPU_RESULTS.md). CPU results are recorded separately after execution. Existing study evidence is not rewritten or upgraded by this qualification.

## Completed CPU rehearsal

Both seeds pass all four stages: 132 comparisons across eight stage/seed cases, using the final driver. Compact records are in [current-runtime-cpu](https://github.com/udisinghania/era-v5-lab/blob/c8b210715620fc143a6cd83f4ad6354bc991788d/teams/05-architecture/lab5/growth/evidence/current-runtime-cpu/provenance.json). These CPU records remain separately scoped; the later GPU result is linked above.

## Corrected self-contained package

The corrected archive includes the canonical `experiments/plan_v1.md` read by configuration provenance and the shared `teams/04-ke2/fixtures/kas_v2/kas_v2_fixture.npz` read by KASCodec. Both are consumed unchanged. The first archive omitted these dependencies; a plan-only repair is superseded. ZIP and extracted-dataset layouts are both supported with per-file hash checks.

## Returned GPU evidence

Both free GPU seeds pass all four stages (132 reported checks, eight SIGKILL receipts). [GPU results](CURRENT_RUNTIME_GPU_RESULTS.md) records the independent receipt audit and sampled utilization. This does not upgrade real-shard/DCP or growth-quality claims.
