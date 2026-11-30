# Seeded sparse upcycling mechanics

This extends the [copy-only reference](COPY_REFERENCE.md) to an inherited eight-expert, top-2 model. It is model-state conversion and untrained CPU evidence; there is no trained source, optimizer update, checkpoint migration or quality-recovery result yet.

## Conversion policy

- Source: the lab's functional dense configuration (one expert, top-1, no shared experts), eight layers, width 768, dense FFN width 1536, KAS V2.
- Target: eight experts of width 192 per layer, top-2, no shared experts. All other model roles/settings stay unchanged.
- Each expert inherits a fixed source neuron slice. Gate/up rows and matching down columns use the same indices. The converter never substitutes randomly initialized expert matrices.
- Add independently seeded CPU Gaussian perturbations normalized to RMS `0.001 × inherited matrix RMS`, before the explicit factor-eight down-output scaling. A zero-RMS inherited slice remains zero. Record requested/realized RMS, delta hash and seed per matrix.
- Initialize only the new router from a separately seeded normal distribution, standard deviation 0.01; initialize balancing bias to zero. This is separate from expert inheritance.
- Derive a private generator seed from conversion seed, purpose and target key, using the recorded SHA256 scheme. Global training RNG and destination initialization do not affect conversion. FP32/FP64 source weights are currently supported; lower-precision conversion is not implicitly accepted.
- Preserve unchanged input/head/attention/norm roles exactly. Validate all keys, shapes, dtypes, finite values, inherited/noise realizations and the receipt before strict loading. A failed load leaves the target unchanged.

Sparse routing does not preserve the dense output. The factor-eight scaling has an exact reconstruction reference only when all eight experts are selected uniformly. Neither sparse routing nor inherited weights guarantee recovery or good specialization. These remain experimental questions.

## Reproduce

From repository root, after preparing the frozen-p1536 artifact-validation receipt as described in the copy-reference note:

```powershell
python teams/05-architecture/tests/test_week2_growth_reference.py -v
python teams/05-architecture/tests/test_week2_growth_sparse.py -v
python teams/05-architecture/harness/check_growth_sparse.py --input-validation C:/path/evidence/growth-artifact-validation.json --out C:/path/evidence
```

The runner emits `growth-sparse-evidence.json` and `growth-sparse-receipt.json`. They record exact source/target specifications, code/artifact/state hashes, conversion settings, every tensor mapping, perturbation statistics and synthetic probe results. It uses CPU FP32, model seed 1234, conversion seed 101234, two threads and deterministic algorithms. The source is randomly initialized and explicitly marked untrained. No weights are saved and no optimizer is invoked.

## Initial result, 28 Nov 2026

- 24 combined tests pass: 14 copy-reference checks and 10 sparse checks. Coverage includes repeatability, changed-seed scope, exact inheritance with zero perturbation, zero-slice behavior, requested RMS, RNG/source preservation, independent top-k output/input-gradient equations, and rejection of corrupt tensors/receipts/settings.
- Source: 52,628,257 parameters; sparse target: 52,671,265. All 267 state entries are accounted for. All 192 expert matrices inherit source neurons and receive the specified perturbation policy.
- Realized/requested perturbation RMS ratios range from 0.9999998162 to 1.0000001972, within the predeclared 1e-4 relative check.
- A synthetic 13-valid-token probe produces finite logits/loss and first-layer expert/router gradients. Each layer records exactly 26 top-2 selections, excluding padding. Router-gradient L2 norm is 2.48133254.
- Synthetic mean NLL changes from 15.27886486 to 15.37152004 (delta +0.09265518); maximum logit change is 2.64985228. These random-ID, untrained values explicitly demonstrate non-equivalence. They are not held-out BPB, a quality finding or an architecture comparison.

No optimizer or model implementation was changed. Pending work: trained-source and data preflight, depth/expert growth, optimizer-state and stage-checkpoint handling, process kill/resume and matched training comparisons. Checkpoint recovery requires TSAI's current optimizer grouping; these checks must not be presented as Muon resume evidence.
