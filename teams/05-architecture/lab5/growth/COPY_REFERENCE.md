# Dense and copy-only upcycling checks

This is the first implemented part of Design task 3. It verifies an **untrained CPU reference**, using the unchanged G5 model and real frozen-p1536 raw-byte table. It does not establish sparse quality, a trained dense source, optimizer transfer, or checkpoint recovery.

## Implemented

- The lab's one-expert, top-1, no-shared MoE matches its plain SwiGLU on valid tokens and their gradients. The redundant source router has zero gradient and remains explicitly accounted for.
- Partition each trained-source-shaped FFN by neuron role: gate/up rows and down columns. For this copy reference all eight experts are selected uniformly, with each down matrix scaled by eight. This reconstructs the source FFN mathematically, with floating-point tolerance checks.
- Build a detached model state plus a receipt for every parameter/buffer. Validate exact key sets, shapes, dtypes, finite values, semantic mapped values, model specifications and the receipt before strict loading. A missing `router_bias` is rejected before the model's compatibility fallback can insert it.
- Source tensors and training RNG remain unchanged. Wrong-role mappings, expert permutations, missing/extra keys, dtype/shape changes, overflow and receipt tampering are tested.

The helper deliberately rejects sparse top-2 targets and shared-expert targets. Their output-preservation claim would be false under this reference. Perturbation and sparse recovery are separate next steps. This helper converts model tensors only; do not treat its output as a resumable training checkpoint.

## Reproduce from repository root

Use an environment with the lab's dependencies. Artifact validation needs NumPy/tokenizers; model checks need NumPy/PyTorch/PyYAML. They can run in separate existing environments because the runner checks that artifact hashes still match the receipt.

```powershell
python teams/05-architecture/tests/test_week2_growth_reference.py -v
python teams/05-architecture/harness/check_growth_artifacts.py --tokenizer C:/path/tokenizer_latest.json --table C:/path/raw_table_P32.npz --out C:/path/evidence/growth-artifact-validation.json
python teams/05-architecture/harness/check_growth_reference.py --input-validation C:/path/evidence/growth-artifact-validation.json --out C:/path/evidence
```

Replace the example input/output paths with the local frozen-p1536 artifacts. The runner emits `growth-reference-evidence.json` and `growth-copy-reference-receipt.json`, containing exact model specifications, parameter counts, per-key transfer hashes, input identities, code hashes, environment and errors. It does not save weights or run an optimizer.

## Initial local result, 28 Nov 2026

All 14 tests pass. The real source has 52,628,257 parameters; the reference target has 52,671,265, with all eight experts active. All 267 target state entries are accounted for. Using CPU FP32, seed 1234, two threads and deterministic algorithms:

| Check | Maximum absolute error | Predeclared tolerance |
|---|---:|---|
| Valid-token logits after conversion | 2.86102294921875e-6 | atol=1e-4, rtol=1e-4 |
| One-expert FFN vs plain SwiGLU | 0 | atol=1e-5, rtol=1e-4 |
| Partitioned FFN vs source FFN | 1.9371509552001953e-7 | atol=1e-5, rtol=1e-4 |
| FFN input gradients, either comparison | 0 | atol=1e-5, rtol=1e-4 |

Reference differences: the unused source router is explicitly replaced by zero uniform-router weights/buffers; FFN neurons are partitioned and down matrices scaled; reduction graphs differ, so equivalence is tolerance-based. The copy reference uses top-8, while proposed sparse training would use top-2. These are correctness results, not held-out BPB, performance, trained-source or restart evidence. No production model or optimizer implementation was changed.
