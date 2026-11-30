# Historical dependency qualification

These checks explain which checkpoint/optimizer/runtime combinations were used before the trained DT3 recovery tests. They are historical compatibility evidence, not qualification of current main or substitutes for [stage recovery](TRAINED_RECOVERY_RESULTS.md).

| Recorded check | Result | Boundary |
|---|---|---|
| Public G7 checkpoint contract, Torch 2.14.1 CPU | Selected suite: 19 passed, 10 subtests | CPU only; not a GPU certificate |
| Older laptop Torch 2.5.1 / CUDA 12.1 | 18 passed, four failed, 10 subtests | Warm lazy-state restore/T33 failures retained; do not hide them or transfer this result to another runtime |
| Kaggle Torch 2.11.0+cu130, T4, original main optimizer | Selected suite: 22 passed | Single-process public save/restore; exact recorded source only |
| Same Kaggle runtime, #919 head 938000fb | 22 selected tests and 15 forced-CUDA guard tests passed | Historical guard-on-GPU compatibility; no grown-model quality or distributed proof |
| Trained-checkpoint input preflight | Recorded import/checkpoint receipts | Input identity checks, not kill/resume execution |

## Archived records

All 25 original files from `kaggle-919-qualification`, `kaggle-checkpoint-qualification`, `post-main-recovery`, `public-checkpoint-contract` and `trained-checkpoint-inputs` are preserved byte-for-byte in [dependency-qualification.json](evidence/dependency-qualification.json). Each entry retains its original relative path, byte count, SHA256 and complete UTF-8 text. This includes source hashes, failed checks, logs, runtime and verification records. Consolidation does not upgrade their scope.

Verify with `python teams/05-architecture/lab5/growth/read_archived_evidence.py --bundle dependencies`. Add `--restore-to NEW_DIRECTORY` to restore the original folder layout beneath a fresh directory. Raw data and checkpoint tensor payloads were never in these text records.

The two one-off qualification notebooks and their obsolete launch guide were removed. They were temporary dependency probes, not the Run 1 scientific launcher or trained-stage recovery driver. Historical versions remain in commit `5e2f60c6`.

The directly accessible `trained-state-recovery` and `shared-qualification-v1` evidence still supports the scoped DT3 recovery claims. Run 2’s saved checkpoints support integrity/evaluation claims, not new interruption proofs. The current LR package explicitly skips additional qualification at the user's request; its future results cannot be inferred from these older checks.
