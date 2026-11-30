# Trained-state SIGKILL recovery: audited results

**PASS: eight comparisons**, four trained stage endpoints and two seeds.

Runtime: Torch 2.11.0+cu130, CUDA13.0, independent Tesla T4 per seed.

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

## What passed

Each continuation imports verified trained weights and optimizer state, retaining
real nonzero Muon momentum, the sampler and source RNG. It uses a new declared
six-update schedule with two-update warm-up and positive peak rates. An actual
SIGKILL occurs after update three backward, before optimizer update. Restore
starts from atomically committed update two and finishes six without resetting
warm-up. All recorded model, optimizer, CPU/CUDA/Python/NumPy RNG, stream, next
batch, trace, step and identity hashes match the uninterrupted branch. Weights
change from the imported trained source. Imported source hashes match the eight
previously verified checkpoint payloads.

## Evidence verification

Archive SHA256: `c413926509d153f05b194ae3fe9a1e52b061f8eeaa106cade2fb8910f6dd1e7f`.
Plan SHA256: `45b42a1bb0b7812d755973fd34540ebb63a5982d648b658c462c630863235640`.

Verified 228 archived source/asset hashes. The declared KAS fixture NPZ is absent
from this text-only archive; its hash is independently verified against the
original uploaded package. Source hashes in every import identity, comparison
plan pins, signal records, stage completion steps and per-seed summaries agree.
Earlier failed packaging attempts remain in logs; they are not counted as passes.

See `evidence/trained-state-recovery/verification.json`, per-stage comparisons,
kill proofs, import receipts and runtime/plan/source manifests.

## Limits

- Six-update new engineering continuations from trained endpoints; not replay of historical screening trajectories.
- Single-process per seed; independent T4s, not distributed execution.
- Controlled kill after backward at step 3; restore committed step 2. No interrupted conversion-write claim.
- Final replay tensor payloads were deliberately removed after comparison; audit checks recorded equal hashes rather than independently rehashing final tensors.
- No full-budget quality result or routing recovery established.

## Auxiliary record storage

Primary comparison and `kill-proof.json` files remain at their original paths. Auxiliary attempt logs, import/done receipts, kill-ready markers and resume logs are consolidated byte-for-byte in `evidence/archived-records.json`; failed attempt logs are retained there too. Verify or restore them with `read_archived_evidence.py`. Consolidation adds no new recovery claim and does not change any primary proof hash.
