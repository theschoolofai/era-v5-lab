# Superseded qualification diagnosis

See [GPU_RUNTIME_QUALIFICATION.md](GPU_RUNTIME_QUALIFICATION.md) for the updated
public-contract tests: Torch 2.14.1 CPU passes. This file retains the historical
pre-alignment failures and the valid synthetic recovery result.

# Checkpoint qualification after main merge

29 November, local Torch 2.5.1, CPU and RTX 3070 CUDA; bounded mechanics tests.
The suite returned **12 failed, 10 passed, 10 subtests passed**. Raw report/log:
`evidence/post-main-recovery/`. This is separate from the 72 passing growth tests.

## Failures must be distinguished

- Two inspection tests call `_get_state_preserving_lazy`, a private helper from
  the prior local patch which main does not export. These are stale implementation
  assumptions, not evidence that the public API cannot save a checkpoint.
- Step-zero hybrid round trips differ in exact optimizer-state hashes.
- Warm idle-parameter round trips and populated-state corruption tests encounter
  `KeyError: idle.weight` in the DCP restore path on this local environment.
  Those failures prevent the intended corruption checks from completing; do not
  claim populated-state rejection was established by them.
- Scalar counter and warm-up peak-LR tests pass in the same selected suite.

The readiness JSON currently labels every check false when any selected test
fails. It is an aggregate launch gate, not four independently diagnosed failures.
Scientific/G7 DCP launch remains blocked on this evidence. Do not copy the old
local G7 patch over main or weaken strict state checks. Next: replace the private
helper expectation with a public save-side-effect test, compare semantic lazy
state (explicitly approved never-init zero equivalence), and reproduce idle-state
restore using the intended supported Torch runtime before choosing a dependency
fix. Save a version-bound readiness receipt only after qualification actually passes.

#892 source head `4e75162a877d2886dbdda4b1b999f25c26a5c491` explicitly documents
that the dynamic `start_route_sampling(steps, from_step)` window is not checkpointed.
Keep it disabled until its state and sampling RNG survive an ordinary resume.
No team messages, dependency edits or sustained training were performed.

## Native synthetic recovery result

All 18 interrupted/resumed paths across eight tiny synthetic CPU stages passed
on merged main (145.8 seconds). The native optimizer factory audit also passed.
Evidence: evidence/post-main-recovery/growth-recovery-evidence.json. This uses
the mechanics fixture and does not certify the full native trainer or G7 DCP.
It does not establish trained real-data or GPU per-growth-stage hard-kill recovery.
