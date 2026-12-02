# Bounded recovery from trained checkpoints

**Historical frozen-run guide.** This describes its recorded experiment/package, not pending work or permission to run it on arbitrary current main. Use [REPRODUCTION_SCOPE.md](../REPRODUCTION_SCOPE.md) and [current results](../RESULTS.md). The notebook bytes and original experiment pins are unchanged.

Prepared runner: `harness/trained_recovery_runner.py`; notebook:
`g5-trained-recovery.ipynb`; external package: `g5-trained-recovery.zip` (~3.6MB).
Use a fresh Kaggle free GPU x2 session, same Torch 2.11.0+cu130 runtime. Attach the code
package, the original saved notebook output containing the eight checkpoints,
and the existing data dataset if its data/artifacts are not already in that
output. Notebook inputs are read-only; no re-upload of 4.7GB weights is needed.

The new engineering plan is frozen separately. Per stage and seed, initialize
from the verified trained weights, real Muon/AdamW state, source sampler and RNG.
Six updates use original optimizer peak rates and a two-update warm-up followed
by a constant peak. This is a declared new schedule because original completed
WSD checkpoints have zero LR. No source optimizer momentum is reset. No new
expert/depth conversion occurs in this test, which starts after each trained
stage, not inside the original historical transition.

Run an uninterrupted baseline. In another process, atomically commit updates
one and two, compute update three's backward pass, publish a ready marker and
pause before optimizer/balancing mutation. The controller verifies committed
step two and sends actual SIGKILL, requiring exit code -9 on Linux. A new
process restores step two and finishes updates three through six without
restarting warm-up. Compare model, optimizer, data-stream state, next batch,
CPU/CUDA/Python/NumPy RNG, step, deterministic loss/LR/batch trace and identity
hashes. Require weights to change and the imported source to have nonzero
momentum, so zero-LR replay cannot masquerade as recovery. Keep signal proof,
source pins, import identity and comparisons in the text evidence ZIP.

Two seeds run concurrently on separate visible GPUs. Completed per-stage
comparisons are skipped only if their plan/source pins match. An incomplete
stage reruns in a new attempt directory; prior evidence is retained. New replay
payloads are removed only after successful comparison; original inputs remain
untouched. Any failed comparison stops that seed. The notebook terminates the
other process group on failure and exports text evidence, not more weights.

Tests: two tiny CPU checks pass for exact partial-backward discard/resume and
empty-batch rejection. They are not trained GPU SIGKILL evidence. The full prepared GPU test subsequently completed; see [trained recovery results](../TRAINED_RECOVERY_RESULTS.md) for its eight audited stage/seed comparisons and original scope. This custom engineering loop reuses the lab
model, loss, optimizer, reader, sampler and atomic payload writer; it does not
certify the complete train_week2 trainer, G7 DCP, distributed execution,
conversion interrupted mid-write or scientific quality/full-budget results.
Additional exposure is recovery-test cost and must not be added to the original
screening budgets. Hardware rate/memory claims require the actual GPU run.

Package correction: include the fixed Team 4 KAS V2 NPZ fixture and verify
KASCodec construction before starting workers. The first Kaggle attempt failed
before any update because that fixture was absent. Its source/data/checkpoints
are unchanged. Packaged codec construction now passes in an isolated extraction.

The package also includes the original p1536 unigram counts and supporting
fixture/count assets from the uploaded run package. A new CPU-only preflight
constructs and strictly restores all eight real trained checkpoints, checking
exact weight and optimizer-state hashes before any recovery updates. All eight
local import checks pass; see the `evidence/trained-checkpoint-inputs/import-preflight.txt` entry in [the pinned dependency archive](../ARCHIVE_INDEX.md).
No forward, backward or optimizer update occurs during this preflight.
