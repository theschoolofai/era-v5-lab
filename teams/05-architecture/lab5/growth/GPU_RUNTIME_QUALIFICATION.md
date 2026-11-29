# Public checkpoint contract and GPU runtime qualification

## Results on the updated tests

The G5 tests now exercise public Checkpointer.save/wait/restore rather than the
removed local private helper. Save may materialize pristine optimizer state via
DCP; compare the saved boundary, exact future updates, populated state, gradients,
model and RNG. Warm idle states must remain absent. Corrupted saved-state rejection
uses G7 T34 before apply, rather than deleting tensors after validation inside
DCP.load. G7 T33 verifies first activation of a never-updated expert. No shared
checkpoint or optimizer implementation was changed.

| Environment | Selected suite | Scope |
|---|---|---|
| Torch 2.14.1+cpu | 19 passed, 10 subtests | Current main + growth public-contract tests |
| Torch 2.5.1+CUDA12.1, RTX3070 | 18 passed, 4 failed, 10 subtests | CPU/CUDA growth tests plus selected G7 tests |
| Torch 2.14.1+cpu + exact #919 guard | 19 passed, 10 subtests | Isolated tree; PR head 938000fb; growth optimizer unchanged |
| Saved Kaggle run: Torch 2.11.0+cu130 | Not yet qualified | Original native dense-prefix proofs are separate |

The 2.5.1 failures include warm lazy hybrid restore on CPU/CUDA and G7 T33 in both
plain and idle-guard configurations. They are reproducible runtime compatibility
failures, not proof that G7's 2.14.1 fix is absent. Earlier private-helper failures
and after-validation fault expectations are superseded by these public tests.
Evidence is in `evidence/public-checkpoint-contract/`. The readiness report is
an aggregate selected-suite gate, not four independently derived diagnoses.

There is no single repository Torch pin: G5 harness/requirements-week2.txt says
2.5.1; G4 and G9 list 2.14.1; #919 verification used isolated 2.14.1 CPU. The G7
Kaggle README documents GPU tests but does not establish 2.14.1 GPU validation or
certify the original 2.11.0+cu130 runtime. No GPU version is inferred from CPU PASS.

## Small GPU qualification package

Prepared outside Git: `outputs/g5-checkpoint-qualification.zip` in the working
handoff folder; notebook is archived at `kaggle/g5-checkpoint-qualification.ipynb`.
It contains current-main/G5 source and selected tests, plus SOURCE_HASHES.json.
Attach the ZIP dataset, select a GPU and run the notebook in a fresh session.
It records the existing Torch/CUDA/GPU identity, verifies package sources, runs
the selected tests with V5_DEVICE=cuda and writes a small evidence ZIP. It does
not install/replace Torch, train a scientific model, modify original study files,
or establish multi-rank/FSDP/world-size-change correctness. Preserve failures.
The package uses main's optimizer; #919 remains a separate unmerged dependency.

If pytest/YAML or other test dependencies are absent, record that setup failure
and install only the needed test package, retaining Torch/CUDA. Rerun in a fresh
output directory. A passed GPU receipt must be bound to its exact runtime and
source hashes; do not reuse the CPU receipt as permission for scientific CUDA.

## Specific question for G7 (draft; not sent)

Main includes #945 and the updated public checkpoint suite passes on Torch
2.14.1 CPU. On 2.5.1+cu121 the same suite fails warm lazy-state restore and G7 T33.
G5's requirements still pin 2.5.1; our saved Kaggle runtime is 2.11.0+cu130.
Which GPU Torch/CUDA build is supported for the merged checkpoint implementation,
and is there a GPU T33/T34 + hybrid-resume result we can pin? We can supply the
version-bound logs and run the prepared small qualification on the chosen build.
No additional checkpoint rewrite is requested.
