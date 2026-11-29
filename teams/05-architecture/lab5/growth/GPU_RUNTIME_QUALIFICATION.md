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
| Kaggle Torch 2.11.0+cu130, CUDA 13.0, Tesla T4 | 22 passed in 24.00s | Single-process CPU/CUDA public contract; main optimizer |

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

## Kaggle result received and verified

The uploaded evidence ZIP SHA256 is
`e559cfa4cf1d58ba6fed15bdf554530061f3720415c59bd8e2e12f8eacf54a44`.
All 221 source files match the original package SOURCE_HASHES.json and the test
log hash matches readiness.json. Selected public tests pass on the actual Kaggle
runtime: 22 passed, CUDA enabled, two T4 devices visible. This is single-process
validation, not two-GPU distributed execution. G7 DCP qualification for this
selected runtime/source combination is PASS. No new G7 implementation request
is needed for those tested cases. Evidence: `evidence/kaggle-checkpoint-qualification/`.

This package used main's optimizer, without #919. Do not transfer the passing
receipt to #919, another code revision, a different runtime, or the original
frozen training state. Guard-on-GPU compatibility and trained stage SIGKILL
recovery remain separate obligations. The routing window from #892 remains
unqualified. Full-budget quality experiments remain unfinished.

## Exact #919 guard: Kaggle GPU PASS

Returned evidence pins PR head 938000fb47291742fb0b46d18140aba06767788e,
Torch 2.11.0+cu130, CUDA 13.0, Tesla T4. The selected hybrid/G7 checkpoint suite
passes 22 tests in 19.90 seconds. The 15 original guard regressions are forced onto
CUDA by torch.set_default_device('cuda') in a separate process and pass in 2.83
seconds. Both subprocess exit codes are zero. All packaged source hashes match
the expected input manifest; readiness test-log hash matches its receipt.
Evidence: `evidence/kaggle-919-qualification/`.

This clears the selected single-process GPU qualification for that exact guard,
checkpoint implementation and runtime. It is not throughput benchmarking,
distributed execution, production-scale correctness or hard-kill recovery of the
trained study checkpoints. #919 remains an explicit source dependency until
merged; the growth branch optimizer has not been overwritten. Original frozen
study code/state remains unchanged. Checkpoint payload download and per-stage
trained replay are the next obligations. No new G7 implementation request is
needed for the now-qualified cases.
