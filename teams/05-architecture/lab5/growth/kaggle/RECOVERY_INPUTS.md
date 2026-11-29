# Next GPU qualification and trained recovery inputs

Use `g5-919-gpu-qualification.ipynb` with the new small external ZIP of the same
name. It pins PR #919 head 938000fb47291742fb0b46d18140aba06767788e without
changing the branch optimizer. It handles extracted input directories and ZIPs.
The original guard regressions run in a separate Python process with CUDA as the
default tensor device. The checkpoint suite uses the usual explicit CPU/CUDA
cases and V5_DEVICE=cuda. Both subprocess exit codes must be zero. The output
`g5-919-gpu-evidence.zip` includes runtime, source hashes, test logs and status.
No benchmark timing, distributed test or scientific training is implied.

For subsequent trained recovery, `trained-recovery-required-checkpoints.json`
lists eight exact latest committed payload paths and SHA256 hashes, derived from
the previously validated completion receipts. They are dense, MoE, terminal depth
and expanded experts for seeds 1234/1235. Retrieve them from the same saved Kaggle
version as the text evidence, not a newer rerun. We need the corresponding frozen
code/runtime, data package and full stage text receipts too. This is a subset of
the original output; it does not require all historical checkpoints or a new
training source. Hash the downloaded payloads before loading them.

If a payload is available only inside the saved 15GB archive, filename filtering
cannot extract it remotely. Attach that saved notebook output to a fresh Kaggle
session and retrieve/extract the selected files there, without rerunning training.
Do not reset the original study or alter its frozen identity for qualification.

The eight trained checkpoints are now present locally and all SHA256 hashes
match their completion receipts. Saved steps match and every checkpoint contains
nonzero Muon buffers, sampler state and growth identity. Both optimizer learning
rates are zero at these completed WSD endpoints. See
`../evidence/trained-checkpoint-inputs/`. A per-stage SIGKILL
runner and exact interrupted/uninterrupted continuations must be validated against
them before claiming trained recovery. Replays need new isolated output namespaces;
additional updates are engineering recovery cost, never added to original
scientific exposure. Preserve source weights and ordinary-resume schedules.


## Avoid a zero-learning-rate replay

A replay past a completed endpoint at LR zero does not establish meaningful
training-update recovery. Create a separate engineering continuation from each
trained checkpoint with an explicitly declared nonzero schedule and preserved
optimizer momentum. Freeze that new continuation before its paired interrupted
and uninterrupted branches. Restore ordinary-resume schedule position exactly;
never restart the continuation's LR reset after a crash. Keep all original study
inputs/checkpoints immutable and report extra updates as recovery-test cost.
This tests recovery from trained state, not an interruption inside the historical
screening trajectory. Testing that historical trajectory requires an earlier
checkpoint that still has remaining nonzero-LR updates. No recovery PASS is
claimed by payload verification alone.
