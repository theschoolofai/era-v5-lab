# G5 attempt lineage proposal for G8 monitoring

Local proposal based on main `74ed0638`; not a deployment approval. This is a
follow-up to #847 and C13 in #819. The rollback external-logger hold stays in place.

## Interface

After restoring state, before replaying metrics or training, the trainer writes
`attempt` in the output `manifest.json`:

```json
{"attempt": {"id": "<UUID4 hex>", "parent_id": "<producer ID or null>", "reason": "resume", "start_step": 500}}
```

- `id`: a new full UUID4 hex string per invocation. Independent of run ID, output
  path and Slurm. It uses OS randomness, not training RNG. If a process group is
  initialized, rank 0 generates and broadcasts the ID.
- `parent_id`: the `attempt_id` in the last restored metrics row. This identifies
  the producer of that history, even if the latest checkpoint writer resumed
  without further updates. If there are no rows, use the restored checkpoint's
  `attempt.id`. If the last row has no ID, leave the parent null instead of guessing.
- `reason`: `fresh` without a restored checkpoint, `rollback` for explicit
  `--from-step`, otherwise `resume`. An ordinary resume of rollback lineage says
  `resume`; its existing rollback records and permanent quality exclusion remain.
  Native growth/puzzle initializers also follow the restored-state `resume` path.
- `start_step`: restored step, or 0 for fresh startup.

Every newly created row, including initial evaluation at step 0, receives
`attempt_id` before `rows.append(row)`. Replayed rows are not tagged or relabelled.
The resulting file contains historical rows with their original producers followed
by new rows with the current ID. Rows from legacy checkpoints may have no ID.

The attempt block is also saved in G5's native checkpoint and in the G7 loader
history (`extra_rank*.json` -> `loader.history.attempt`). This supplies lineage
for a step-zero checkpoint with no metrics. It does not change G7's MANIFEST or
pointer schema. A no-update restore can have a new manifest/checkpoint attempt
ID while retaining the previous producer IDs in all rows.

The initial setup manifest is still written before committed restore. The attempt
block is finalized only after successful restore, before any metrics writer opens.
An earlier setup/restore failure may leave a manifest without an attempt block;
it must not be ingested as a successful training attempt.

## Restore checks and compatibility

`CheckpointProgress.load_state_dict` checks G5 identity and run ID and restores the
sampler/history. The trainer checks trace lengths and that row steps do not exceed
the restored committed step. It does not require an exact metrics-row field set.
G7 serializes and checksums the loader/history payload without a dedicated schema
for metrics-row fields. The new optional fields therefore need no G7 file change.

Old-format history without attempt metadata is accepted without adding IDs to old
rows. This is metadata-format compatibility, not a relaxation of source identity:
current code/config/artifact/data/device/software checks still apply. Adding this
code changes source hashes. An existing production checkpoint from older code does
not automatically become resumable with the new code; any rollout across that
boundary requires the normal reviewed identity policy. No new bypass is added.

## Unchanged safety boundaries

The proposal changes monitoring metadata only. It leaves model updates, RNG and
sampler restoration, explicit-step selection, checkpoint ownership/fencing,
rollback provenance, permanent quality exclusion and the external-logger hold
unchanged. G8 must implement attempt ingestion and rollback-aware lag handling,
and both sides need joint validation before a separate change lifts that hold.

## Local validation

PyTorch 2.14.1+cpu: six new tests passed. Real native/G7 filesystem fixtures cover
fresh -> committed resume -> rollback, inherited lineage, a no-update restore,
legacy history without IDs and step-zero history without rows. Checks include
unchanged restored row ownership, metadata persistence in the real loader payload,
matching training results after rollback, UUID uniqueness and training RNG state.
The nonzero-rank UUID path is mocked; no GPU/NCCL, S3 or cluster acceptance is claimed.

Broad regression run (full G5 suite, G8 adapter and both G7 T33 cases):
**777 passed, 21 skipped, 202 subtests passed**, with four optimizer-pin hash
failures. The same four fail on untouched main because Windows CRLF conversion
changes the pinned bytes. All four passed when rerun against a separate exact
Git-blob/LF copy using the existing `KE2_V5_REVIEW_T05` override. Pinned files and
hash checks were not modified. This is split-run evidence, not a single green
full-suite run. `git diff --check` passed.

G8 must use each row's producer `attempt_id`, not overwrite replayed rows with
the current manifest attempt ID. This proposal supplies metadata only; it does
not change the existing G8 adapter or validate the pending G8 implementation.

Before publishing: confirm these field names and parent fallback with G8/G7 and
Shivanshu. In particular, confirm treating restored native initializers as `resume`
and the deployment implications of strict source identity. No landing date is promised.
