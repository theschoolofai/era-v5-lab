"""Continue a committed run across a reviewed change (#1943): the trainer's side.

The main run holds (78) when a resume finds a change: Team 7's environment check (image, software, the code and
config hashes) or this trainer's run identity (`identity_sha256` in the saved progress state: config, data, source
hashes, command line). A person who has reviewed the change writes a change record (Team 7's common/approval.py)
and resubmits with V5_CHANGE_APPROVAL; slurm/mainrun.sbatch passes it as --resume-approved-change.

Here the record is compared with what differs between this attempt and the checkpoint the resume restores first.
Only an exact match continues: the same checkpoint, the same environment differences (old and new value of each)
and the same old and new identity. Then Team 7's restore accepts exactly those environment differences, and
CheckpointProgress accepts exactly that identity pair, so a fallback to another checkpoint cannot widen the
approval. Nothing else is relaxed: tensors load strictly, and the probe, data position and frozen-tensor checks
stay. When nothing differs, the record is not used and the resume is strict, so a record left in place after the
change has been committed approves nothing new.

The run keeps each approved change in `approved_changes` (checkpoint history, manifest.json and summary.json), and a
run with one is not eligible for a quality comparison, as after a rollback (Team 5's review on #1977).
"""
import json
import sys


def describe(checkpointer, identity):
    """What differs between this attempt and the checkpoint a committed resume restores first, or None if there is
    nothing to restore: {"checkpoint", "step", "env": {key: [saved, now]}, "identity": [saved, now] or None}."""
    pending = checkpointer.pending_change()
    if pending is None:
        return None
    saved = (pending.get("loader") or {}).get("identity_sha256")
    return {"checkpoint": pending["checkpoint"], "step": pending["step"], "env": pending["env"],
            "identity": None if saved is None or saved == identity else [saved, identity]}


def changed(change):
    return bool(change and (change["env"] or change["identity"]))


def apply_record(path, checkpointer, progress, identity, run_id):
    """Check the change record at `path` against this resume. Returns (allow_env_change for Team 7's restore,
    the record, the change), with allow_env_change False when nothing differs (strict). Raises Team 7's
    EnvMismatchError, with a record to fill in, when the change is not the approved one; ValueError for a record
    that cannot be used."""
    from common.approval import change_problem, change_template, read
    from ckpt.ckpt import EnvMismatchError
    record = read(str(path), "change", run_id)
    change = describe(checkpointer, identity)
    if not changed(change):
        return False, record, None
    problem = change_problem(record, change)
    if problem:
        raise EnvMismatchError(f"{problem}. Review this change, then use this record instead: "
                               f"{json.dumps(change_template(run_id, change), sort_keys=True)}")
    if change["identity"]:
        progress.allow_change = True
        progress.approved_change = tuple(change["identity"])
    return change["env"] or False, record, change


def print_record_to_fill_in(checkpointer, identity, run_id):
    """After a refused resume: print the change record for what differs, to fill in after review. Best effort:
    it never changes the exit code, and prints nothing when nothing differs or the store cannot be read."""
    try:
        from common.approval import change_template
        change = describe(checkpointer, identity)
        if not changed(change):
            return
        print("CHANGED SINCE THE CHECKPOINT. The record shows hashes; to see what changed, compare the fields of "
              "this attempt's manifest.json with those of the attempt that wrote the checkpoint (config, data, "
              "source hashes, command line). If this change is reviewed and approved, save this record, fill in "
              "approved_by, reference and reason, and submit again with V5_CHANGE_APPROVAL=<record file> "
              f"(#1943): {json.dumps(change_template(run_id, change), sort_keys=True)}", file=sys.stderr, flush=True)
    except Exception:  # noqa: BLE001 - only a hint; the hold itself is already decided
        pass
