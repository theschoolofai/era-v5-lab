"""The reviewed records that let a held main run continue across a change, or roll back (#1943).

In simple words: the main run holds (78) when something that changes the numbers differs from the checkpoint
(EnvMismatchError), and after a NaN, a loss spike or a changed frozen tensor. Retrying would hold again. A
person reviews the case, writes one small JSON record that says what is approved, who approved it and where, and
submits the job again with the record:

    V5_CHANGE_APPROVAL=<record>  continue from the checkpoint across exactly the differences the record lists, the
                                 old and the new hash of each. Anything else that differs still holds the run, and
                                 the tensors still load strictly (key, shape and dtype).
    V5_ROLLBACK=<record>         restore exactly the committed step the record names (D4: --from-step only), once.

`slurm/mainrun.sbatch` checks the record with `queue/job_queue.py approval` before it starts the trainer, and
the trainer checks a change record against the checkpoint it restores (Team 05's week2/approved_change.py). Both
are logged as events. The record file is the audit copy: keep it where the job can read it until the job ends,
because every requeue reads it again. No module here imports torch, so the launcher's check stays light.

A change record (the job log of a refused resume prints one with the checkpoint, env and identity filled in):

    {"kind": "change", "run_id": "v5main", "checkpoint": "main/step_00001200-e3",
     "env": {"code_sha256": ["<old>", "<new>"]},
     "identity": ["<old>", "<new>"],
     "approved_by": "<who>", "reference": "<link to the reviewed change>", "reason": "<why>"}

`env` is Team 07's environment check (ckpt.py ENV_MUST_MATCH), and {} when it finds no difference. `identity` is
Team 05's run identity (config, data, source hashes, command line), and null when it is unchanged.

A rollback record ("last good step": `python ckpt/ckpt.py list --run <run>`):

    {"kind": "rollback", "run_id": "v5main", "from_step": 1200, "id": "nan-at-1260",
     "approved_by": "<who>", "reference": "<link>", "reason": "<why>"}

`id` marks the rollback in latest.json once it is recorded, so a requeue of the same job resumes from the rollback
and does not roll back again.
"""
import json
import re

KINDS = ("change", "rollback")
SIGNED = ("approved_by", "reference", "reason")
ROLLBACK_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
SHA256 = re.compile(r"[0-9a-f]{64}")


def _json(value):
    """The value as JSON reads it back: tuples become lists, so a record and a computed change compare equal."""
    return json.loads(json.dumps(value, sort_keys=True))


def read(path: str, kind: str, run_id: str) -> dict:
    """The record at `path`, checked. Raises ValueError with one plain sentence when it cannot be used."""
    if kind not in KINDS:
        raise ValueError(f"unknown record kind {kind!r}")
    try:
        with open(path, encoding="utf-8") as f:
            record = json.load(f)
    except (OSError, ValueError) as e:
        raise ValueError(f"cannot read the {kind} record {path}: {type(e).__name__}: {e}") from e
    if not isinstance(record, dict):
        raise ValueError(f"the {kind} record {path} is not a JSON object")
    if record.get("kind") != kind:
        raise ValueError(f"{path} is a {record.get('kind')!r} record, not a {kind!r} record")
    if record.get("run_id") != run_id:
        raise ValueError(f"the record is for run {record.get('run_id')!r}, this job runs {run_id!r}")
    unsigned = [k for k in SIGNED if not isinstance(record.get(k), str) or not record[k].strip()]
    if unsigned:
        raise ValueError(f"the record does not say {', '.join(unsigned)}: fill in who approved it, the link to the "
                         f"review and the reason")
    if kind == "rollback":
        step = record.get("from_step")
        if type(step) is not int or step < 0:
            raise ValueError(f"from_step must be a committed step (a whole number, 0 or more), not {step!r}")
        if not isinstance(record.get("id"), str) or not ROLLBACK_ID.fullmatch(record["id"]):
            raise ValueError("id must be 1 to 64 letters, digits, dots, dashes or underscores, starting with a "
                             "letter or digit")
        return record
    if not isinstance(record.get("checkpoint"), str) or not record["checkpoint"]:
        raise ValueError("checkpoint must name the checkpoint the change continues from (its path in the store)")
    env = record.get("env")
    if not isinstance(env, dict) or any(not isinstance(v, list) or len(v) != 2 for v in env.values()):
        raise ValueError("env must map each changed field to [old, new] ({} when nothing in it changed)")
    identity = record.get("identity")
    if identity is not None and (not isinstance(identity, list) or len(identity) != 2
                                 or not all(isinstance(h, str) and SHA256.fullmatch(h) for h in identity)
                                 or identity[0] == identity[1]):
        raise ValueError("identity must be [old, new], two different sha256 values, or null when unchanged")
    if not env and identity is None:
        raise ValueError("the record approves no change: env is {} and identity is null")
    return record


def change_problem(record: dict, change: dict):
    """None when `change` (what differs now: checkpoint, env, identity) is exactly what the record approves, else
    one sentence that says what differs from the record."""
    if record["checkpoint"] != change["checkpoint"]:
        return (f"the change record is for checkpoint {record['checkpoint']}, but this resume restores "
                f"{change['checkpoint']}")
    if _json(record["env"]) != _json(change["env"]):
        return (f"the environment differs from the checkpoint in other ways than the record approves: now "
                f"{json.dumps(change['env'], sort_keys=True)}, approved {json.dumps(record['env'], sort_keys=True)}")
    if _json(record.get("identity")) != _json(change["identity"]):
        return (f"Team 05's run identity changed in another way than the record approves: now "
                f"{json.dumps(change['identity'])}, approved {json.dumps(record.get('identity'))}")
    return None


def change_template(run_id: str, change: dict) -> dict:
    """A change record for `change`, to fill in after review (approved_by, reference, reason)."""
    return {"kind": "change", "run_id": run_id, "checkpoint": change["checkpoint"], "env": _json(change["env"]),
            "identity": _json(change["identity"]), "approved_by": "", "reference": "", "reason": ""}


def rollback_done(record: dict, latest) -> bool:
    """Has this rollback been recorded already? latest.json carries the active rollback record, with the record's id
    as `request` (ckpt.py _record_rollback, from V5_ROLLBACK_ID), and every later commit carries it forward."""
    active = latest.get("rollback") if isinstance(latest, dict) else None
    return isinstance(active, dict) and active.get("request") == record["id"]
