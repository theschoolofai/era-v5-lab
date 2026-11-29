"""Single-writer stage checkpoints using the lab's atomic payload writer.

Immutable payload first, atomic manifest last. This is local stage machinery,
not Team 7's distributed/fenced checkpoint implementation or trainer integration.
"""

import copy
import hashlib
import json
import os
from pathlib import Path
import random
import re
import tempfile

import numpy as np
import torch

from .growth_optimizer import audit_optimizer, optimizer_members, tree_sha256, validate_parameter_state
from .growth_reference import _schema
from .optim import lr_scale
from .team7_checkpoints import CheckpointProgress, write_native_checkpoint


REQUIRED_IDENTITY = {"stage_id", "run_id", "model_spec", "schedule", "artifacts", "data_sha256",
                     "code_sha256", "environment", "lineage_sha256"}


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _identity(identity, model):
    if not REQUIRED_IDENTITY <= set(identity) or identity["model_spec"] != model.spec:
        raise ValueError("Stage identity is incomplete or model specification differs")
    if not all(isinstance(identity[key], str) and identity[key] for key in ("stage_id", "run_id", "lineage_sha256")):
        raise ValueError("Stage/run/lineage identities must be explicit")
    if type(identity["schedule"]["total_steps"]) is not int or identity["schedule"]["total_steps"] < 1:
        raise ValueError("Schedule needs a positive frozen total_steps")
    json.dumps(identity, sort_keys=True, allow_nan=False)
    return tree_sha256(identity)


def _boundary(model):
    for block in model.blocks:
        if block.moe._balance_load is not None or block.moe.expert_load is not None:
            raise ValueError("Stage checkpoint requires completed router updates/counters")


def _static(model):
    return {key: value.detach().clone() for key, value in model.named_buffers() if not key.startswith("blocks.")}


def _capture_rng():
    state = np.random.get_state()
    return dict(torch_cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None,
                python=random.getstate(), numpy=dict(kind=state[0], keys=state[1].tolist(),
                                                    position=state[2], gaussian=state[3], cached=state[4]))


def _numpy_state(state):
    return (state["kind"], np.asarray(state["keys"], dtype=np.uint32), state["position"], state["gaussian"], state["cached"])


def _validate_rng(state):
    torch.Generator().set_state(state["torch_cpu"].cpu())
    random.Random().setstate(state["python"])
    np.random.RandomState().set_state(_numpy_state(state["numpy"]))
    if state["cuda"] is not None:
        if not torch.cuda.is_available() or len(state["cuda"]) != torch.cuda.device_count():
            raise ValueError("CUDA RNG topology differs")
        for index, value in enumerate(state["cuda"]):
            torch.Generator(device=f"cuda:{index}").set_state(value.cpu())


def _restore_rng(state):
    torch.set_rng_state(state["torch_cpu"].cpu())
    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])
    random.setstate(state["python"])
    np.random.set_state(_numpy_state(state["numpy"]))


def _progress(progress, identity):
    for key in ("step", "scored_tokens", "cumulative_scored_tokens"):
        if type(progress.get(key)) is not int or progress[key] < 0:
            raise ValueError(f"Invalid progress field: {key}")
    if progress["step"] > identity["schedule"]["total_steps"] or progress["cumulative_scored_tokens"] < progress["scored_tokens"]:
        raise ValueError("Progress exceeds stage schedule or cumulative token count")


def _sampler(state, stream):
    count = len(stream.dataset.windows)
    if (set(state) != {"order", "offset", "rng"} or not isinstance(state["order"], list)
            or any(type(index) is not int for index in state["order"])
            or sorted(state["order"]) != list(range(count))
            or type(state["offset"]) is not int or not 0 <= state["offset"] <= count):
        raise ValueError("Sampler order/offset differs from the frozen dataset")
    torch.Generator().set_state(state["rng"].cpu())


def _optimizer_payload(model, optimizer, saved, layout, progress, identity):
    _, current_layout = optimizer_members(model, optimizer)
    if layout != current_layout or set(saved) != {"muon", "adamw"}:
        raise ValueError("Checkpoint optimizer membership/order differs")
    for kind, inner in optimizer.named:
        groups = saved[kind]["param_groups"]
        if len(groups) != len(inner.param_groups):
            raise ValueError("Optimizer parameter-group count differs")
        known = set()
        for original, current in zip(groups, inner.param_groups):
            if len(original["params"]) != len(current["params"]):
                raise ValueError("Optimizer group parameter count differs")
            frozen = lambda group: {key: value for key, value in group.items() if key not in ("params", "lr", "base_lr")}
            if frozen(original) != frozen(current):
                raise ValueError("Optimizer hyperparameters differ")
            peak = identity["schedule"]["optim"]["muon_lr" if kind == "muon" else "lr"]
            if original.get("base_lr", peak) != peak:
                raise ValueError("Saved optimizer peak LR differs from stage schedule")
            if progress["step"]:
                scale = lr_scale(progress["step"], identity["schedule"]["total_steps"], identity["schedule"]["optim"])
                if original["lr"] != peak * scale:
                    raise ValueError("Saved optimizer LR does not match saved schedule progress")
            for identifier, parameter in zip(original["params"], current["params"]):
                if type(identifier) is not int or identifier < 0 or identifier in known:
                    raise ValueError("Duplicate saved optimizer parameter")
                known.add(identifier)
                validate_parameter_state(kind, parameter, saved[kind]["state"].get(identifier, {}))
        if set(saved[kind]["state"]) - known:
            raise ValueError("Unknown saved optimizer state IDs")


def _atomic_json(value, path):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=".manifest-", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _read(directory, identity_hash):
    manifest = json.loads((directory / "checkpoint.json").read_text(encoding="utf-8"))
    if (manifest["identity_sha256"] != identity_hash
            or not re.fullmatch(r"checkpoint-[0-9a-f]{64}\.pt", manifest["payload"])
            or manifest["payload"] != f"checkpoint-{manifest['payload_sha256']}.pt"):
        raise ValueError("Stage checkpoint identity/payload name differs")
    path = directory / manifest["payload"]
    if path.is_symlink() or _sha256(path) != manifest["file_sha256"]:
        raise ValueError("Checkpoint payload checksum mismatch")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if (payload.get("format_version") != 1 or tree_sha256(payload) != manifest["payload_sha256"]
            or tree_sha256(payload["identity"]) != identity_hash or payload["progress"]["step"] != manifest["step"]):
        raise ValueError("Checkpoint payload/manifest integrity mismatch")
    return payload, manifest


def save_stage_checkpoint(directory, model, optimizer, stream, identity, progress, *, publication_hook=None):
    """Commit immutable payload then manifest; identical retries reuse the payload."""
    directory = Path(directory)
    identity_hash = _identity(identity, model)
    _boundary(model)
    audit = audit_optimizer(model, optimizer)
    _progress(progress, identity)
    _sampler(stream.state_dict(), stream)
    payload = dict(format_version=1, identity=copy.deepcopy(identity), model=model.state_dict(),
                   static_buffers=_static(model), optimizer=optimizer.state_dict(), optimizer_layout=audit["layout"],
                   stream=stream.state_dict(), rng=_capture_rng(), progress=copy.deepcopy(progress),
                   next_batch=CheckpointProgress(stream, identity_hash, identity["run_id"]).next_batch_id())
    _optimizer_payload(model, optimizer, payload["optimizer"], payload["optimizer_layout"], progress, identity)
    semantic_hash = tree_sha256(payload)
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "checkpoint.json").exists():
        old, old_manifest = _read(directory, identity_hash)
        if old["progress"]["step"] > progress["step"]:
            raise ValueError("Cannot move a stage checkpoint backwards")
        if old["progress"]["step"] == progress["step"] and old_manifest["payload_sha256"] != semantic_hash:
            raise ValueError("Conflicting checkpoint at the same step")
    path = directory / f"checkpoint-{semantic_hash}.pt"
    reused = path.exists()
    if reused:
        if path.is_symlink() or tree_sha256(torch.load(path, map_location="cpu", weights_only=True)) != semantic_hash:
            raise ValueError("Existing immutable checkpoint differs")
    else:
        write_native_checkpoint(payload, path)
    if publication_hook:
        publication_hook("after_payload")
    manifest = dict(format_version=1, identity_sha256=identity_hash, stage_id=identity["stage_id"],
                    payload=path.name, payload_sha256=semantic_hash, file_sha256=_sha256(path), step=progress["step"])
    _atomic_json(manifest, directory / "checkpoint.json")
    if publication_hook:
        publication_hook("after_manifest")
    return dict(manifest=manifest, payload_reused=reused, optimizer_audit=audit)


def load_stage_checkpoint(directory, model, optimizer, stream, identity):
    """Restore an unchanged stage; do not perform conversion or restart its LR."""
    identity_hash = _identity(identity, model)
    _boundary(model)
    payload, manifest = _read(Path(directory), identity_hash)
    if payload["identity"] != identity:
        raise ValueError("Checkpoint stage identity differs")
    _schema(payload["model"], model.state_dict(), "stage checkpoint model")
    expected_static = _static(model)
    _schema(payload["static_buffers"], expected_static, "stage static buffers")
    if any(not torch.equal(payload["static_buffers"][key].cpu(), value.cpu()) for key, value in expected_static.items()):
        raise ValueError("Checkpoint codec/byte/head static buffers differ")
    if any(key in payload["model"] and not torch.equal(payload["model"][key].cpu(), value.cpu())
           for key, value in expected_static.items()):
        raise ValueError("Checkpoint persistent/static buffer identities disagree")
    _progress(payload["progress"], identity)
    _sampler(payload["stream"], stream)
    _validate_rng(payload["rng"])
    _optimizer_payload(model, optimizer, payload["optimizer"], payload["optimizer_layout"], payload["progress"], identity)
    model.load_state_dict(payload["model"], strict=True)
    optimizer.load_state_dict(payload["optimizer"])
    stream.load_state_dict(payload["stream"])
    if CheckpointProgress(stream, identity_hash, identity["run_id"]).next_batch_id() != payload["next_batch"]:
        raise ValueError("Restored next-batch hash differs")
    _restore_rng(payload["rng"])
    return dict(progress=copy.deepcopy(payload["progress"]), manifest=manifest,
                optimizer_audit=audit_optimizer(model, optimizer))
