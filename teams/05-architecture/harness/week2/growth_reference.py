"""Audited model-state conversion for the all-expert upcycling reference.

This implements a correctness reference, not sparse training or checkpoint
migration. Optimizer/RNG/sampler transfer and perturbation are separate work.
The source must be the lab's one-expert, top-1, no-shared functional dense model.
"""

import copy
import hashlib
import json
import re

import torch


EXPERT = re.compile(r"blocks\.(\d+)\.moe\.experts\.(\d+)\.(gate|up|down)\.weight")
ROUTER = re.compile(r"blocks\.(\d+)\.moe\.(router\.weight|router_bias)")


def tensor_sha256(value):
    value = value.detach().cpu().contiguous()
    header = json.dumps([str(value.dtype), list(value.shape)]).encode()
    return hashlib.sha256(header + value.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def state_sha256(state):
    digest = hashlib.sha256()
    for key in sorted(state):
        digest.update(json.dumps([key, tensor_sha256(state[key])]).encode())
    return digest.hexdigest()


def _schema(state, expected, context):
    missing, extra = set(expected) - set(state), set(state) - set(expected)
    if missing or extra:
        raise ValueError(f"{context}: missing={sorted(missing)}, extra={sorted(extra)}")
    for key, reference in expected.items():
        value = state[key]
        if (not isinstance(value, torch.Tensor) or value.shape != reference.shape
                or value.dtype != reference.dtype):
            raise ValueError(f"{context}: shape/dtype mismatch at {key}")
        if value.is_floating_point() and not bool(torch.isfinite(value).all()):
            raise ValueError(f"{context}: nonfinite tensor at {key}")


def _static_buffers(source, target):
    """Check external byte/codec buffers, including nonpersistent KAS head indices.

    Copying a persistent embedding table cannot repair head indices constructed
    from a different table. These must match before any model-state conversion.
    """
    src = {key: value for key, value in source.named_buffers() if not key.startswith("blocks.")}
    dst = {key: value for key, value in target.named_buffers() if not key.startswith("blocks.")}
    if set(src) != set(dst):
        raise ValueError("External static buffer roles differ")
    for key, value in src.items():
        other = dst[key]
        if (value.shape != other.shape or value.dtype != other.dtype
                or not torch.equal(value.detach().cpu(), other.detach().cpu())):
            raise ValueError(f"External static buffer mismatch at {key}")


def _specifications(source, target, *, sparse=False):
    _static_buffers(source, target)
    src, dst = copy.deepcopy(source.spec), copy.deepcopy(target.spec)
    sm, tm = src["moe"], dst["moe"]
    if (sm["num_experts"], sm["top_k"], sm["num_shared"]) != (1, 1, 0):
        raise ValueError("Source must have one expert, top-1 and no shared experts")
    experts = tm["num_experts"]
    if sparse:
        if experts < 2 or not 1 <= tm["top_k"] < experts or tm["num_shared"] != 0:
            raise ValueError("Sparse upcycle requires 1 <= top-k < expert count and no shared experts")
    elif experts < 2 or tm["top_k"] != experts or tm["num_shared"] != 0:
        raise ValueError("Copy reference requires all target experts active and no shared experts")
    if sm["bias"] or tm["bias"]:
        raise ValueError("Only the lab's bias-free SwiGLU is supported")
    if sm["ffn_hidden"] != experts * tm["ffn_hidden"]:
        raise ValueError("Target experts must partition the source FFN exactly")
    for key in ("num_experts", "top_k", "ffn_hidden"):
        sm.pop(key)
        tm.pop(key)
    if src != dst:
        raise ValueError("Non-growth model settings differ; head/attention roles must stay unchanged")
    if len(source.blocks) != source.spec["n_layer"] or len(target.blocks) != target.spec["n_layer"]:
        raise ValueError("Model layer count does not match its specification")
    for model in (source, target):
        for block in model.blocks:
            spec, moe = model.spec["moe"], block.moe
            if (len(moe.experts), len(moe.shared), moe.topk) != (
                    spec["num_experts"], spec["num_shared"], spec["top_k"]):
                raise ValueError("Runtime expert configuration does not match model specification")
    return experts, target.spec["moe"]["ffn_hidden"]


def _entries(source, target, *, sparse=False):
    experts, hidden = _specifications(source, target, sparse=sparse)
    src, dst = source.state_dict(), target.state_dict()
    _schema(src, src, "source")
    used = set()
    for key, destination in dst.items():
        expert, router = EXPERT.fullmatch(key), ROUTER.fullmatch(key)
        action = {"target_key": key}
        if expert:
            layer, child, role = expert.groups()
            child = int(child)
            if child >= experts:
                raise ValueError(f"Unexpected target expert: {key}")
            source_key = f"blocks.{layer}.moe.experts.0.{role}.weight"
            axis, start, stop = (1 if role == "down" else 0), child * hidden, (child + 1) * hidden
            value = src[source_key].narrow(axis, start, hidden).detach().clone()
            scale = experts if role == "down" else 1
            value.mul_(scale)
            action.update(action="partition", source_key=source_key, axis=axis,
                          start=start, stop=stop, scale=scale)
        elif router:
            source_key = key
            if router.group(2) == "router_bias" and bool(torch.count_nonzero(src[key])):
                raise ValueError("Functional dense source must have a zero balancing bias")
            value = torch.zeros(destination.shape, dtype=destination.dtype, device=src[key].device)
            action.update(action="initialize_uniform_router", source_key=source_key,
                          source_disposition="discard redundant source router; initialize zeros")
        elif ".moe." in key:
            raise ValueError(f"Unsupported expert/router role: {key}")
        else:
            source_key = key
            if source_key not in src:
                raise ValueError(f"Missing source role: {source_key}")
            value = src[source_key].detach().clone()
            action.update(action="copy", source_key=source_key)
        used.add(source_key)
        if value.shape != destination.shape or value.dtype != destination.dtype:
            raise ValueError(f"Mapped source incompatible with target: {key}")
        if value.is_floating_point() and not bool(torch.isfinite(value).all()):
            raise ValueError(f"Mapping produced a nonfinite tensor at {key}")
        action.update(source_sha256=tensor_sha256(src[source_key]),
                      target_sha256=tensor_sha256(value))
        yield key, value, action
    if used != set(src):
        raise ValueError(f"Unaccounted source roles: {sorted(set(src) - used)}")


def _receipt(source, target, entries):
    return {
        "schema_version": 1,
        "kind": "partitioned_all_expert_copy_reference",
        "source_spec": copy.deepcopy(source.spec),
        "target_spec": copy.deepcopy(target.spec),
        "source_state_sha256": state_sha256(source.state_dict()),
        "entries": entries,
        "limitations": ["No perturbation or sparse-routing quality claim",
                        "No optimizer, sampler, RNG or checkpoint migration"],
    }


def build_copy_reference(source, target):
    """Return detached target tensors and a per-key receipt; mutate neither model."""
    state, entries = {}, []
    for key, value, action in _entries(source, target):
        state[key] = value
        entries.append(action)
    return state, _receipt(source, target, entries)


def load_copy_reference(source, target, state, receipt):
    """Validate keys, dtype, semantic mapped values and receipt before strict load.

    Prechecking keys is essential: MoE's historical compatibility loader can
    otherwise silently insert a missing router_bias even with strict=True.
    """
    _schema(state, target.state_dict(), "converted state")
    entries = []
    for key, expected, action in _entries(source, target):
        if not torch.equal(state[key].detach().cpu(), expected.detach().cpu()):
            raise ValueError(f"Mapped-value mismatch at {key}")
        entries.append(action)
    if receipt != _receipt(source, target, entries):
        raise ValueError("Conversion receipt does not match the source and target roles")
    target.load_state_dict(state, strict=True)
