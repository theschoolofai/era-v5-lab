"""Audit TSAI shape grouping and migrate optimizer state by conversion role.

The lab optimizer algorithm/factory is not replaced. checked_native_optimizer
rejects an outdated grouping rather than silently introducing a different one.
"""

import copy
import hashlib
import json

import torch

from .growth_reference import tensor_sha256
from .optim import Muon, Optimizers, build_optimizer


def tree_sha256(value):
    """Hash tensor values and primitive containers, including scalar Adam steps."""
    def encode(item):
        if isinstance(item, torch.Tensor):
            return ["tensor", tensor_sha256(item)]
        if isinstance(item, dict):
            pairs = [(encode(key), encode(val)) for key, val in item.items()]
            return ["dict", sorted(pairs, key=lambda pair: json.dumps(pair[0], sort_keys=True))]
        if isinstance(item, (tuple, list)):
            return [type(item).__name__, [encode(part) for part in item]]
        if item is None or type(item) in (str, int, float, bool):
            return [type(item).__name__, item]
        raise ValueError(f"Unsupported checkpoint value type: {type(item).__name__}")
    return hashlib.sha256(json.dumps(encode(value), sort_keys=True, allow_nan=False,
                                    separators=(",", ":")).encode()).hexdigest()


def optimizer_members(model, optimizer):
    if not isinstance(optimizer, Optimizers) or {name for name, _ in optimizer.named} != {"muon", "adamw"}:
        raise ValueError("TSAI growth requires exactly the lab Muon and AdamW groups; no SGD")
    if len(optimizer.named) != 2:
        raise ValueError("Duplicate optimizer group names")
    by_id = {id(parameter): name for name, parameter in model.named_parameters()}
    members, layout = {}, {}
    for kind, inner in optimizer.named:
        if not isinstance(inner, Muon if kind == "muon" else torch.optim.AdamW):
            raise ValueError(f"Unexpected optimizer algorithm for {kind}")
        layout[kind] = []
        for group in inner.param_groups:
            if kind == "muon" and group.get("weight_decay", 0) != 0:
                raise ValueError("Muon weight decay must be zero")
            names = []
            for parameter in group["params"]:
                name = by_id.get(id(parameter))
                if name is None or name in members:
                    raise ValueError("Optimizer has unknown or duplicate parameters")
                if parameter.ndim not in (0, 1, 2) or not parameter.requires_grad:
                    raise ValueError(f"Unsupported/frozen training parameter: {name}")
                expected = "muon" if parameter.ndim == 2 else "adamw"
                if kind != expected:
                    raise ValueError(f"{name}: {parameter.ndim}D parameter must use {expected}, got {kind}")
                members[name] = (kind, inner, parameter)
                names.append(name)
            layout[kind].append(names)
    if set(members) != set(dict(model.named_parameters())):
        raise ValueError("Some model parameters are absent from the optimizer")
    return members, layout


def validate_parameter_state(kind, parameter, state):
    if not isinstance(state, dict):
        raise ValueError("Parameter optimizer state must be a dictionary")
    if not state:
        return  # Native optimizers create state lazily.
    required = {"buf"} if kind == "muon" else {"step", "exp_avg", "exp_avg_sq"}
    if not required <= set(state) or set(state) - required - ({"max_exp_avg_sq"} if kind == "adamw" else set()):
        raise ValueError(f"Invalid {kind} parameter-state keys")
    for key, tensor in state.items():
        if not isinstance(tensor, torch.Tensor) or not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"Invalid/nonfinite optimizer tensor: {key}")
        if key == "step":
            if tensor.ndim != 0 or float(tensor) < 0 or float(tensor) != int(float(tensor)):
                raise ValueError("AdamW step must be a nonnegative scalar counter")
        elif tensor.shape != parameter.shape or tensor.dtype != parameter.dtype:
            raise ValueError(f"Optimizer tensor shape/dtype mismatch: {key}")


def audit_optimizer(model, optimizer):
    members, layout = optimizer_members(model, optimizer)
    populated = nonzero = 0
    for kind, inner, parameter in members.values():
        state = inner.state.get(parameter, {})
        validate_parameter_state(kind, parameter, state)
        if kind == "muon" and state:
            populated += 1
            nonzero += int(bool(torch.count_nonzero(state["buf"])))
    return dict(policy="all_2D_Muon_all_1D_AdamW", layout=layout,
                populated_muon_buffers=populated, nonzero_muon_buffers=nonzero)


def checked_native_optimizer(model, settings):
    optimizer = build_optimizer(model, settings)
    audit_optimizer(model, optimizer)
    return optimizer


def _verified_conversion(source, target, receipt):
    kind = receipt["kind"]
    if kind == "partitioned_all_expert_copy_reference":
        from .growth_reference import build_copy_reference
        state, expected = build_copy_reference(source, target)
    elif kind == "partitioned_sparse_upcycle":
        from .growth_sparse import build_sparse_upcycle
        policy = receipt["policy"]
        state, expected = build_sparse_upcycle(source, target, seed=policy["seed"],
                                               perturbation_rms=policy["perturbation_rms"], router_std=policy["router_std"])
    elif kind == "explicit_layer_map_depth_growth":
        from .growth_depth import build_depth_growth
        state, expected = build_depth_growth(source, target, layer_map=receipt["layer_map"])
    elif kind == "uniform_expert_family_growth":
        from .growth_experts import build_expert_growth
        policy = receipt["policy"]
        state, expected = build_expert_growth(source, target, seed=policy["seed"],
                                              perturbation_rms=policy["perturbation_rms"])
    elif kind == "dense_selected_shared_upcycle":
        from .growth_dense_channels import build_dense_channel_upcycle
        policy = receipt["policy"]
        state, expected = build_dense_channel_upcycle(source, target, seed=policy["seed"], perturbation_rms=policy["perturbation_rms"], router_std=policy["router_std"], channel_map=receipt["channel_map"])
    elif kind == "dense_full_shared_upcycle":
        from .growth_dense_shared import build_dense_shared_upcycle
        policy = receipt["policy"]
        state, expected = build_dense_shared_upcycle(source, target, seed=policy["seed"], perturbation_rms=policy["perturbation_rms"], router_std=policy["router_std"])
    elif kind == "inherited_shared_channels":
        from .growth_shared import build_shared_growth
        state, expected = build_shared_growth(source, target, channel_map=receipt["channel_map"])
    else:
        raise ValueError(f"Unsupported conversion kind: {kind}")
    if receipt != expected or tree_sha256(state) != tree_sha256(target.state_dict()):
        raise ValueError("Target model/receipt does not match the declared source conversion")


def migrate_optimizer_state(source, target, source_optimizer, target_optimizer, receipt):
    """Copy unchanged roles and reset transformed roles; keep target group settings.

    This is a stage transition, never an ordinary-resume operation. Plan and
    validate everything before mutating the fresh destination optimizer.
    """
    _verified_conversion(source, target, receipt)
    audit_optimizer(source, source_optimizer)
    audit_optimizer(target, target_optimizer)
    src, _ = optimizer_members(source, source_optimizer)
    dst, _ = optimizer_members(target, target_optimizer)
    if any(inner.state.get(parameter) for _, inner, parameter in dst.values()):
        raise ValueError("Optimizer migration requires a fresh target optimizer")
    actions = {entry["target_key"]: entry for entry in receipt["entries"]}
    pending, entries = [], []
    for name, (kind, inner, parameter) in dst.items():
        entry = actions[name]
        intent = entry.get("optimizer_intent")
        if intent is None:
            intent = "copy_source_state" if entry["action"] == "copy" else "reset_changed_state"
        if intent == "copy_source_state":
            source_kind, source_inner, source_parameter = src[entry["source_key"]]
            if source_kind != kind or source_parameter.shape != parameter.shape or source_parameter.device != parameter.device:
                raise ValueError(f"Incompatible unchanged optimizer role: {name}")
            state = copy.deepcopy(source_inner.state.get(source_parameter, {}))
            action = "copy"
        elif intent in ("reset_new_layer_state", "reset_changed_expert_state", "reset_changed_router_state", "reset_changed_state"):
            state, action = {}, "reset"
        else:
            raise ValueError(f"Unsupported optimizer intent for {name}: {intent}")
        validate_parameter_state(kind, parameter, state)
        pending.append((inner, parameter, state))
        entries.append(dict(target_key=name, source_key=entry["source_key"], optimizer=kind,
                            action=action, intent=intent, state_sha256=tree_sha256(state)))
    source_hash = tree_sha256(source_optimizer.state_dict())
    for inner, parameter, state in pending:
        if state:
            inner.state[parameter] = state
        else:
            inner.state.pop(parameter, None)
    return dict(schema_version=1, conversion_kind=receipt["kind"],
                conversion_receipt_sha256=tree_sha256(receipt), source_optimizer_sha256=source_hash,
                target_optimizer_sha256=tree_sha256(target_optimizer.state_dict()), entries=entries,
                copied_parameters=sum(entry["action"] == "copy" for entry in entries),
                reset_parameters=sum(entry["action"] == "reset" for entry in entries),
                target_group_settings="retained; LR/stage schedule supplied separately")
