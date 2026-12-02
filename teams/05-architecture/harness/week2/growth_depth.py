"""Role-aware model-state depth growth with explicit zero-based layer maps.

Copied blocks change the composed function. This is not output preservation,
head recovery, optimizer migration or a resumable stage checkpoint.
"""

import copy
import math
import re

import torch

from .growth_reference import _schema, _static_buffers, state_sha256, tensor_sha256


BLOCK = re.compile(r"blocks\.(\d+)\.(.+)")
BLOCK_ROLE = re.compile(
    r"(?:n[12]\.weight|attn\.(?:[qkvo]\.weight|gate\.(?:weight|bias)|sink)"
    r"|moe\.(?:router\.weight|router_bias|(?:experts|shared)\.\d+\.(?:gate|up|down)\.weight))"
)
EXTERNAL = ("embedding.", "head.", "codec.", "norm.", "mtp_head.")


def _runtime_roles(model, patterns):
    spec, result = model.spec, []
    if len(model.blocks) != spec["n_layer"]:
        raise ValueError("Runtime depth differs from model specification")
    for index, block in enumerate(model.blocks):
        attn, moe = block.attn, block.moe
        if moe._balance_load is not None or moe.expert_load is not None:
            raise ValueError("Depth conversion requires an update boundary with no pending router counters")
        if spec["moe"]["bias"]:
            raise ValueError("Only the lab's bias-free expert roles are supported")
        expected = dict(
            local=patterns[index] == "L", nh=spec["n_head"], nkv=spec["n_kv_head"],
            d=spec["n_embd"] // spec["n_head"], theta=spec["rope_theta"],
            rotary_dim=2 * math.floor(spec.get("rotary_fraction", 1.0)
                                     * (spec["n_embd"] // spec["n_head"]) / 2),
            sdpa=spec.get("attn_impl", "eager") == "sdpa" and patterns[index] != "L",
            window=spec.get("attn_window") if patterns[index] == "L" else None,
            sink=patterns[index] == "L" and spec.get("attn_sink", False),
            gate=spec.get("attn_gate", False),
            gate_input=spec.get("attn_gate_input") if spec.get("attn_gate", False) else None,
            norm_eps=(spec["norm_eps"], spec["norm_eps"]),
            width=(spec["n_embd"], spec["n_embd"]),
            moe=(spec["moe"]["num_experts"], spec["moe"]["num_shared"], spec["moe"]["top_k"]),
            balance_gamma=float(spec["moe"].get("bias_gamma") or 0.0),
        )
        actual = {name: getattr(attn, name) for name in
                  ("local", "nh", "nkv", "d", "theta", "rotary_dim", "sdpa", "window")}
        actual.update(sink=attn.sink is not None, gate=attn.gate is not None,
                      gate_input=getattr(attn, "gate_input", None),
                      norm_eps=(block.n1.eps, block.n2.eps),
                      width=(block.n1.weight.numel(), block.n2.weight.numel()),
                      moe=(len(moe.experts), len(moe.shared), moe.topk), balance_gamma=moe.balance_gamma)
        if actual != expected:
            raise ValueError(f"Runtime layer {index} differs from its declared attention/expert role")
        result.append(actual)
    return result


def _validate(source, target, layer_map):
    _static_buffers(source, target)
    src, dst = copy.deepcopy(source.spec), copy.deepcopy(target.spec)
    old_depth, new_depth = src["n_layer"], dst["n_layer"]
    if old_depth < 1 or new_depth <= old_depth:
        raise ValueError("Depth growth requires a strictly deeper target")
    if not isinstance(layer_map, (list, tuple)) or len(layer_map) != new_depth:
        raise ValueError("Supply one explicit zero-based source layer per target layer")
    if any(type(index) is not int or not 0 <= index < old_depth for index in layer_map):
        raise ValueError("Layer-map indices must be zero-based source-layer integers")
    if set(layer_map) != set(range(old_depth)):
        raise ValueError("Depth growth must retain every source layer; pruning is a separate operation")
    old_pattern, new_pattern = src.pop("attn_pattern", ["G"] * old_depth), dst.pop("attn_pattern", ["G"] * new_depth)
    for pattern, depth in ((old_pattern, old_depth), (new_pattern, new_depth)):
        if not isinstance(pattern, list) or len(pattern) != depth or any(p not in ("G", "L") for p in pattern):
            raise ValueError("Attention pattern must explicitly match the model depth")
    src.pop("n_layer")
    dst.pop("n_layer")
    if src != dst:
        raise ValueError("Depth conversion cannot change width, experts, position or head settings")
    old_roles, new_roles = _runtime_roles(source, old_pattern), _runtime_roles(target, new_pattern)
    layers, seen = [], set()
    for destination, origin in enumerate(layer_map):
        if old_roles[origin] != new_roles[destination]:
            raise ValueError(f"Attention/expert role mismatch: source {origin} to target {destination}")
        layers.append(dict(target_layer=destination, source_layer=origin,
                           attention_role=old_pattern[origin], is_new_copy=origin in seen,
                           optimizer_intent="reset_new_layer_state" if origin in seen else "copy_source_state"))
        seen.add(origin)
    return layers


def _entries(source, target, layers):
    src = source.state_dict()
    _schema(src, src, "depth source")
    used = set()
    for key, destination in target.state_dict().items():
        block = BLOCK.fullmatch(key)
        action = {"target_key": key}
        if block:
            index, suffix = int(block.group(1)), block.group(2)
            if index >= len(layers) or not BLOCK_ROLE.fullmatch(suffix):
                raise ValueError(f"Unsupported block tensor role at {key}")
            layer = layers[index]
            source_key = f"blocks.{layer['source_layer']}.{suffix}"
            action.update(action="layer_map", **layer)
        elif key.startswith(EXTERNAL):
            source_key = key
            action.update(action="copy_external_role", optimizer_intent="copy_source_state")
        else:
            raise ValueError(f"Unsupported external tensor role at {key}")
        if source_key not in src:
            raise ValueError(f"Missing mapped source role {source_key}")
        value = src[source_key].detach().clone()
        if value.shape != destination.shape or value.dtype != destination.dtype:
            raise ValueError(f"Depth mapped shape/dtype mismatch at {key}")
        used.add(source_key)
        action.update(source_key=source_key, source_sha256=tensor_sha256(src[source_key]),
                      target_sha256=tensor_sha256(value))
        yield key, value, action
    if used != set(src):
        raise ValueError(f"Unaccounted source roles: {sorted(set(src) - used)}")


def _receipt(source, target, layers, entries):
    source_terminal = source.spec["n_layer"] - 1
    final_source = layers[-1]["source_layer"]
    return dict(
        schema_version=1, kind="explicit_layer_map_depth_growth", index_base=0,
        source_spec=copy.deepcopy(source.spec), target_spec=copy.deepcopy(target.spec),
        source_state_sha256=state_sha256(source.state_dict()),
        layer_map=[layer["source_layer"] for layer in layers], layers=layers, entries=entries,
        head_transfer=dict(action="copy_head_and_final_norm_unchanged", source_terminal_layer=source_terminal,
                           target_terminal_source_layer=final_source,
                           ends_on_source_terminal=final_source == source_terminal,
                           heldout_interface_validation_required=True, recovery_status="not_tested",
                           policy="Retain inherited head; matched all-parameter continuation and held-out recovery before promotion; lower training loss alone is insufficient"),
        limitations=["Depth growth changes the composed function even when ending on the source terminal",
                     "Optimizer intent is recorded only; optimizer state is not migrated",
                     "No training, head recovery or checkpoint/RNG/sampler migration is established"],
    )


def build_depth_growth(source, target, *, layer_map):
    """Copy source layers by role; no source, target or global RNG mutation."""
    layers = _validate(source, target, layer_map)
    state, entries = {}, []
    for key, value, action in _entries(source, target, layers):
        state[key] = value
        entries.append(action)
    return state, _receipt(source, target, layers, entries)


def load_depth_growth(source, target, state, receipt, *, layer_map):
    """Validate the map, all values and head/role receipt before strict loading."""
    layers = _validate(source, target, layer_map)
    _schema(state, target.state_dict(), "depth converted state")
    entries = []
    for key, value, action in _entries(source, target, layers):
        if not torch.equal(state[key].detach().cpu(), value.detach().cpu()):
            raise ValueError(f"Depth mapped-value mismatch at {key}")
        entries.append(action)
    if receipt != _receipt(source, target, layers, entries):
        raise ValueError("Depth receipt does not match the layer map and source roles")
    target.load_state_dict(state, strict=True)
