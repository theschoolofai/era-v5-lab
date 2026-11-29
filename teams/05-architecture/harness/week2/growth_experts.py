"""Uniform expert-family expansion by inherited clones and seeded perturbation.

Model-state conversion only. Fixed top-k duplication can crowd out source
families; output preservation and subsequent training recovery are not claimed.
"""

import copy
import re

import torch

from .growth_depth import BLOCK, BLOCK_ROLE, EXTERNAL, _runtime_roles
from .growth_reference import _schema, _static_buffers, state_sha256, tensor_sha256
from .growth_sparse import _perturb, _policy


EXPERT = re.compile(r"(blocks\.\d+\.moe\.experts\.)(\d+)(\.(?:gate|up|down)\.weight)")
ROUTER = re.compile(r"blocks\.\d+\.moe\.(router\.weight|router_bias)")


def _validate(source, target):
    _static_buffers(source, target)
    src, dst = copy.deepcopy(source.spec), copy.deepcopy(target.spec)
    old_count, new_count = src["moe"]["num_experts"], dst["moe"]["num_experts"]
    if old_count < 2 or new_count <= old_count or new_count % old_count:
        raise ValueError("Expert growth requires a larger uniform integer multiple of the source expert count")
    src["moe"].pop("num_experts")
    dst["moe"].pop("num_experts")
    if src != dst:
        raise ValueError("Expert-count growth cannot change top-k, depth, width, shared experts or head roles")
    patterns = source.spec.get("attn_pattern", ["G"] * source.spec["n_layer"])
    source_roles, target_roles = _runtime_roles(source, patterns), _runtime_roles(target, patterns)
    for original, grown in zip(source_roles, target_roles):
        original, grown = dict(original), dict(grown)
        original.pop("moe")
        grown.pop("moe")
        if original != grown:
            raise ValueError("Runtime non-expert roles differ")
    return old_count, new_count, new_count // old_count


def _entries(source, target, settings):
    old_count, new_count, factor = _validate(source, target)
    src, used = source.state_dict(), set()
    _schema(src, src, "expert-growth source")
    for key, destination in target.state_dict().items():
        expert, router, block = EXPERT.fullmatch(key), ROUTER.fullmatch(key), BLOCK.fullmatch(key)
        action = {"target_key": key}
        if expert:
            child = int(expert.group(2))
            if child >= new_count:
                raise ValueError(f"Invalid target expert ID at {key}")
            parent = child % old_count
            source_key = f"{expert.group(1)}{parent}{expert.group(3)}"
            value, perturbation = _perturb(src[source_key], settings, key)
            perturbation["units"] = "source expert units; no output rescaling"
            action.update(action="clone_and_perturb_expert", parent_expert=parent,
                          target_expert=child, perturbation=perturbation,
                          optimizer_intent="reset_changed_expert_state")
        elif router:
            source_key = key
            if router.group(1) == "router.weight":
                pieces, details = [], []
                for child in range(new_count):
                    parent = child % old_count
                    row, perturbation = _perturb(src[source_key][parent:parent + 1], settings,
                                                 f"{key}/row/{child}")
                    perturbation["units"] = "source router row units; no output rescaling"
                    pieces.append(row)
                    details.append(dict(target_row=child, source_row=parent, perturbation=perturbation))
                value = torch.cat(pieces, dim=0)
                action.update(action="clone_and_perturb_router_rows", rows=details,
                              optimizer_intent="reset_changed_router_state")
            else:
                value = src[source_key].repeat(factor).detach().clone() / factor
                action.update(action="clone_balance_bias", scale=1 / factor,
                              rationale="Exact copied router rows divide per-clone softmax scores by clone multiplicity; scaling bias matches that copy-only selection reference")
        elif (block and BLOCK_ROLE.fullmatch(block.group(2))) or key.startswith(EXTERNAL):
            source_key = key
            value = src[source_key].detach().clone()
            action.update(action="copy_unchanged_role", optimizer_intent="copy_source_state")
        else:
            raise ValueError(f"Unsupported expert-growth role at {key}")
        if value.shape != destination.shape or value.dtype != destination.dtype:
            raise ValueError(f"Expert-growth mapped shape/dtype mismatch at {key}")
        if value.is_floating_point() and not bool(torch.isfinite(value).all()):
            raise ValueError(f"Expert-growth produced nonfinite values at {key}")
        used.add(source_key)
        action.update(source_key=source_key, source_sha256=tensor_sha256(src[source_key]),
                      target_sha256=tensor_sha256(value))
        yield key, value, action
    if used != set(src):
        raise ValueError(f"Unaccounted source roles: {sorted(set(src) - used)}")


def _receipt(source, target, entries, settings):
    old_count, new_count = source.spec["moe"]["num_experts"], target.spec["moe"]["num_experts"]
    return dict(schema_version=1, kind="uniform_expert_family_growth", policy=settings,
                source_spec=copy.deepcopy(source.spec), target_spec=copy.deepcopy(target.spec),
                source_state_sha256=state_sha256(source.state_dict()), entries=entries,
                parent_map=[child % old_count for child in range(new_count)],
                clone_multiplicity=new_count // old_count, top_k=source.spec["moe"]["top_k"],
                limitations=["Fixed-top-k clones can select the same parent twice and displace another family",
                             "No output-preservation, router-recovery or quality claim",
                             "Optimizer intents recorded only; no optimizer/checkpoint migration"])


def _settings(seed, perturbation_rms):
    # Reuse the same per-key CPU perturbation policy; no new router is randomly
    # initialized here, so the upcycle-only router_std setting is removed.
    settings = _policy(seed, perturbation_rms, 0.01)
    settings.pop("router_std")
    settings["router_initialization"] = "inherit parent rows, then relative-RMS perturbation"
    settings["noise_algorithm"] = "CPU Gaussian normalized to requested RMS; no down-output rescaling"
    return settings


def build_expert_growth(source, target, *, seed, perturbation_rms=0.001):
    """Clone source families and router rows; mutate neither model/global RNG."""
    settings = _settings(seed, perturbation_rms)
    state, entries = {}, []
    for key, value, action in _entries(source, target, settings):
        state[key] = value
        entries.append(action)
    return state, _receipt(source, target, entries, settings)


def load_expert_growth(source, target, state, receipt, *, seed, perturbation_rms=0.001):
    """Audit every clone/noise realization and receipt before strict loading."""
    settings = _settings(seed, perturbation_rms)
    _validate(source, target)
    _schema(state, target.state_dict(), "expert-growth converted state")
    entries = []
    for key, value, action in _entries(source, target, settings):
        if not torch.equal(state[key].detach().cpu(), value.detach().cpu()):
            raise ValueError(f"Expert-growth mapped-value mismatch at {key}")
        entries.append(action)
    if receipt != _receipt(source, target, entries, settings):
        raise ValueError("Expert-growth receipt differs from the family/perturbation policy")
    target.load_state_dict(state, strict=True)
