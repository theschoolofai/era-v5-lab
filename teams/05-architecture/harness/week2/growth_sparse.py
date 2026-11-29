"""Seeded inherited-neuron sparse upcycling; model-state conversion only.

Each expert inherits a recorded dense-neuron partition before perturbation.
Only the new router is randomly initialized. No optimizer/checkpoint migration
or quality recovery is implemented here. Sparse output preservation is not claimed.
"""

import hashlib
import json
import math

import torch

from .growth_reference import _entries, _receipt, _schema, tensor_sha256


def _policy(seed, perturbation_rms, router_std):
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**63:
        raise ValueError("Conversion seed must be an integer in [0, 2**63)")
    for name, value in (("perturbation_rms", perturbation_rms), ("router_std", router_std)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    if router_std == 0:
        raise ValueError("Sparse router_std must be positive to avoid uniform tie routing")
    return dict(seed=seed, perturbation_rms=float(perturbation_rms), router_std=float(router_std),
                seed_derivation="SHA256 JSON [seed,purpose,target_key], first 8 bytes little-endian masked to 63 bits",
                noise_algorithm="CPU Gaussian normalized to requested RMS; add before down-output scaling")


def _generator(policy, key, purpose):
    payload = json.dumps([policy["seed"], purpose, key], separators=(",", ":")).encode()
    seed = int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") & (2**63 - 1)
    return torch.Generator(device="cpu").manual_seed(seed), seed


def _rms(value):
    return float(value.double().square().mean().sqrt())


def _perturb(inherited, policy, key):
    # Generate on CPU using a private generator, independent of destination
    # initialization, iteration order, training RNG and CUDA device layout.
    base = inherited.detach().cpu().contiguous()
    if base.dtype not in (torch.float32, torch.float64):
        raise ValueError("Sparse conversion currently supports FP32/FP64 source weights only")
    generator, seed = _generator(policy, key, "expert_perturbation")
    base_rms = _rms(base)
    requested = policy["perturbation_rms"] * base_rms
    if requested == 0:
        converted = base.clone()
    else:
        noise = torch.randn(base.shape, generator=generator, dtype=base.dtype)
        noise_rms = _rms(noise)
        if noise_rms == 0:
            raise ValueError("Degenerate perturbation realization")
        converted = base + noise * (requested / noise_rms)
    actual_delta = converted - base
    return converted.to(inherited.device), dict(
        seed=seed, inherited_rms=base_rms, requested_delta_rms=requested,
        realized_delta_rms=_rms(actual_delta),
        delta_sha256=tensor_sha256(actual_delta),
        units="before down-output scaling",
    )


def _sparse_entries(source, target, policy):
    src = source.state_dict()
    for key, value, action in _entries(source, target, sparse=True):
        if action["action"] == "partition":
            inherited = src[action["source_key"]].narrow(
                action["axis"], action["start"], action["stop"] - action["start"])
            value, perturbation = _perturb(inherited, policy, key)
            value.mul_(action["scale"])
            action.update(action="partition_and_perturb", perturbation=perturbation)
        elif action["action"] == "initialize_uniform_router":
            if key.endswith("router.weight"):
                if value.dtype not in (torch.float32, torch.float64):
                    raise ValueError("Sparse conversion currently supports FP32/FP64 router weights only")
                generator, seed = _generator(policy, key, "new_router")
                value = (torch.randn(value.shape, generator=generator, dtype=value.dtype)
                         * policy["router_std"]).to(value.device)
                action.update(action="initialize_new_router", seed=seed,
                              distribution="normal", std=policy["router_std"],
                              source_disposition="discard redundant source router; initialize new router")
            else:
                action.update(action="initialize_zero_balance_bias",
                              source_disposition="discard source balance bias; initialize zeros")
        if value.is_floating_point() and not bool(torch.isfinite(value).all()):
            raise ValueError(f"Sparse mapping produced a nonfinite tensor at {key}")
        action["target_sha256"] = tensor_sha256(value)
        yield key, value, action


def _sparse_receipt(source, target, entries, policy):
    receipt = _receipt(source, target, entries)
    receipt.update(kind="partitioned_sparse_upcycle", policy=policy,
                   limitations=["Sparse output preservation and quality recovery are not established",
                                "No optimizer, sampler, RNG or checkpoint migration"])
    return receipt


def build_sparse_upcycle(source, target, *, seed, perturbation_rms=0.001, router_std=0.01):
    """Inherit, perturb and audit target tensors; mutate neither model or global RNG."""
    policy = _policy(seed, perturbation_rms, router_std)
    state, entries = {}, []
    for key, value, action in _sparse_entries(source, target, policy):
        state[key] = value
        entries.append(action)
    return state, _sparse_receipt(source, target, entries, policy)


def load_sparse_upcycle(source, target, state, receipt, *, seed,
                        perturbation_rms=0.001, router_std=0.01):
    """Validate every inherited/noise realization and receipt before strict load."""
    policy = _policy(seed, perturbation_rms, router_std)
    _schema(state, target.state_dict(), "sparse converted state")
    entries = []
    for key, expected, action in _sparse_entries(source, target, policy):
        if not torch.equal(state[key].detach().cpu(), expected.detach().cpu()):
            raise ValueError(f"Sparse mapped-value mismatch at {key}")
        entries.append(action)
    if receipt != _sparse_receipt(source, target, entries, policy):
        raise ValueError("Sparse receipt does not match the conversion policy and roles")
    target.load_state_dict(state, strict=True)
