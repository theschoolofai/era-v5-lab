"""What the RL loop supports today, stated and enforced (audit PT-016).

The implemented route is single-turn and synchronous: the trainer samples one completion per prompt with the current policy, scores
it and updates once per step. There is no per-turn environment loop, no observation/prefill action-mask builder, no context-compaction
history, no replay or off-policy consumption ledger. A configuration that asks for any of those is refused before a model is loaded,
so a PASS claim for the single-turn route is never read as a claim for multi-turn or asynchronous RL. Enable one of those only
together with its own trajectory/environment/behaviour-consumption code and tests.

Also here: the identity stamped on each step's record (behaviour identity, policy version, sha256 of the exact sampled ids)."""
from __future__ import annotations

import hashlib
import json

SUPPORTED_MODE = "single_turn_sync"


class CapabilityError(ValueError):
    pass


def _on(v) -> bool:
    return bool(v)


def _gt(n):
    return lambda v: v is not None and float(v) > n


# section -> {key: (enabled predicate, what it asks for)}
REFUSED = {
    "train": {
        "multi_turn": (_on, "multi-turn rollouts"), "max_turns": (_gt(1), "more than one turn per rollout"),
        "async": (_on, "asynchronous rollouts"), "async_rollouts": (_on, "asynchronous rollouts"),
        "replay": (_on, "replayed trajectories"), "replay_buffer": (_on, "a replay buffer"),
        "off_policy_steps": (_gt(0), "off-policy consumption"), "max_policy_lag": (_gt(0), "stale-policy consumption"),
        "context_compaction": (_on, "context compaction between turns"),
    },
    "task": {
        "multi_turn": (_on, "a multi-turn task"), "max_turns": (_gt(1), "more than one turn per task"),
        "environment_loop": (_on, "a per-turn environment loop"),
    },
}


def check_capabilities(cfg: dict) -> str:
    """Returns the supported mode, or raises CapabilityError naming every setting that asks for something not implemented."""
    problems = []
    caps = cfg.get("capabilities")
    if caps is not None:
        mode = caps.get("mode") if isinstance(caps, dict) else caps
        if mode != SUPPORTED_MODE:
            problems.append(f"capabilities.mode {mode!r}")
    for section, keys in REFUSED.items():
        block = cfg.get(section) or {}
        for key, (enabled, what) in keys.items():
            if key in block and enabled(block[key]):
                problems.append(f"{section}.{key}={block[key]!r} ({what})")
    if problems:
        raise CapabilityError("only the single-turn synchronous RL route is implemented; refused: " + "; ".join(problems))
    return SUPPORTED_MODE


def behavior_identity(cfg: dict, stop_id, sampler_kind: str) -> str:
    """sha256 of what fixes the behaviour policy's protocol for the run: model block, stop id, sampler and sampling settings."""
    t = cfg["train"]
    payload = {"model": cfg["model"], "stop_id": stop_id, "sampler": sampler_kind,
               "sampling": {k: t.get(k) for k in ("temperature", "k", "max_new")}}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def sampled_ids_sha256(prompts, rolls) -> str:
    """sha256 of the exact sampled integer ids (the action extent of every row, in prompt and row order)."""
    h = hashlib.sha256()
    for p, r in zip(prompts, rolls):
        for row, m in zip(r.seq[:, len(p):], r.cmask):
            ids = row[m].tolist()
            h.update(len(ids).to_bytes(4, "little") + b"".join(int(i).to_bytes(8, "little", signed=True) for i in ids))
    return h.hexdigest()
