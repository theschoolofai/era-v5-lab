"""C16: grow a V5 MoE from `old` to `new` experts per block by copying parents, with the optimizer state carried.

Everything is state-dict surgery on the production layout (v5/optim/groups.py): expert stacks `<moe>.experts.W_gate`/`W_up` [E, d, h]
and `W_down` [E, h, d], router `<moe>.router.gate.weight` [E, d]. Child c copies parent `parent[c]` (default c % old, so experts
0..old-1 stay themselves) in the weights, in the Muon momentum (`buf` [E, ...] rows; ZeRO-1 `bufs[e]` entries) and in the AdamW moments
of the router (`exp_avg`, `exp_avg_sq` rows; `step` kept). Any other tensor under the MoE module with `old` rows (for example a router
bias buffer) is row-copied the same way and listed in the plan. Nothing is reset. The grown optimizer is a fresh production optimizer
(build_groups + build_optimizers) that loads the expanded state; the parameter order is checked first so state indices line up.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass

import torch

ROLES = ("gate", "up", "down")
ROLE_SUFFIX = {"gate": ".W_gate", "up": ".W_up", "down": ".W_down"}
ROUTER_SUFFIX = ".router.gate.weight"


@dataclass(frozen=True)
class MoELayer:
    prefix: str  # module path of the MoE block, e.g. "blocks.3.moe"
    experts: dict[str, str]  # role -> state-dict key of the 3-D stack
    router: str  # state-dict key of router.gate.weight
    extra: tuple[str, ...]  # other tensors under `prefix` with `old` rows; row-copied too

    def grown_keys(self) -> tuple[str, ...]:
        return (*(self.experts[r] for r in ROLES), self.router, *self.extra)


@dataclass(frozen=True)
class Plan:
    old: int
    new: int
    parent: tuple[int, ...]  # len new; parent[c] in [0, old); parent[c] == c for c < old
    layers: tuple[MoELayer, ...]

    def grown_keys(self) -> set[str]:
        return {k for lay in self.layers for k in lay.grown_keys()}


def parent_map(old: int, new: int, parent_of: Callable[[int], int] | None = None) -> tuple[int, ...]:
    if old < 1 or new <= old or new % old:
        raise ValueError(f"new expert count {new} must be a larger multiple of the old count {old}")
    f = parent_of or (lambda c: c % old)
    pm = tuple(int(f(c)) for c in range(new))
    if pm[:old] != tuple(range(old)):
        raise ValueError("experts 0..old-1 must stay themselves (parent_of(c) == c for c < old)")
    if any(not 0 <= p < old for p in pm):
        raise ValueError("every parent must be an existing expert id")
    return pm


def discover(model_state: dict, old: int) -> tuple[MoELayer, ...]:
    """Find every MoE block: three 3-D stacks with `old` experts plus the router under the nearest enclosing module."""
    stacks = [k for k in model_state if k.endswith(tuple(ROLE_SUFFIX.values())) and model_state[k].ndim == 3]
    if not stacks:
        raise ValueError("no 3-D expert stacks (*.W_gate / *.W_up / *.W_down) in the model state")
    by_experts: dict[str, dict[str, str]] = {}
    for k in stacks:
        mod, _, leaf = k.rpartition(".")
        role = next(r for r, s in ROLE_SUFFIX.items() if s == "." + leaf)
        by_experts.setdefault(mod, {})[role] = k
    layers = []
    for experts_mod, roles in sorted(by_experts.items()):
        if set(roles) != set(ROLES):
            raise ValueError(f"{experts_mod}: expected W_gate, W_up and W_down, found {sorted(roles)}")
        g, u, d = (model_state[roles[r]] for r in ROLES)
        if not (g.shape[0] == u.shape[0] == d.shape[0] == old):
            raise ValueError(
                f"{experts_mod}: expert stacks have {g.shape[0]}/{u.shape[0]}/{d.shape[0]} experts, expected {old}"
            )
        if g.shape != u.shape or d.shape != (old, g.shape[2], g.shape[1]):
            raise ValueError(
                f"{experts_mod}: W_gate/W_up must be [E, d, h] and W_down [E, h, d]; "
                f"got {tuple(g.shape)}, {tuple(u.shape)}, {tuple(d.shape)}"
            )
        # Production layout: the router sits directly under the MoE module, one level above `experts`. The walk-up tolerates deeper
        # nesting; `extra` then deliberately captures every other tensor under that module with `old` rows, so a per-expert buffer
        # is never left at the old size (the proof asserts extra == () for the toy, so a non-empty extra is visible in the report).
        parts = experts_mod.split(".")
        for i in range(len(parts), 0, -1):
            prefix = ".".join(parts[:i])
            if prefix + ROUTER_SUFFIX in model_state:
                break
        else:
            raise ValueError(f"{experts_mod}: no router.gate.weight under any enclosing module")
        router = prefix + ROUTER_SUFFIX
        if model_state[router].shape != (old, g.shape[1]):
            raise ValueError(f"{router}: expected shape {(old, g.shape[1])}, got {tuple(model_state[router].shape)}")
        taken = {*roles.values(), router}
        extra = tuple(
            sorted(
                k
                for k, v in model_state.items()
                if k.startswith(prefix + ".") and k not in taken and v.ndim >= 1 and v.shape[0] == old
            )
        )
        layers.append(MoELayer(prefix, dict(roles), router, extra))
    return tuple(layers)


def make_plan(model_state: dict, old: int, new: int, parent_of: Callable[[int], int] | None = None) -> Plan:
    return Plan(old, new, parent_map(old, new, parent_of), discover(model_state, old))


def expand_rows(t: torch.Tensor, parent: tuple[int, ...]) -> torch.Tensor:
    """New tensor whose row c is row parent[c] of `t` (rows = dim 0)."""
    return t.index_select(0, torch.as_tensor(parent, device=t.device, dtype=torch.long)).contiguous()


def expand_model_state(model_state: dict, plan: Plan) -> dict:
    """Expanded copy of the model state: grown keys are row-copied new tensors, every other entry is the same object."""
    out = dict(model_state)
    for key in plan.grown_keys():
        out[key] = expand_rows(model_state[key], plan.parent)
    return out


def optimizer_param_names(model: torch.nn.Module, optimizers) -> dict[str, list[str]]:
    """Per optimizer ("muon", "adamw"): parameter names in the flat param_groups order, i.e. the index space of its state_dict()."""
    by_id = {id(p): n for n, p in model.named_parameters()}
    out = {}
    for name, opt in optimizers.named:
        names = []
        for g in opt.param_groups:
            for p in g["params"]:
                if id(p) not in by_id:
                    raise ValueError(f"{name}: a parameter in the optimizer is not in the model")
                names.append(by_id[id(p)])
        out[name] = names
    return out


def expand_param_state(st: dict, plan: Plan, name: str) -> dict:
    """Expanded state of one grown parameter: rows copied parent -> child; 0-dim counters kept; ZeRO-1 `bufs[e]` entries copied."""
    if not st:
        raise ValueError(f"{name}: empty optimizer state; prime the optimizer with a real step before growing")
    out = {}
    for key, v in st.items():
        if key == "bufs" and isinstance(v, dict):
            missing = sorted(set(plan.parent) - set(v))
            if missing:
                raise ValueError(
                    f"{name}: ZeRO-1 layout is missing the buffers of parents {missing[:4]} on this rank; gather before expanding"
                )
            out[key] = {c: v[p].clone() for c, p in enumerate(plan.parent)}
        elif isinstance(v, (list, tuple, dict)):
            raise ValueError(
                f"{name}: state {key!r} has an unsupported layout ({type(v).__name__}); "
                "only tensors, 0-dim counters and the ZeRO-1 bufs dict are carried"
            )
        elif isinstance(v, torch.Tensor) and v.ndim >= 1:
            if v.shape[0] != plan.old:
                raise ValueError(f"{name}: state {key!r} has {v.shape[0]} rows, expected {plan.old}")
            out[key] = expand_rows(v, plan.parent)
        else:
            out[key] = v.clone() if isinstance(v, torch.Tensor) else v
    return out


def expand_optimizer_state(optim_state: dict, names: dict[str, list[str]], plan: Plan) -> dict:
    """Expanded copy of Optimizers.state_dict(): grown parameters get row-copied state (no tensor shared with the input).

    Untouched parameters' entries are the same objects as in the input, so callers that keep using the parent optimizer must
    deepcopy its state_dict() first (grow() does).
    """
    grown = plan.grown_keys()
    out = {}
    for opt_name, sd in optim_state.items():
        order = names.get(opt_name)
        if order is None:
            raise ValueError(f"{opt_name}: no parameter name order supplied for this optimizer")
        if len(order) != sum(len(g["params"]) for g in sd["param_groups"]):
            raise ValueError(
                f"{opt_name}: parameter name order has {len(order)} entries, the optimizer state has another count"
            )
        state = {}
        for idx, pname in enumerate(order):
            if idx in sd["state"]:
                state[idx] = expand_param_state(sd["state"][idx], plan, pname) if pname in grown else sd["state"][idx]
            elif pname in grown:
                raise ValueError(f"{pname}: no optimizer state; the optimizer was never primed for it")
        out[opt_name] = {"state": state, "param_groups": copy.deepcopy(sd["param_groups"])}
    return out
