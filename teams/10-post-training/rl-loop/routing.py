"""Routing stability: which experts each token picks, how evenly the load spreads, and how often picks change.

A frozen router keeps its weights, but the experts a token picks can still change, because the router's input (the
hidden state) depends on the attention weights we train. Gate 4 asks for a frozen router; this module measures
whether routing actually stays stable under RL:

    routing(policy, seq) [L, N, E]  dense routing weights: the top-k gate weights scattered over all E experts
    expert_load(w)       [L, E]  share of (token, slot) picks that go to each expert, per layer (rows sum to 1)
    load_ratio(load)     [L]     max share / mean share per layer (1.0 = perfectly even; 2.0 = one expert gets 2x)
    flip_rate(a, b)      share of tokens whose top-k expert SET differs in at least one layer, and per layer
    top1_flip_rate(a, b) share of (token, layer) pairs whose highest-weight expert differs
    mass_shift(a, b)     mean over (token, layer) of 0.5 * L1 distance between normalised routing weights
                         (0 = same experts with the same weights, 1 = completely different experts)

Why three change measures (A2, 5 Nov): the router scores in bf16, so the 8th and 9th expert are often nearly
tied, and a tiny weight change swaps them. The set flip rate counts each such swap in any of 16 layers, so it
is high even when almost no routing weight moves. mass_shift and top1_flip_rate say how much actually moved.

The trainer uses flip_rate in two ways: before vs after each optimiser step on the same tokens (drift per step),
and step 0 vs now on a fixed probe batch (drift over the run). Routing is read with forward hooks on the router
modules (OLMoE: model.layers.N.mlp.gate, which returns (logits, scores, top-k indices)).

Team 5's MoE (teams/05-architecture/harness/week2/model.py) never calls its `router` module: MoE.forward(x, valid) runs
`F.linear(flat.float(), self.router.weight.float()).softmax(-1)` itself, so a forward hook on `.router` never fires.
`record` therefore also puts a forward PRE-hook on every G5 MoE (`g5_moe_modules`) and recomputes, from the exact input
the MoE receives, the dense gates MoE.forward multiplies its experts by (`g5_gates`: softmax, top-k of scores plus
`router_bias` when the loss-free balancer is on, gates gathered from the unbiased softmax and renormalised, padding rows
zero). One batched expression per layer, no loop over tokens or experts. train.py and mismatch_probe.py still gate
their routing log on `router_modules` (OLMoE only), so their behaviour on Team 5's model is unchanged.

Per-layer shift between two routings of the same tokens (vectors [L], all batched):
    set_flip(a, b)  share of tokens whose top-k expert set differs in that layer (flip_rate's per-layer list)
    soft_tv(a, b)   mean over tokens of 0.5 * L1 between normalised routing weights (mass_shift, per layer)
    load_tv(a, b)   0.5 * L1 between the two expert-load distributions (0 = same load, 1 = disjoint experts)

Not measured here: the routing difference between vLLM and the training forward (R3, arXiv 2510.11370), because
vLLM does not hand back its expert choices in this setup.
"""
from __future__ import annotations

import re
from contextlib import contextmanager

import torch
import torch.nn.functional as F
from torch import nn, no_grad  # decorators without a dot: pr-guard reads '+@a.b' as an email

ROUTER_MODULE = re.compile(r"(^|\.)mlp\.gate$")


def router_modules(model) -> list:
    return [m for n, m in model.named_modules() if ROUTER_MODULE.search(n)]


def is_g5_moe(module) -> bool:
    """Team 5's MoE: a Linear `router` whose module is never called, an int `topk` and an `experts` list."""
    return isinstance(getattr(module, "router", None), nn.Linear) and isinstance(getattr(module, "topk", None), int) \
        and isinstance(getattr(module, "experts", None), nn.ModuleList)


def g5_moe_modules(model) -> list:
    return [m for m in model.modules() if is_g5_moe(m)]


def has_routing(model) -> bool:
    return bool(router_modules(model) or g5_moe_modules(model))


def g5_gates(mod, x: torch.Tensor, valid: torch.Tensor | None = None) -> torch.Tensor:
    """Dense gates [N, E] (float32) that Team 5's MoE.forward(x, valid) multiplies its experts by, recomputed from the
    same input: softmax of the router in fp32 with autocast off; the expert choice is the top-k of the softmax, plus
    `router_bias` when the loss-free balancer is on (`balance_gamma != 0`); the gate values are the unbiased softmax at
    the chosen experts, renormalised over the k; padding rows (valid False) are zero. Gathering the top-k values by
    their indices returns the same floats topk returns, so this matches either branch of MoE.forward bit for bit."""
    flat = x.detach().reshape(-1, x.shape[-1])
    with torch.autocast(device_type=x.device.type, enabled=False):
        scores = F.linear(flat.float(), mod.router.weight.float()).softmax(-1)
    if float(getattr(mod, "balance_gamma", 0.0) or 0.0) != 0.0:
        choice = (scores + mod.router_bias.to(scores.dtype)).topk(mod.topk, dim=-1).indices
    else:
        choice = scores.topk(mod.topk, dim=-1).indices
    gates = scores.gather(-1, choice)
    gates = gates / gates.sum(-1, keepdim=True)
    dense = torch.zeros_like(scores).scatter(-1, choice, gates)
    if valid is not None:
        dense = dense * valid.reshape(-1)[:, None]
    return dense


@contextmanager
def record(model):
    """Collects dense routing weights [N, E] per layer, in layer order, for every forward inside the block. OLMoE:
    forward hooks on the router modules. Team 5: pre-hooks on each MoE (g5_gates); N is every flattened (b, t) row,
    padding rows included as zeros, so a caller's [B, T] mask selects the same rows on either model."""
    store: list[torch.Tensor] = []

    def hook(mod, _inp, out):
        if isinstance(out, tuple) and len(out) >= 3:  # OLMoE: (logits, top-k weights, top-k ids)
            logits, w, idx = out[0], out[1], out[2]
        else:  # a plain linear router (including OLMoE under transformers 4.x): softmax, then top-k
            logits = out[0] if isinstance(out, tuple) else out
            k = getattr(mod, "top_k", getattr(getattr(model, "config", None), "num_experts_per_tok", 2))
            w, idx = torch.softmax(logits.float(), -1).topk(k, -1)
        n_exp = logits.shape[-1]
        w = w.detach().float().reshape(-1, idx.shape[-1])
        dense = torch.zeros(w.shape[0], n_exp, device=w.device).scatter_(1, idx.reshape(w.shape[0], -1), w)
        store.append(dense.cpu())

    def g5_hook(mod, args, kwargs):
        x = args[0] if args else kwargs["x"]
        valid = args[1] if len(args) > 1 else kwargs.get("valid")
        store.append(g5_gates(mod, x, valid).cpu())

    handles = [m.register_forward_hook(hook) for m in router_modules(model)]
    handles += [m.register_forward_pre_hook(g5_hook, with_kwargs=True) for m in g5_moe_modules(model)]
    try:
        yield store
    finally:
        for h in handles:
            h.remove()


@no_grad()
def routing(policy, seq: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor | None:
    """Dense routing weights [L, N, E] for the tokens where mask is True (all tokens if mask is None)."""
    if not has_routing(policy.model):
        return None
    was_training = policy.model.training
    policy.model.eval()
    with record(policy.model) as store:
        policy.logits(seq)
    policy.model.train(was_training)
    w = torch.stack(store)
    if mask is not None:
        w = w[:, mask.reshape(-1).cpu()]
    return w


def completion_positions(prompt_len: int, cmask: torch.Tensor) -> torch.Tensor:
    """Full-sequence mask [k, P + T] that selects the completion tokens only."""
    return torch.cat([torch.zeros(cmask.shape[0], prompt_len, dtype=torch.bool, device=cmask.device), cmask], 1)


def expert_load(w: torch.Tensor, n_experts: int | None = None) -> torch.Tensor:
    picks = (w > 0).float().sum(1)  # [L, E]
    return picks / picks.sum(-1, keepdim=True).clamp_min(1)


def load_ratio(load: torch.Tensor) -> torch.Tensor:
    return load.max(-1).values / load.mean(-1)


def flip_rate(a: torch.Tensor, b: torch.Tensor) -> tuple[float, list[float]]:
    """(share of tokens with a different expert set in >= 1 layer, per-layer share). a, b: [L, N, E] weights."""
    diff = ((a > 0) != (b > 0)).any(-1)  # [L, N]
    return float(diff.any(0).float().mean()), [round(float(x), 4) for x in diff.float().mean(-1)]


def top1_flip_rate(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.argmax(-1) != b.argmax(-1)).float().mean())


def mass_shift(a: torch.Tensor, b: torch.Tensor) -> float:
    na = a / a.sum(-1, keepdim=True).clamp_min(1e-12)
    nb = b / b.sum(-1, keepdim=True).clamp_min(1e-12)
    return float(0.5 * (na - nb).abs().sum(-1).mean())


def stack_layers(store: list[torch.Tensor], n_layers: int) -> torch.Tensor:
    """[L, N, E] from a `record` store filled by several forwards (layer order repeats per forward): each layer's rows
    concatenated in forward order. Loops over layers only."""
    if not n_layers or len(store) % n_layers:
        raise ValueError(f"{len(store)} recorded tensors do not split into {n_layers} layers")
    return torch.stack([torch.cat(store[layer::n_layers], 0) for layer in range(n_layers)])


def set_flip(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """[L]: share of tokens whose top-k expert set differs, per layer. a, b: [L, N, E] dense weights."""
    return ((a > 0) != (b > 0)).any(-1).float().mean(-1)


def soft_tv(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """[L]: mean over tokens of 0.5 * L1 between the normalised routing weights, per layer."""
    na = a / a.sum(-1, keepdim=True).clamp_min(1e-12)
    nb = b / b.sum(-1, keepdim=True).clamp_min(1e-12)
    return 0.5 * (na - nb).abs().sum(-1).mean(-1)


def load_tv(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """[L]: 0.5 * L1 between the expert-load distributions (expert_load) of a and b, per layer."""
    return 0.5 * (expert_load(a) - expert_load(b)).abs().sum(-1)


def routing_shift(a: torch.Tensor, b: torch.Tensor) -> dict:
    """JSON-ready per-layer shift from routing a to routing b on the same tokens ([L, N, E] each)."""
    if a.shape != b.shape:
        raise ValueError(f"routing shapes differ: {tuple(a.shape)} vs {tuple(b.shape)}")
    r = lambda t: [round(float(x), 6) for x in t]  # noqa: E731
    return {"layers": int(a.shape[0]), "tokens": int(a.shape[1]), "experts": int(a.shape[2]),
            "set_flip": r(set_flip(a, b)), "soft_tv": r(soft_tv(a, b)), "load_tv": r(load_tv(a, b)),
            "any_layer_set_flip": round(float(((a > 0) != (b > 0)).any(-1).any(0).float().mean()), 6),
            "load_ratio_before": r(load_ratio(expert_load(a))), "load_ratio_after": r(load_ratio(expert_load(b)))}
