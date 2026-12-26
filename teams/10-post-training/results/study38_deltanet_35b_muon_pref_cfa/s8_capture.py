"""Full-position rollout routing, microbatch replay, and device-side telemetry."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from typing import NamedTuple

import torch


def router_modules(model):
    modules = [mod for name, mod in model.named_modules() if name.endswith(".mlp.gate")]
    if not modules or any(not 1 <= mod.num_experts <= 256 for mod in modules):
        raise ValueError("expected OLMoE router modules with uint8 expert IDs")
    return modules


class Routes(NamedTuple):
    ids: torch.Tensor      # [layer, row, input position, slot], uint8
    weights: torch.Tensor  # same shape, fp32 values as returned by the rollout router
    margins: torch.Tensor | None = None

    def slice(self, rows, positions=slice(None)):
        return Routes(self.ids[:, rows, positions], self.weights[:, rows, positions],
                      None if self.margins is None else self.margins[:, rows, positions])


@dataclass
class Batch:
    seq: torch.Tensor
    cmask: torch.Tensor
    rollout_lp: torch.Tensor | None
    routes: Routes | None
    replay_valid: torch.Tensor | None = None
    entropy: torch.Tensor | None = None

    def valid(self, plen):
        if self.replay_valid is not None:
            return self.replay_valid
        return torch.cat((torch.ones_like(self.seq[:, :plen], dtype=torch.bool), self.cmask), dim=1)


class RolloutCapture:
    """Store prefill and each cached input in place. Slicing removes left padding after generation."""

    def __init__(self, modules, batch, width, max_new):
        self.modules, self.batch, self.width = modules, batch, width
        self.positions = [0] * len(modules)
        device = modules[0].weight.device
        shape = (len(modules), batch, width + max_new, modules[0].top_k)
        self.routes = Routes(torch.empty(shape, dtype=torch.uint8, device=device),
                             torch.empty(shape, dtype=torch.float32, device=device))

    def hook(self, layer):
        def record(_mod, _inputs, output):
            _, w, ids = output
            ids = ids.detach().reshape(self.batch, -1, ids.shape[-1])
            start, count = self.positions[layer], ids.shape[1]
            if count != (self.width if start == 0 else 1):
                raise RuntimeError("rollout did not use a full prefill followed by cached decode")
            end = start + count
            self.routes.ids[layer, :, start:end].copy_(ids)
            self.routes.weights[layer, :, start:end].copy_(w.detach().reshape_as(ids))
            self.positions[layer] = end
        return record

    def install(self, stack):
        for layer, mod in enumerate(self.modules):
            stack.callback(mod.register_forward_hook(self.hook(layer)).remove)

    def finish(self, n_gen, terminal):
        end = self.width + n_gen - int(not terminal)
        if any(position != end for position in self.positions):
            raise RuntimeError("rollout routing is missing some input positions")
        if end < self.routes.ids.shape[2]:
            self.routes.ids[:, :, end:].zero_()
            self.routes.weights[:, :, end:].zero_()
        return self.routes


@contextmanager
def teacher_routes(modules, valid, replay=None, mode="Dynamic", capture=False, margin=False):
    """Replay the exact rows/positions of this forward. Masked positions use the native router."""
    if mode not in ("Dynamic", "R3-idx", "R3-idx+w"):
        raise ValueError(f"unknown routing mode {mode}")
    enabled = mode != "Dynamic"
    if enabled and (replay is None or replay.ids.shape[:3] != (len(modules), *valid.shape)):
        raise ValueError("replay shape does not match this microbatch")
    seen = []

    def hook(layer):
        def route(mod, _inputs, out):
            logits, weights, ids = out
            if enabled:
                mask = valid.reshape(-1, 1)
                replay_idx = replay.ids[layer].reshape_as(ids).long()
                ids = torch.where(mask, replay_idx, ids)
                if mode == "R3-idx":
                    chosen = torch.softmax(logits, dtype=torch.float32, dim=-1).gather(-1, ids)
                    if mod.norm_topk_prob:
                        chosen = chosen / chosen.sum(-1, keepdim=True)
                    weights = chosen.to(weights.dtype)
                else:
                    saved = replay.weights[layer].reshape_as(weights).to(weights.dtype)
                    weights = torch.where(mask, saved, weights)
            if capture:
                shape = (*valid.shape, mod.top_k)
                gap = None
                if margin:
                    top = logits.detach().float().topk(mod.top_k + 1, dim=-1).values
                    gap = (top[:, -2] - top[:, -1]).reshape(valid.shape)
                seen.append((layer, ids.detach().reshape(shape).to(torch.uint8),
                             weights.detach().reshape(shape).float(), gap))
            return (logits, weights, ids) if enabled else None
        return route

    with ExitStack() as stack:
        if capture or enabled:
            for layer, mod in enumerate(modules):
                stack.callback(mod.register_forward_hook(hook(layer)).remove)
        yield seen


def collected(seen, layers):
    if len(seen) != layers or any(i != row[0] for i, row in enumerate(seen)):
        raise RuntimeError("unexpected router call order")
    return Routes(torch.stack([row[1] for row in seen]), torch.stack([row[2] for row in seen]),
                  torch.stack([row[3] for row in seen]) if seen[0][3] is not None else None)


def tf_chunks(policy, modules, roll, plen, micro_rows, mode="Dynamic", capture=False, entropy=False, margin=False):
    """Yield a microbatch while its hooks are installed, including during the caller's backward."""
    width = roll.seq.shape[1]
    valid = roll.valid(plen)
    for start in range(0, roll.seq.shape[0], micro_rows):
        rows = slice(start, start + micro_rows)
        seq = roll.seq[rows]
        replay = roll.routes.slice(rows) if roll.routes is not None else None
        with teacher_routes(modules, valid[rows], replay, mode, capture, margin) as seen:
            logits = policy.logits(seq)[:, plen - 1:width - 1].float()
            lsm = torch.log_softmax(logits, dim=-1)
            del logits
            lp = lsm.gather(-1, seq[:, plen:, None]).squeeze(-1)
            with torch.no_grad():
                ent = -lsm.exp().mul_(lsm).sum(-1) if entropy else None
            del lsm
            yield rows, lp, ent, collected(seen, len(modules)) if capture else None


def log_ratio_sums(lp, rollout_lp, mask):
    delta = torch.where(mask, (lp.detach() - rollout_lp).double(), 0.0)
    outside = mask & ((delta < -0.22314355131420976) | (delta > 0.18232155679395462))
    return torch.stack([(delta.expm1() - delta).sum(), delta.abs().sum(), outside.sum(), mask.sum()])


def route_sums(a, b, mask, n_experts):
    """Exact set comparison and Study 7's normalized dense routing-mass shift."""
    ai, bi = a.ids.long(), b.ids.long()
    top1 = ai.gather(-1, a.weights.argmax(-1, keepdim=True)) != bi.gather(-1, b.weights.argmax(-1, keepdim=True))
    topk = (ai.sort(dim=-1).values != bi.sort(dim=-1).values).any(-1)
    shape = (*ai.shape[:-1], n_experts)
    aw = a.weights.new_zeros(shape).scatter_(-1, ai, a.weights)
    bw = b.weights.new_zeros(shape).scatter_(-1, bi, b.weights)
    raw = (aw - bw).abs().sum(-1) * 0.5
    aw = aw / aw.sum(-1, keepdim=True).clamp_min(1e-12)
    bw = bw / bw.sum(-1, keepdim=True).clamp_min(1e-12)
    mass = (aw - bw).abs().sum(-1) * 0.5
    top1 = top1.squeeze(-1) & mask
    topk = topk & mask
    return torch.stack([top1.any(0).sum(), topk.any(0).sum(),
                        torch.where(mask, mass, 0).sum(dtype=torch.float64), mask.sum(),
                        torch.where(mask, raw, 0).sum(dtype=torch.float64)]), top1.sum((1, 2)), topk.sum((1, 2))


def expert_load(routes, valid, n_experts):
    ids = routes.ids.flatten(1).long()
    layers, count = ids.shape
    counts = ids.new_zeros((layers, n_experts))
    mask = valid[:, :, None].expand_as(routes.ids[0]).reshape(-1)
    return counts.scatter_add_(1, ids, mask.long().expand(layers, count))
