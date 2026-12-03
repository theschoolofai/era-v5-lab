"""T05 R6 reference: a reversible midpoint stack with layer attention ON, for the R6 tests.

Until the production reversible stack is released (TSAI: Saturday 5 Dec code release), the tests need a stack to
run layer attention in. This one follows Team 6's tested midpoint stack (teams/06-performance/models/reversible.py:
prev = curr = x at the start, next = prev + 2h * update(curr); inverse prev = next - 2h * update(curr); two-pass
backward: invert, recompute with grad, local backward). Layer attention is the production module from
era-v5-review-team-04 v5/model/lattn.py (402885f), passed in by the tests; tests/r6_pin/lattn.py is a hash-checked copy
for runs without that clone.

With layer attention, block k's update is
    g_k = LayerAttention(y=f_k(curr_k), x=curr_k, deltas=[D_0 .. D_{k-1}]) = f_k(curr_k) + alpha * rn(mix)
    D_k = f_k(curr_k)          (block k's own change, the plain-stack "block(x) - x"; before layer attention)
The inverse of block k needs D_0 .. D_{k-1}, which belong to blocks BELOW k, which the backward reaches only later.
So this stack keeps the deltas from the forward (one [B, T, d] tensor per block) and rebuilds every block state
by inversion. That is the design choice the tests make explicit; what "delta" is in the production 4-stream mHC
stack is KE2's decision (LATTN_INTERFACE.md, "Not in this file").

PLUG-IN: run_reversible(x, blocks, lattn) and run_plain(x, blocks, lattn) are what the tests call. When the
production stack is released, point these two at it and the tests run unchanged.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    """A pre-norm SwiGLU block function f (Team 6: f must be pre-norm). h is the midpoint step."""

    def __init__(self, d: int, hidden: int, h: float = 0.5):
        super().__init__()
        self.h = h
        self.norm = nn.RMSNorm(d)
        self.gate = nn.Linear(d, hidden, bias=False)
        self.up = nn.Linear(d, hidden, bias=False)
        self.down = nn.Linear(hidden, d, bias=False)

    def f(self, x):
        z = self.norm(x)
        return self.down(F.silu(self.gate(z)) * self.up(z))


def update(blk, lattn, curr, deltas):
    """(g, D): g = f(curr) + layer attention over the earlier deltas; D = f(curr), this block's delta."""
    D = blk.f(curr)
    g = lattn(D, curr, deltas) if lattn is not None else D
    return g, D


def run_plain(x, blocks, lattn):
    """The same midpoint recurrence with ordinary autograd (every activation kept): the reference."""
    prev, curr, deltas = x, x, []
    for blk in blocks:
        g, D = update(blk, lattn, curr, deltas)
        prev, curr = curr, prev + 2.0 * blk.h * g
        deltas.append(D)
    return curr


class _Reversible(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, blocks, lattn, trace):
        ctx.blocks, ctx.lattn, ctx.trace = blocks, lattn, trace
        with torch.no_grad():
            prev, curr, deltas = x, x, []
            for blk in blocks:
                if trace is not None:
                    trace.setdefault("fwd_curr", []).append(curr.clone())
                g, D = update(blk, lattn, curr, deltas)
                if trace is not None:
                    trace.setdefault("fwd_g", []).append(g.clone())
                    trace.setdefault("fwd_D_kept", []).append(D.clone())
                prev, curr = curr, prev + 2.0 * blk.h * g
                deltas.append(D)
        ctx.deltas = deltas if lattn is not None else []   # kept: block k's inverse needs D_0 .. D_{k-1}
        if trace is not None:
            trace["kept_delta_bytes"] = sum(d.numel() * d.element_size() for d in deltas) if lattn is not None else 0
            trace["kept_pair_bytes"] = 2 * curr.numel() * curr.element_size()
        ctx.save_for_backward(prev, curr)         # the only states kept; the rest are rebuilt
        return curr

    @staticmethod
    def backward(ctx, grad_out):
        blocks, lattn, trace, deltas = ctx.blocks, ctx.lattn, ctx.trace, ctx.deltas
        po, co = ctx.saved_tensors                # pair after the last block: (curr_i, next_i)
        # Gradients of the pair (first slot, second slot), as in Team 6's ReversibleStack.
        g_prev, g_curr = torch.zeros_like(grad_out), grad_out
        g_delta = [torch.zeros_like(d) for d in deltas]
        for i in reversed(range(len(blocks))):
            blk = blocks[i]
            with torch.no_grad():                 # pass 1: invert, prev_i = next_i - 2h * g_i(curr_i)
                g_inv, _ = update(blk, lattn, po, deltas[:i])
                rec_prev = co - 2.0 * blk.h * g_inv
            with torch.enable_grad():             # pass 2: recompute with grad, then the local backward
                b = po.detach().requires_grad_(True)
                ds = [d.detach().requires_grad_(True) for d in deltas[:i]]
                g, D = update(blk, lattn, b, ds)
                outs, grads = [2.0 * blk.h * g], [g_curr]
                if lattn is not None and i < len(blocks) - 1:   # D_i is read by later blocks' layer attention
                    outs.append(D)
                    grads.append(g_delta[i])
                torch.autograd.backward(outs, grads)
            if trace is not None:
                trace.setdefault("bwd_curr", {})[i] = po.clone()
                trace.setdefault("bwd_g_inv", {})[i] = g_inv.clone()
                trace.setdefault("bwd_g", {})[i] = g.detach().clone()
                trace.setdefault("bwd_D", {})[i] = D.detach().clone()
            for j, dj in enumerate(ds):
                if dj.grad is not None:
                    g_delta[j] = g_delta[j] + dj.grad
            # pair in = (prev_i, curr_i), pair out = (curr_i, prev_i + 2h g_i(curr_i)):
            # d/dprev_i = g_curr (identity into next); d/dcurr_i = g_prev (passed through) + through g_i.
            b_grad = b.grad if b.grad is not None else torch.zeros_like(b)
            g_prev, g_curr = g_curr, g_prev + b_grad
            po, co = rec_prev, po
        if trace is not None:
            trace["rebuilt_x"] = po.clone()       # the stack's input, rebuilt by inverting every block
        ctx.deltas = ctx.trace = None
        return g_prev + g_curr, None, None, None  # the input feeds both slots


def run_reversible(x, blocks, lattn, trace=None):
    """The reversible stack: keeps only the last pair and the deltas; rebuilds the rest in backward."""
    return _Reversible.apply(x, blocks, lattn, trace)


@torch.no_grad()
def reconstruction_error(x, blocks, lattn) -> float:
    """||x' - x|| / ||x|| after running forward and inverting every block (Team 6's check, with layer attention)."""
    prev, curr, deltas = x, x, []
    for blk in blocks:
        g, D = update(blk, lattn, curr, deltas)
        prev, curr = curr, prev + 2.0 * blk.h * g
        deltas.append(D)
    po, co = prev, curr
    for i in reversed(range(len(blocks))):
        g, _ = update(blocks[i], lattn, po, deltas[:i])
        po, co = co - 2.0 * blocks[i].h * g, po
    return ((po.double() - x.double()).norm() / x.double().norm()).item()
