"""Shared multi-token-prediction block (design task 4, arm mtp).

One block is reused at every depth (MTP_DEPTHS = 2): depth k predicts token t+1+k at position t from the previous
depth's state (the trunk's output for k = 1) and the input embedding of token t+k, then scores it with the main KAS
head (shared weights). Per depth: RMSNorm both inputs, concatenate, project 2W -> W, then one dense pre-norm block
(Team 5's GQA and SwiGLU). The loss is main NLL + MTP_WEIGHT / MTP_DEPTHS * (sum of the depths' NLL), all summed like
train_week2.scored_ntp_loss, which the trainer then divides by the main token count.

The trainer is not edited: ``model.mtp_head`` stays None (so the trainer keeps its scored path) and
``make_patched_loss`` replaces ``train_week2.scored_ntp_loss`` for this arm. In eval mode (held-out evaluation, the
checkpoint probe) the patched loss is the plain one. The trunk runs once per step; every head call shares one
dropout mask (the fold head's shared_fold, or one dropped_correction for the gather head), and the head is scored in
checkpointed pieces of positions so three vocabulary-wide heads fit a 16 GB GPU. ``loss_ntp`` in the trainer's metrics
includes the MTP term for this arm; the MTP part alone is ``model.last_mtp_loss``. Held-out bits per byte, the
screen's measure, is unaffected.
"""

from __future__ import annotations

from contextlib import nullcontext

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from arch49m.arms import MTP_DEPTHS, MTP_WEIGHT

PIECE = 2048          # positions per checkpointed head piece: [2048 x 131,072] fp32 logits is 1 GiB


class SharedMTP(nn.Module):
    def __init__(self, m: dict):
        super().__init__()
        from week2.model import GQA, RMSNorm, SwiGLU

        w, eps = m["n_embd"], m["norm_eps"]
        self.norm_h, self.norm_e = RMSNorm(w, eps), RMSNorm(w, eps)
        self.merge = nn.Linear(2 * w, w, bias=False)
        self.n1, self.n2 = RMSNorm(w, eps), RMSNorm(w, eps)
        self.attn = GQA(m)
        self.ffn = SwiGLU(w, m["moe"]["ffn_hidden"])

    def step(self, h, next_emb, segments=None):
        x = self.merge(torch.cat([self.norm_h(h), self.norm_e(next_emb.to(h.dtype))], dim=-1))
        x = x + self.attn(self.n1(x), residual=x, segments=segments)
        return x + self.ffn(self.n2(x))


def mtp_targets(targets: torch.Tensor, depth: int, segments=None) -> torch.Tensor:
    """targets shifted left by `depth` (position t gets token t+1+depth), -100 past the row end and where the shift
    leaves the document (the trainer's MTP rule, for any depth)."""
    out = torch.full_like(targets, -100)
    out[:, :-depth] = targets[:, depth:]
    if segments is not None:
        doc = segments[0]
        same = doc[:, :-depth] == doc[:, depth:]
        out[:, :-depth] = out[:, :-depth].masked_fill(~same, -100)
    return out


def _token_nll(logits, y):
    return F.cross_entropy(logits.float(), y, reduction="sum")


def _scored_sum(head, h, y, correction, piece):
    """Sum of NLL of head(h) against y, in checkpointed pieces of `piece` positions (0: one piece)."""
    def run(a, b):
        return _token_nll(head(a) if correction is None else head(a, correction), b)

    if not piece or h.shape[0] <= piece:
        return run(h, y)
    total = None
    for i in range(0, h.shape[0], piece):
        part = checkpoint(run, h[i:i + piece], y[i:i + piece], use_reentrant=False)
        total = part if total is None else total + part
    return total


def mtp_and_main_loss(model, ids, targets, segments=None, piece=PIECE):
    """(main NLL sum, MTP NLL sum over the depths), with the trunk run once and one dropout mask for every head."""
    scored = targets != -100
    h = model.hidden(ids, scored) if segments is None else model.hidden(ids, scored, segments)
    head = model.head
    if hasattr(head, "shared_fold"):
        ctx, correction = head.shared_fold(), None
    else:
        ctx, correction = nullcontext(), head.dropped_correction()
    with ctx:
        main = _scored_sum(head, h[scored], targets[scored], correction, piece)
        emb = model.embedding(ids)
        mtp, state = None, h
        for k in range(1, MTP_DEPTHS + 1):
            next_emb = F.pad(emb[:, k:], (0, 0, 0, k))                 # embedding of token t+k at position t
            state = model.mtp.step(state, next_emb, segments)
            y = mtp_targets(targets, k, segments)
            keep = y != -100
            if keep.any():
                part = _scored_sum(head, state[keep], y[keep], correction, piece)
                mtp = part if mtp is None else mtp + part
    if mtp is None:
        mtp = main.new_zeros(())
    return main, mtp


def make_patched_loss(original):
    def scored_ntp_loss(model, ids, targets, segments=None, chunk=0):
        if not model.training or getattr(model, "mtp", None) is None:
            return original(model, ids, targets, segments, chunk)
        main, mtp = mtp_and_main_loss(model, ids, targets, segments)
        model.last_mtp_loss = mtp.detach()
        return main + MTP_WEIGHT / MTP_DEPTHS * mtp

    return scored_ntp_loss
