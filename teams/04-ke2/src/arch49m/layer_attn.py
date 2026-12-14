"""Attention across earlier layers' outputs (design task 4, arm layerattn).

Block l (l >= 1) no longer reads only the residual stream after block l-1. It reads a softmax-weighted mix of every
earlier state: the embedding output (state 0) and the stream after each earlier block (states 1..l). The weights are
content-dependent per token: score_j = <q_l, RMSNorm(state_j)> / sqrt(width), with one learned query q_l per layer
(as in attention residuals over depth). The queries start at zero, so every block first reads the plain mean of the
earlier states; the arm is therefore not equal to base at step 0, unlike the n-gram arms. ``queries`` is 2D, so Muon
trains it (the optimizer is chosen by tensor shape); the norm's gain is 1D (AdamW).
"""

from __future__ import annotations

import torch
from torch import nn


class DepthAttention(nn.Module):
    def __init__(self, n_layer: int, width: int, eps: float):
        super().__init__()
        from week2.model import RMSNorm

        self.queries = nn.Parameter(torch.zeros(n_layer, width))
        self.norm = RMSNorm(width, eps)
        self.scale = width ** -0.5

    # The scores, the softmax and the mix run in fp32 outside autocast (#1959). Under bf16 autocast an einsum is a
    # matmul that autocast casts back to bf16, so a .float() on its inputs would not keep the depth scores in fp32.
    # Same pattern as Team 5's DepthMix (week2/arch_arms.py). With fp32 inputs and autocast off nothing changes.
    def weights(self, layer: int, states: list) -> torch.Tensor:
        """[B, T, layer+1] fp32 softmax weights over states[0..layer]."""
        s = torch.stack(states[: layer + 1])                                   # [L, B, T, W]
        with torch.autocast(device_type=s.device.type, enabled=False):
            scores = torch.einsum("lbtw,w->lbt", self.norm(s.float()), self.queries[layer].float()) * self.scale
            return torch.softmax(scores, dim=0).permute(1, 2, 0)

    def mix(self, layer: int, states: list) -> torch.Tensor:
        """The weighted sum of states[0..layer], in the states' dtype."""
        s = torch.stack(states[: layer + 1])
        w = self.weights(layer, states)
        with torch.autocast(device_type=s.device.type, enabled=False):
            return torch.einsum("btl,lbtw->btw", w, s.float()).to(s.dtype)
