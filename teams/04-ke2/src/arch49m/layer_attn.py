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

    def weights(self, layer: int, states: list) -> torch.Tensor:
        """[B, T, layer+1] softmax weights over states[0..layer]."""
        s = torch.stack(states[: layer + 1])                                   # [L, B, T, W]
        scores = torch.einsum("lbtw,w->lbt", self.norm(s), self.queries[layer].to(s.dtype)) * self.scale
        return torch.softmax(scores.float(), dim=0).to(s.dtype).permute(1, 2, 0)

    def mix(self, layer: int, states: list) -> torch.Tensor:
        w = self.weights(layer, states)
        return torch.einsum("btl,lbtw->btw", w, torch.stack(states[: layer + 1]))
