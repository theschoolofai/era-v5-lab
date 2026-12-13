"""Attention across earlier layers' outputs (design task 4, arm layerattn).

Block l (l >= 1) no longer reads only the residual stream after block l-1. It reads a softmax-weighted mix of every
earlier state: the embedding output (state 0) and the stream after each earlier block (states 1..l). The weights are
content-dependent per token: score_j = <q_l, RMSNorm(state_j)> / sqrt(width), with one learned query q_l per layer
(as in attention residuals over depth). The queries start at zero, so every block first reads the plain mean of the
earlier states; the arm is therefore not equal to base at step 0, unlike the n-gram arms. ``queries`` is 2D, so Muon
trains it (the optimizer is chosen by tensor shape); the norm's gain is 1D (AdamW).

The scores, the softmax and the mix run in fp32 with autocast off, and the mix returns in the states' dtype, as
Team 5's DepthMix does (harness/week2/arch_arms.py). Under bf16 autocast an einsum runs in bf16 whatever its
inputs, so the scores and the mix were bf16, and the bf16 mix became the input of every later block (#1959).
With fp32 states and no autocast, the results and gradients are bit for bit the same as before. With bf16 states,
the mix is now computed in fp32 and returned in bf16.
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

    def _weights32(self, layer: int, s: torch.Tensor) -> torch.Tensor:
        """[B, T, layer+1] fp32 softmax weights for the stacked states s; the caller turns autocast off."""
        scores = torch.einsum("lbtw,w->lbt", self.norm(s.float()), self.queries[layer].float()) * self.scale
        return torch.softmax(scores, dim=0).permute(1, 2, 0)

    def weights(self, layer: int, states: list) -> torch.Tensor:
        """[B, T, layer+1] softmax weights over states[0..layer], in the states' dtype."""
        s = torch.stack(states[: layer + 1])                                   # [L, B, T, W]
        with torch.autocast(device_type=s.device.type, enabled=False):
            return self._weights32(layer, s).to(s.dtype)

    def mix(self, layer: int, states: list) -> torch.Tensor:
        s = torch.stack(states[: layer + 1])
        with torch.autocast(device_type=s.device.type, enabled=False):
            mixed = torch.einsum("btl,lbtw->btw", self._weights32(layer, s), s.float())
        return mixed.to(s.dtype)
