"""Standalone depth-attention module for the public Team 4 integration interface.

It mirrors the existing ``DepthAttention`` call surface: construct with
``(n_layer, width, eps)``, then call ``weights(layer, states)`` or
``mix(layer, states)``. State 0 is the embedding output; state ``i`` is the
residual stream after layer ``i - 1``. A layer can read only states through its
own index. This module is independent of the training model so it can be
ported into that tree without importing this lab checkout.
"""

from __future__ import annotations

import math

import torch
from torch import nn


class _RMSNorm(nn.Module):
    def __init__(self, width: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        normalized = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + self.eps)
        return normalized.to(x.dtype) * self.weight.to(x.dtype)


class DepthAttention(nn.Module):
    """Mix previous depth states using a content-dependent softmax query.

    Args:
        n_layer: Number of transformer layers.
        width: Hidden width of every state.
        eps: RMS normalization epsilon.
    """

    def __init__(self, n_layer: int, width: int, eps: float):
        super().__init__()
        if n_layer < 1 or width < 1 or eps <= 0:
            raise ValueError("n_layer and width must be positive and eps must be positive")
        self.n_layer = n_layer
        self.width = width
        self.queries = nn.Parameter(torch.zeros(n_layer, width))
        self.norm = _RMSNorm(width, eps)
        self.scale = 1.0 / math.sqrt(width)

    def weights(self, layer: int, states: list[torch.Tensor]) -> torch.Tensor:
        """Return softmax weights with shape ``[batch, sequence, layer + 1]``."""
        if layer < 0 or layer >= self.n_layer or len(states) <= layer:
            raise ValueError("layer must have a corresponding embedding/prior-state entry")
        expected = states[0].shape
        if len(expected) != 3 or expected[-1] != self.width:
            raise ValueError("states must have shape [batch, sequence, width]")
        if any(state.shape != expected or state.device != states[0].device or
               state.dtype != states[0].dtype for state in states[:layer + 1]):
            raise ValueError("all states used by a layer must share shape, device, and dtype")
        stacked = torch.stack(states[:layer + 1])
        scores = torch.einsum(
            "sbtw,w->sbt", self.norm(stacked), self.queries[layer].to(stacked.dtype)
        ) * self.scale
        return torch.softmax(scores.float(), dim=0).to(stacked.dtype).permute(1, 2, 0)

    def mix(self, layer: int, states: list[torch.Tensor]) -> torch.Tensor:
        """Return the weighted state mix with shape ``[batch, sequence, width]``."""
        weights = self.weights(layer, states)
        stacked = torch.stack(states[:layer + 1])
        return torch.einsum("bts,sbtw->btw", weights, stacked)
