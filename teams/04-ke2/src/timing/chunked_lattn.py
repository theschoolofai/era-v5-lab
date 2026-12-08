"""Sequence-chunked adapter for a position-wise layer-attention mix.

This prototype calls the supplied reference ``lattn_mix`` independently on
contiguous slices of the sequence. It does not implement layer attention or
change its formula. It is valid only when the reference operation does not
mix information across sequence positions.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch
from torch.utils.checkpoint import checkpoint

LayerMix = Callable[[torch.Tensor, Sequence[torch.Tensor], int, bool], torch.Tensor]


def chunked_lattn_mix(
    x: torch.Tensor,
    deltas: Sequence[torch.Tensor],
    reference_mix: LayerMix,
    chunk_size: int,
    n_heads: int = 1,
    per_slice_norm: bool = False,
    recompute: bool = True,
) -> torch.Tensor:
    """Apply a position-wise reference mix in sequence chunks.

    Args:
        x: Query tensor with shape ``[batch, sequence, width]``.
        deltas: Earlier-layer tensors, each with the same shape as ``x``.
        reference_mix: Callable with the ``lattn_mix(x, deltas, n_heads,
            per_slice_norm)`` interface. It must operate independently at each
            sequence position.
        chunk_size: Maximum sequence positions passed to one reference call.
        n_heads: Head count passed unchanged to ``reference_mix``.
        per_slice_norm: Normalization mode passed unchanged to
            ``reference_mix``.
        recompute: Checkpoint each chunk so backward recomputes its temporary
            activations. This reduces saved activations; the chunk size is what
            bounds the temporary tensors created by each reference call.

    Returns:
        The concatenated mix tensor with shape ``[batch, sequence, width]``.

    Raises:
        ValueError: If ``chunk_size`` is not positive, ``deltas`` is empty, or
            a delta shape differs from ``x``.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not deltas:
        raise ValueError("at least one delta is required")
    if x.ndim != 3:
        raise ValueError(f"x must have shape [batch, sequence, width], got {x.shape}")
    if any(delta.shape != x.shape for delta in deltas):
        raise ValueError("every delta must have the same shape as x")
    if x.shape[1] == 0:
        return x.clone()

    def mix_chunk(query: torch.Tensor, *past: torch.Tensor) -> torch.Tensor:
        return reference_mix(query, past, n_heads, per_slice_norm)

    outputs = []
    for start in range(0, x.shape[1], chunk_size):
        stop = min(start + chunk_size, x.shape[1])
        chunk_args = (x[:, start:stop], *(delta[:, start:stop] for delta in deltas))
        if recompute and torch.is_grad_enabled():
            out = checkpoint(mix_chunk, *chunk_args, use_reentrant=False)
        else:
            out = mix_chunk(*chunk_args)
        outputs.append(out)
    return torch.cat(outputs, dim=1)
