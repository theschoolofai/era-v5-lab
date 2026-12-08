"""CPU-checkable mathematical oracle for a fused layer-attention mix.

This is an experiment aid only. It is not the production implementation and
does not contain a CUDA kernel.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import torch


def rms_norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    return (x.float() * torch.rsqrt(x.float().square().mean(dim=-1, keepdim=True) + eps)).to(x.dtype)


def reference_mix(x: torch.Tensor, deltas: Sequence[torch.Tensor], eps: float) -> torch.Tensor:
    """Match the current single-head reference operation without LayerAttention residual."""
    d = x.shape[-1]
    q = rms_norm(x, eps).float()
    keys = [rms_norm(delta, eps).float() for delta in deltas]
    scores = torch.stack([(q * key).sum(dim=-1) / math.sqrt(d) for key in keys], dim=-1)
    weights = torch.softmax(scores, dim=-1).to(deltas[0].dtype).float()
    values = torch.stack([delta.float() for delta in deltas], dim=-2)
    return (weights.unsqueeze(-1) * values).sum(dim=-2).to(deltas[0].dtype)


def _rms_norm_backward(x: torch.Tensor, grad_y: torch.Tensor, eps: float) -> torch.Tensor:
    xf, gf = x.float(), grad_y.float()
    inv = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    correction = (xf * gf).mean(dim=-1, keepdim=True)
    return (inv * gf - xf * inv.pow(3) * correction).to(x.dtype)


def manual_backward(
    x: torch.Tensor,
    deltas: Sequence[torch.Tensor],
    grad_output: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, ...]:
    """Manual gradients for reference_mix; used to validate the CUDA kernel derivation."""
    d = x.shape[-1]
    q = rms_norm(x, eps).float()
    keys = [rms_norm(delta, eps).float() for delta in deltas]
    scores = torch.stack([(q * key).sum(dim=-1) / math.sqrt(d) for key in keys], dim=-1)
    p = torch.softmax(scores, dim=-1)
    p_used = p.to(deltas[0].dtype).float()
    g = grad_output.float()

    grad_p = torch.stack([(g * delta.float()).sum(dim=-1) for delta in deltas], dim=-1)
    grad_scores = p * (grad_p - (p * grad_p).sum(dim=-1, keepdim=True))

    grad_q = sum(
        (grad_scores[..., i, None] / math.sqrt(d)) * keys[i]
        for i in range(len(deltas))
    )
    grad_x = _rms_norm_backward(x, grad_q, eps)

    grad_deltas = []
    for i, delta in enumerate(deltas):
        grad_key = grad_scores[..., i, None] / math.sqrt(d) * q
        grad_delta_from_score = _rms_norm_backward(delta, grad_key, eps)
        grad_delta_direct = p_used[..., i, None] * g
        grad_deltas.append((grad_delta_direct + grad_delta_from_score).to(delta.dtype))
    return (grad_x, *grad_deltas)


def check(dtype: torch.dtype) -> dict[str, float | str]:
    torch.manual_seed(817)
    eps = torch.finfo(torch.float32).eps
    x0 = torch.randn(2, 7, 32, dtype=dtype)
    ds0 = [torch.randn_like(x0) * 0.3 for _ in range(5)]
    upstream = torch.randn_like(x0)

    x_ref = x0.clone().requires_grad_(True)
    ds_ref = [d.clone().requires_grad_(True) for d in ds0]
    out_ref = reference_mix(x_ref, ds_ref, eps)
    grads_ref = torch.autograd.grad(out_ref, (x_ref, *ds_ref), upstream)

    grads_manual = manual_backward(x0, ds0, upstream, eps)
    out_manual = reference_mix(x0, ds0, eps)
    out_max = float((out_manual.float() - out_ref.detach().float()).abs().max())
    grad_max = max(float((a.float() - b.detach().float()).abs().max()) for a, b in zip(grads_manual, grads_ref, strict=True))
    torch.testing.assert_close(out_manual, out_ref.detach(), atol=0, rtol=0)
    torch.testing.assert_close(grads_manual[0], grads_ref[0], atol=2e-6 if dtype == torch.float32 else 2e-2,
                               rtol=2e-5 if dtype == torch.float32 else 2e-2)
    for a, b in zip(grads_manual[1:], grads_ref[1:], strict=True):
        torch.testing.assert_close(a, b, atol=2e-6 if dtype == torch.float32 else 2e-2,
                                   rtol=2e-5 if dtype == torch.float32 else 2e-2)
    return {"dtype": str(dtype), "output_max_abs": out_max, "gradient_max_abs": grad_max}


if __name__ == "__main__":
    print(check(torch.float32))
    print(check(torch.bfloat16))
