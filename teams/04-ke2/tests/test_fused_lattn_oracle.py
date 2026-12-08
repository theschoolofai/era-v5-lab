"""fp64 derivation checks and direct parity with the pinned layer-attention."""

import sys
from pathlib import Path

import pytest
import torch

from timing.fused_lattn_oracle import manual_backward, reference_mix

pytestmark = pytest.mark.no_kronecker

TEAM_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TEAM_ROOT / "kegram_gate"))
from lattn_gate import load_lattn  # noqa: E402


def _fp64_inputs():
    torch.manual_seed(817)
    x = torch.randn(1, 2, 3, dtype=torch.float64, requires_grad=True)
    deltas = [
        torch.randn_like(x, requires_grad=True) * 0.3
        for _ in range(3)
    ]
    upstream = torch.randn_like(x)
    return x, deltas, upstream


def test_manual_backward_matches_autograd_in_fp64():
    x, deltas, upstream = _fp64_inputs()
    eps = 1e-12
    output = reference_mix(x, deltas, eps)
    autograd_grads = torch.autograd.grad(output, (x, *deltas), upstream)
    manual_grads = manual_backward(x, deltas, upstream, eps)

    assert output.dtype == torch.float64
    torch.testing.assert_close(output, reference_mix(x, deltas, eps), rtol=0, atol=0)
    for actual, expected in zip(manual_grads, autograd_grads, strict=True):
        torch.testing.assert_close(actual, expected, rtol=1e-11, atol=1e-12)


def test_reference_mix_passes_fp64_gradcheck():
    x, deltas, _ = _fp64_inputs()
    eps = 1e-12
    assert torch.autograd.gradcheck(
        lambda query, *past: reference_mix(query, past, eps),
        (x, *deltas),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )


def test_fp32_oracle_matches_pinned_lattn_mix():
    pinned, _ = load_lattn(TEAM_ROOT / "kegram_gate/v5_pin")
    x, deltas, upstream = _fp64_inputs()
    x = x.float().requires_grad_(True)
    deltas = [delta.detach().float().requires_grad_(True) for delta in deltas]
    upstream = upstream.float()
    eps = torch.finfo(torch.float32).eps

    oracle_out = reference_mix(x, deltas, eps)
    pinned_out = pinned.lattn_mix(x, deltas)
    torch.testing.assert_close(pinned_out, oracle_out, rtol=2e-6, atol=2e-7)

    oracle_grads = torch.autograd.grad(
        (oracle_out * upstream).sum(), (x, *deltas), retain_graph=True
    )
    pinned_grads = torch.autograd.grad(
        (pinned_out * upstream).sum(), (x, *deltas)
    )
    for actual, expected in zip(pinned_grads, oracle_grads, strict=True):
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
