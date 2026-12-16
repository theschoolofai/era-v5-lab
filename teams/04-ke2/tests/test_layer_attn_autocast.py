"""#1959: layer attention keeps its depth scores, softmax and mix in fp32 under bf16 autocast.

The Team 5 trainer runs the model under torch.autocast(bfloat16) on CUDA. An einsum there is a matmul, which autocast
casts to bf16, so a .float() on its inputs does not keep the scores in fp32. CPU autocast casts matmuls the same way,
so these tests run on a laptop CPU. (CUDA's own rule for the softmax is not tested here: the fix keeps the softmax out
of autocast either way.)
"""

import sys
from pathlib import Path

import pytest
import torch

TEAMS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TEAMS / "04-ke2" / "src"))
sys.path.insert(0, str(TEAMS / "05-architecture" / "harness"))

from arch49m.layer_attn import DepthAttention  # noqa: E402

pytestmark = pytest.mark.no_kronecker

LAYER, WIDTH = 6, 64


def module(sharp=True):
    torch.manual_seed(0)
    da = DepthAttention(LAYER + 2, WIDTH, 1e-5)
    with torch.no_grad():
        # A trained-like query: a wide spread of scores, so most of the weight sits on one or two states.
        da.queries.normal_(0, 4.0 if sharp else 0.02)
    return da


def states(dtype=torch.float32):
    torch.manual_seed(1)
    return [torch.randn(2, 8, WIDTH).to(dtype) for _ in range(LAYER + 1)]


def reference(da, s):
    """The same arithmetic written out in fp64, with no autocast."""
    x = torch.stack(s).double()
    normed = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + da.norm.eps) * da.norm.weight.double()
    scores = torch.einsum("lbtw,w->lbt", normed, da.queries[LAYER].double()) * da.scale
    w = torch.softmax(scores, dim=0).permute(1, 2, 0)
    return w, torch.einsum("btl,lbtw->btw", w, x)


def test_control_the_reference_matches_without_autocast():
    # Control: with fp32 inputs and autocast off, the module equals the fp64 reference to fp32 precision.
    da, s = module(), states()
    w_ref, out_ref = reference(da, s)
    torch.testing.assert_close(da.weights(LAYER, s).double(), w_ref, rtol=0, atol=1e-6)
    torch.testing.assert_close(da.mix(LAYER, s).double(), out_ref, rtol=1e-5, atol=1e-5)


def test_without_autocast_fp32_is_the_arithmetic_of_before():
    # The fix must not change the recorded fp32 arms: same ops in the same order as the code before #1959.
    da, s = module(), states()
    x = torch.stack(s)
    scores = torch.einsum("lbtw,w->lbt", da.norm(x), da.queries[LAYER].to(x.dtype)) * da.scale
    w_before = torch.softmax(scores.float(), dim=0).to(x.dtype).permute(1, 2, 0)
    out_before = torch.einsum("btl,lbtw->btw", w_before, x)
    assert torch.equal(da.weights(LAYER, s), w_before)
    assert torch.equal(da.mix(LAYER, s), out_before)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_under_bf16_autocast_the_weights_stay_fp32(dtype):
    da, s = module(), states(dtype)
    w_ref, _ = reference(da, s)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        w = da.weights(LAYER, s)
    assert w.dtype == torch.float32
    torch.testing.assert_close(w.double(), w_ref, rtol=0, atol=1e-6)
    torch.testing.assert_close(w.sum(-1).double(), torch.ones(2, 8, dtype=torch.float64), rtol=0, atol=1e-6)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_under_bf16_autocast_the_mix_keeps_the_states_dtype_and_value(dtype):
    da, s = module(), states(dtype)
    _, out_ref = reference(da, s)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = da.mix(LAYER, s)
    assert out.dtype == dtype      # before #1959, fp32 states came back bf16
    tol = 1e-5 if dtype == torch.float32 else 1e-2   # a bf16 result is rounded once, at the end
    torch.testing.assert_close(out.double(), out_ref, rtol=tol, atol=tol)


def test_under_bf16_autocast_the_query_gradient_matches_fp32():
    da, s = module(), states()
    da.mix(LAYER, s).square().sum().backward()
    expected = da.queries.grad[LAYER].clone()
    da.queries.grad = None
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = da.mix(LAYER, s)
    out.float().square().sum().backward()
    torch.testing.assert_close(da.queries.grad[LAYER], expected, rtol=1e-4, atol=1e-4)
