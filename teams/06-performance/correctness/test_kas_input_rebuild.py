"""head_v5/time_input_rebuild.py on CPU: its rebuild is the table KASInput.forward really builds, the identity-codec table
(reshape + permute of the weight) equals it with the same gradient, and the bench runs from required inputs and records them."""
import json

import pytest
import torch

from head_v5 import embedding_head as eh
from head_v5 import time_input_rebuild as tir


@pytest.fixture(params=["float32", "bfloat16"])
def module(request):
    return tir.build(V=300, width=48, dtype=getattr(torch, request.param), device="cpu", seed=0)


def test_rebuild_is_the_table_forward_builds(module, monkeypatch):
    seen = {}
    real = eh.F.embedding_bag

    def spy(indices, weight, *args, **kwargs):
        seen["lookup"] = weight.detach().clone()
        return real(indices, weight, *args, **kwargs)
    monkeypatch.setattr(eh.F, "embedding_bag", spy)
    module(torch.randint(0, 300, (2, 7)))
    with torch.no_grad():
        assert torch.equal(seen["lookup"], tir.rebuild_lookup(module))


def test_identity_table_equals_the_einsums_with_the_same_gradient(module):
    assert tir.is_identity_codec(module)
    g = torch.randn(eh.MAX_POS * 256, 48, generator=torch.Generator().manual_seed(1))
    a = tir.rebuild_lookup(module)
    a.backward(g)
    ga = module.projection.weight.grad.clone()
    module.zero_grad(set_to_none=True)
    b = tir.direct_lookup(module)
    b.backward(g)
    assert torch.equal(a, b)                       # identity matrices: the einsums only reorder the weight
    assert torch.allclose(ga, module.projection.weight.grad, rtol=0, atol=1e-6)


def test_bench_runs_and_records_the_values_used(tmp_path):
    out = tmp_path / "r.json"
    tir.main(["--device", "cpu", "--V", "200", "--width", "32", "--tokens", "16,32", "--param-dtype", "float32",
              "--iters", "2", "--warm", "1", "--seed", "0", "--out", str(out)])
    rec = json.loads(out.read_text())
    assert rec["rebuild_equals_direct"] is True
    assert rec["values_used"] == {"V": 200, "width": 32, "tokens": "16,32", "param_dtype": "float32", "iters": 2,
                                  "warm": 1, "seed": 0, "rows": "random", "codec": "onehot8192"}
    assert [r["tokens"] for r in rec["results"]] == [16, 32]
    for r in rec["results"]:
        assert all(r[f"{k}_ms"] > 0 for k in ("full", "rebuild", "direct", "inplace", "stored_t")) and 0 < r["rebuild_share"]
    assert len(rec["env"]["embedding_head_sha256"]) == 64 and rec["env"]["gpu"] is None


def test_every_size_is_required():
    with pytest.raises(SystemExit):
        tir.main(["--device", "cpu", "--V", "200", "--width", "32", "--tokens", "16", "--param-dtype", "float32",
                  "--iters", "2", "--warm", "1", "--out", "/tmp/x.json"])          # no --seed


def test_inplace_forward_matches_forward_output_and_gradient(module):
    """No table: the embedding_bag reads the weight's transpose with remapped rows; same output and weight gradient."""
    ids = torch.randint(0, 300, (3, 11), generator=torch.Generator().manual_seed(2))
    gout = torch.randn(3, 11, 48, generator=torch.Generator().manual_seed(3)).to(module.projection.weight.dtype)
    y = module(ids)
    y.backward(gout)
    g_ref = module.projection.weight.grad.clone()
    module.zero_grad(set_to_none=True)
    y2 = tir.inplace_forward(module, ids)
    y2.backward(gout)
    # fp32: the same sums, but embedding_bag on the transposed view takes another kernel path, so not bit-exact: the
    # gap is float32 rounding (measured on CPU: 4e-9 on the output, 1.2e-7 on the gradient). bf16 weights: the
    # reference output and gradient are rounded to bf16 at the end, so compare at bf16 resolution.
    fp32 = module.projection.weight.dtype == torch.float32
    assert y2.dtype == y.dtype
    assert torch.allclose(y2.float(), y.float(), rtol=1e-5 if fp32 else 1e-2, atol=1e-7 if fp32 else 1e-3)
    assert torch.allclose(module.projection.weight.grad.float(), g_ref.float(),
                          rtol=1e-5 if fp32 else 1e-2, atol=1e-6 if fp32 else 1e-3)


def test_stored_transposed_table_matches(module):
    w = module.projection.weight
    stored = torch.nn.Parameter((w.float() if w.dtype == torch.bfloat16 else w).detach().t().contiguous())
    ids = torch.randint(0, 300, (2, 9), generator=torch.Generator().manual_seed(4))
    gout = torch.randn(2, 9, 48, generator=torch.Generator().manual_seed(5)).to(w.dtype)
    y = module(ids)
    y.backward(gout)
    y2 = tir.inplace_forward(module, ids, stored)
    y2.backward(gout)
    fp32 = w.dtype == torch.float32
    assert torch.allclose(y2.float(), y.float(), rtol=1e-5 if fp32 else 1e-2, atol=1e-7 if fp32 else 1e-3)
    ref = stored.grad.t() if fp32 else stored.grad.t().to(torch.bfloat16)          # the module's grad is in its param dtype
    assert torch.allclose(ref.float(), w.grad.float(), rtol=1e-5 if fp32 else 1e-2, atol=1e-6 if fp32 else 1e-3)
