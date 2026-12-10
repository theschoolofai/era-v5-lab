"""KASInput layout="d_width" (TSAI 10 Dec 16:24, KASInput lookup rebuild), on CPU: items 1, 2 and 4 of the decision.

1 Same result: output and gradients of layout d_width equal layout width_d (forward and forward_bags; fp32 and bf16 weights; identity
  and non-identity codec; input residual on and off; the compile-time einsum path). Tolerance: fp32 rtol 1e-5 / atol 1e-6 (same sums,
  another embedding_bag row order; bit-equal is not guaranteed); bf16 weights at bf16 resolution. Equal init: bit-equal, RNG unchanged.
  The default layout is bit-identical to main's embedding_head.py (same inputs, same outputs and gradients).
2 Checkpoints: convert_input_layout both ways is bit-equal; loading the other layout's key raises, strict or not; a converted
  checkpoint loads and gives the same output.
4 Readers of the input weight: forward, forward_bags (identity and einsum), KAS(input_layout=...) and its state_dict, the
  identity-cache rule, and the optimizer group table_dw lands in (Team 6 build_optimizer, Team 5's pinned V5 groups).
  (Item 3, Muon after the transpose, comes in as Sunil's commits; item 5, the matched bench, waits on the final config.)
"""
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from head_v5 import embedding_head as eh

ROOT = Path(__file__).resolve().parents[1]
MAIN_BEFORE = "fed6faa57222457d384336973867e893d88911ef"   # class main just before the layout change
V, W = 40, 24


def _rows(seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randint(0, 256, (V, eh.MAX_POS), generator=g, dtype=torch.uint8),
            torch.randint(1, eh.MAX_POS + 1, (V,), generator=g))


def _codec(identity):
    if identity:
        return eh.KASCodec.onehot8192()
    g = torch.Generator().manual_seed(7)
    return eh.KASCodec(torch.randn(256, 16, generator=g, dtype=torch.float64),
                       torch.linalg.qr(torch.randn(eh.MAX_POS, eh.MAX_POS, generator=g, dtype=torch.float64))[0])


def _pair(identity=True, dtype=torch.float32, residual=False):
    rows, lens = _rows()
    out = []
    for layout in ("width_d", "d_width"):
        torch.manual_seed(11)
        m = eh.KASInput(rows, lens, W, _codec(identity), input_residual=residual, layout=layout).to(dtype)
        if residual:
            with torch.no_grad():
                m.res_w2.weight.normal_(0, 0.05, generator=torch.Generator().manual_seed(3))   # non-zero W2 so the residual path runs
        out.append(m)
    return out


def _grads(a, b):
    return a.projection.weight.grad, b.table_dw.grad.t()


def _close(x, y, dtype):
    fp32 = dtype == torch.float32
    return torch.allclose(x.float(), y.float(), rtol=1e-5 if fp32 else 2e-2, atol=1e-6 if fp32 else 2e-3)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("identity", [True, False])
@pytest.mark.parametrize("residual", [False, True])
def test_forward_same_output_and_gradient(dtype, identity, residual):
    a, b = _pair(identity, dtype, residual)
    assert torch.equal(b.table_dw, a.projection.weight.t())                       # same init, bit-equal
    assert b._bag_identity_codec() == identity
    ids = torch.randint(0, V, (3, 9), generator=torch.Generator().manual_seed(1))
    gout = torch.randn(3, 9, W, generator=torch.Generator().manual_seed(2)).to(dtype)
    ya, yb = a(ids), b(ids)
    ya.backward(gout)
    yb.backward(gout)
    assert ya.dtype == yb.dtype == dtype and _close(ya, yb, dtype)
    ga, gb = _grads(a, b)
    assert _close(ga, gb, dtype)
    if residual:
        assert _close(a.res_w1.weight.grad, b.res_w1.weight.grad, dtype)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("identity", [True, False])
def test_forward_bags_same_output_and_gradient(dtype, identity):
    a, b = _pair(identity, dtype)
    bags = torch.randint(0, V, (2, 5, 4), generator=torch.Generator().manual_seed(4))
    bag_len = torch.tensor([[0, 1, 3, 4, 2], [4, 4, 1, 0, 3]])
    gout = torch.randn(2, 5, W, generator=torch.Generator().manual_seed(5)).to(dtype)
    ya, yb = a.forward_bags(bags, bag_len), b.forward_bags(bags, bag_len)
    ya.backward(gout)
    yb.backward(gout)
    assert _close(ya, yb, dtype)
    assert _close(*_grads(a, b), dtype)


def test_einsum_path_of_d_width_as_under_compile():
    """Under torch.compile the identity check returns False: d_width then runs the einsums on table_dw.t(). Same result."""
    a, b = _pair(True)
    b._bag_identity_codec = lambda: False
    ids = torch.randint(0, V, (2, 7), generator=torch.Generator().manual_seed(6))
    ya, yb = a(ids), b(ids)
    (ya.sum() + 0).backward()
    yb.sum().backward()
    assert _close(ya, yb, torch.float32) and _close(*_grads(a, b), torch.float32)


def test_init_keeps_the_global_rng():
    rows, lens = _rows()
    states = []
    for layout in ("width_d", "d_width"):
        torch.manual_seed(5)
        eh.KASInput(rows, lens, W, eh.KASCodec.onehot8192(), layout=layout)
        states.append(torch.random.get_rng_state())
    assert torch.equal(*states)                       # every parameter built after the input keeps its init in both layouts


def test_default_layout_is_main_bit_for_bit(tmp_path):
    """The default (width_d) path is the code on main before this change (class main MAIN_BEFORE): same outputs and gradients, bit-equal."""
    try:
        src = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{MAIN_BEFORE}:teams/06-performance/head_v5/embedding_head.py"],
                                      stderr=subprocess.DEVNULL)
    except (subprocess.CalledProcessError, FileNotFoundError):
        pytest.skip(f"no git checkout with commit {MAIN_BEFORE[:8]} to read main's embedding_head.py from")
    assert b"table_dw" not in src
    (tmp_path / "eh_main.py").write_bytes(src)
    spec = importlib.util.spec_from_file_location("eh_main", tmp_path / "eh_main.py")
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    rows, lens = _rows()
    for dtype in (torch.float32, torch.bfloat16):
        torch.manual_seed(9)
        m_old = old.KASInput(rows, lens, W, old.KASCodec.onehot8192()).to(dtype)
        torch.manual_seed(9)
        m_new = eh.KASInput(rows, lens, W, eh.KASCodec.onehot8192()).to(dtype)
        ids = torch.randint(0, V, (4, 6), generator=torch.Generator().manual_seed(8))
        bags, bag_len = ids.reshape(2, 3, 4), torch.tensor([[1, 4, 2], [3, 0, 4]])
        for f in (lambda m: m(ids), lambda m: m.forward_bags(bags, bag_len)):
            y_old, y_new = f(m_old), f(m_new)
            g = torch.randn_like(y_old)
            y_old.backward(g)
            y_new.backward(g)
            assert torch.equal(y_old, y_new) and torch.equal(m_old.projection.weight.grad, m_new.projection.weight.grad)
            m_old.zero_grad(set_to_none=True)
            m_new.zero_grad(set_to_none=True)


def test_checkpoint_conversion_is_bit_equal_both_ways():
    a, b = _pair(True)
    sd = a.state_dict()
    to_new = eh.convert_input_layout(sd, "", to="d_width")
    assert "projection.weight" not in to_new and torch.equal(to_new["table_dw"], b.table_dw)
    assert to_new["table_dw"].is_contiguous()
    back = eh.convert_input_layout(to_new, "", to="width_d")
    assert set(back) == set(sd) and all(torch.equal(back[k], sd[k]) for k in sd)
    with pytest.raises(KeyError):
        eh.convert_input_layout(to_new, "", to="d_width")            # already that layout
    with pytest.raises(KeyError):
        eh.convert_input_layout({**sd, "table_dw": b.table_dw}, "", to="d_width")   # both layouts present
    with pytest.raises(ValueError):
        eh.convert_input_layout(sd, "", to="dw")


@pytest.mark.parametrize("strict", [True, False])
def test_the_other_layout_is_refused_by_name_never_loaded_silently(strict):
    a, b = _pair(True)
    with pytest.raises(RuntimeError, match="convert_input_layout"):
        b.load_state_dict(a.state_dict(), strict=strict)
    with pytest.raises(RuntimeError, match="convert_input_layout"):
        a.load_state_dict(b.state_dict(), strict=strict)


def test_same_shape_at_width_equal_d_is_still_refused():
    """At width == D both layouts have the same shape: only the name tells them apart."""
    rows, lens = _rows()
    codec = _codec(False)                                            # C 16 -> D 512
    a = eh.KASInput(rows, lens, codec.D, codec, layout="width_d")
    b = eh.KASInput(rows, lens, codec.D, codec, layout="d_width")
    assert a.projection.weight.shape == b.table_dw.shape
    with pytest.raises(RuntimeError, match="convert_input_layout"):
        b.load_state_dict(a.state_dict(), strict=False)


def test_kas_wrapper_layout_and_converted_checkpoint_loads():
    rows, lens = _rows()
    torch.manual_seed(13)
    old = eh.KAS(rows, lens, W)
    torch.manual_seed(13)
    new = eh.KAS(rows, lens, W, input_layout="d_width")
    assert "input.projection.weight" in old.state_dict() and "input.table_dw" in new.state_dict()
    with pytest.raises(RuntimeError, match="convert_input_layout"):
        new.load_state_dict(old.state_dict())
    new.load_state_dict(eh.convert_input_layout(old.state_dict(), "input.", to="d_width"))
    ids = torch.randint(0, V, (2, 5), generator=torch.Generator().manual_seed(12))
    assert _close(old.input(ids), new.input(ids), torch.float32)


def test_bad_layout_name():
    rows, lens = _rows()
    with pytest.raises(ValueError, match="layout"):
        eh.KASInput(rows, lens, W, eh.KASCodec.onehot8192(), layout="transposed")


def test_optimizer_hook_logical_transpose_survives_casts_and_moves():
    """table_dw.logical_transpose = True tells an optimizer the logical matrix is table_dw.t() = [width, D] (item 3 reads it)."""
    _, b = _pair(True)
    p = b.table_dw
    assert getattr(p, "logical_transpose", False) is True and p.t().shape == (W, b.D)
    b.to(torch.bfloat16)
    assert b.table_dw is p and b.table_dw.logical_transpose is True               # same Parameter object after a dtype cast
    assert dict(b.named_parameters())["table_dw"].logical_transpose is True
    a = eh.KASInput(*_rows(), W, eh.KASCodec.onehot8192())
    assert not hasattr(a.projection.weight, "logical_transpose")                  # the default layout is untouched


def _named_model(layout):
    """KASInput under the attribute name `embedding`, as in a model: names embedding.projection.weight / embedding.table_dw."""
    m = torch.nn.Module()
    m.embedding = eh.KASInput(*_rows(), W, eh.KASCodec.onehot8192(), layout=layout)
    m.norm = torch.nn.LayerNorm(W)                    # a 1D parameter and a bias next to it, so every optimizer has two kinds
    return m, m.embedding.input_weight


def _where(opts, p):
    """(optimizer name, group settings without params) for the group that holds p; exactly one."""
    found = [(name, {k: v for k, v in g.items() if k != "params"})
             for name, o in opts.named for g in o.param_groups if any(q is p for q in g["params"])]
    assert len(found) == 1, found
    return found[0]


@pytest.mark.parametrize("name", ["adamw", "muon", "polar_muon_adamw"])
def test_table_dw_gets_the_same_optimizer_group_as_projection_weight(name):
    """Raj 10 Dec: table_dw must land in the same optimizer and weight-decay group as projection.weight (no name-suffix miss).
    Team 6 build_optimizer routes by dim (and `.bias` for decay); the two layouts must give identical group settings."""
    from models.optim import build_optimizer
    ocfg = {"name": name, "lr": 3e-4, "muon_lr": 0.02, "weight_decay": 0.1}
    where = [_where(build_optimizer(m, ocfg), p) for m, p in (_named_model("width_d"), _named_model("d_width"))]
    assert where[0] == where[1]
    if name == "adamw":
        assert where[1][1]["weight_decay"] == 0.1     # the decay group, not the no-decay group


def test_table_dw_gets_the_same_group_in_team5_v5_optimizer():
    """Team 5's pinned V5 groups (teams/04-ke2/expert_growth/v5_pin/v5/optim/groups.py, read only): classify routes by name
    suffix for a few named matrices and by ndim otherwise; table_dw must fall in the same group as projection.weight."""
    path = ROOT.parent / "04-ke2/expert_growth/v5_pin/v5/optim/groups.py"
    spec = importlib.util.spec_from_file_location("v5_pin_groups", path)
    groups = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = groups                   # dataclasses look the module up by name
    try:
        spec.loader.exec_module(groups)
    finally:
        sys.modules.pop(spec.name, None)
    kinds = []
    for layout in ("width_d", "d_width"):
        m, p = _named_model(layout)
        built = groups.build_groups(m)
        groups.check_partition(m, built)
        kinds.append([(g.name, g.optimizer, g.weight_decay, g.lr_mult, g.batched)
                      for g in built.values() if any(q is p for _, q in g.params)])
    assert kinds[0] == kinds[1] == [("muon", "muon", True, 1.0, False)]
