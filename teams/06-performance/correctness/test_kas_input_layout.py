"""KASInput layout="d_width" (TSAI 10 Dec 16:24, KASInput lookup rebuild), on CPU: items 1, 2 and 4 of the decision.

1 Same result: output and gradients of layout d_width equal layout width_d (forward and forward_bags; fp32 and bf16 weights; identity
  and non-identity codec; input residual on and off; the compile-time einsum path). Tolerance: fp32 rtol 1e-5 / atol 1e-6 (same sums,
  another embedding_bag row order; bit-equal is not guaranteed); bf16 weights at bf16 resolution. Equal init: bit-equal, RNG unchanged.
  The default layout is bit-identical to main's embedding_head.py (same inputs, same outputs and gradients).
2 Checkpoints: convert_input_layout both ways is bit-equal; loading the other layout's key raises, strict or not, both
  directions, also at width == D; a converted checkpoint loads and gives the same output. Optimizer state (review, 10 Dec):
  Optimizers.load_state_dict refuses a state saved with the other layout (also at width == D, where the shapes match);
  convert_optimizer_layout moves it, and resuming in the other layout matches resuming in the same one (adamw, muon, polar).
4 Readers of the input weight: forward, forward_bags (identity and einsum), the path taken (in place only for the identity codec
  outside compile; real torch.compile takes the einsums), KAS(input_layout=...) and its state_dict, the identity-cache rule, and the optimizer group table_dw lands in (Team 6 build_optimizer, Team 5's pinned V5 groups).
  (Item 3, Muon after the transpose, is commits 605badc8, 4c425043 and 6a223a23; item 5, the matched bench, waits on the final config.)
"""
import importlib.util
import io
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
    """Review, 10 Dec: table_dw must land in the same optimizer and weight-decay group as projection.weight (no name-suffix miss).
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


# ---- item 2, optimizer state (review, 10 Dec): the momentum kept in the stored shape moves with the layout -------------

def _model(layout, width=W, identity=True, residual=False, seed=11):
    rows, lens = _rows()
    torch.manual_seed(seed)
    m = torch.nn.Module()
    m.embedding = eh.KASInput(rows, lens, width, _codec(identity), input_residual=residual, layout=layout)
    m.norm = torch.nn.LayerNorm(width)
    if residual:
        with torch.no_grad():
            m.embedding.res_w2.weight.normal_(0, 0.05, generator=torch.Generator().manual_seed(3))
    return m


def _steps(m, opt, first, n):
    for s in range(first, first + n):
        g = torch.Generator().manual_seed(100 + s)
        ids = torch.randint(0, V, (4, 6), generator=g)
        target = torch.randn(4, 6, m.norm.normalized_shape[0], generator=g)
        opt.zero_grad()
        (m.norm(m.embedding(ids)) * target).sum().backward()
        opt.step()


def _saved(state_dict):
    """Through torch.save / torch.load, as a checkpoint is: an in-process state_dict() shares the live tensors (Adam's step counter)."""
    buf = io.BytesIO()
    torch.save(state_dict, buf)
    buf.seek(0)
    return torch.load(buf, weights_only=True)


def _logical(m):
    w = m.embedding.input_weight
    return w.t() if m.embedding.layout == "d_width" else w


OCFG = {"lr": 1e-2, "muon_lr": 0.02, "weight_decay": 0.1}


@pytest.mark.parametrize("name", ["adamw", "muon", "polar_muon_adamw"])
@pytest.mark.parametrize("src,dst", [("width_d", "d_width"), ("d_width", "width_d")])
def test_resume_in_the_other_layout_with_converted_model_and_optimizer_state(name, src, dst):
    """3 steps in one layout, save; then 2 more steps either in the same layout or, after convert_input_layout and
    convert_optimizer_layout, in the other one. Same weights after the transpose (fp32 rtol 1e-5 / atol 1e-6)."""
    from models.optim import build_optimizer, convert_optimizer_layout
    ocfg = dict(OCFG, name=name)
    a = _model(src, residual=True)
    opt_a = build_optimizer(a, ocfg)
    _steps(a, opt_a, 0, 3)
    sd_model, sd_opt = _saved(a.state_dict()), _saved(opt_a.state_dict())
    b = _model(dst, residual=True, seed=99)                           # another init: everything must come from the checkpoint
    b.load_state_dict(eh.convert_input_layout(sd_model, "embedding.", to=dst))
    opt_b = build_optimizer(b, ocfg)
    with pytest.raises(RuntimeError, match="convert_optimizer_layout"):
        opt_b.load_state_dict(sd_opt)                                 # unconverted: refused
    opt_b.load_state_dict(convert_optimizer_layout(sd_opt, opt_b))
    _steps(a, opt_a, 3, 2)
    _steps(b, opt_b, 3, 2)
    assert torch.allclose(_logical(a), _logical(b), rtol=1e-5, atol=1e-6)
    for (na, pa), (nb, pb) in zip(a.named_parameters(), b.named_parameters()):
        if {na, nb} & {"embedding.projection.weight", "embedding.table_dw"}:
            continue                                                  # the input weight, compared above after the transpose
        assert na == nb and torch.allclose(pa, pb, rtol=1e-5, atol=1e-6), na


@pytest.mark.parametrize("name", ["adamw", "muon", "polar_muon_adamw"])
def test_optimizer_state_refused_at_width_equal_d_where_shapes_match(name):
    """At width == D the stored momentum has the same shape in both layouts: only the recorded flag tells them apart."""
    from models.optim import build_optimizer, convert_optimizer_layout
    codec = _codec(False)                                             # D 512
    ocfg = dict(OCFG, name=name)
    a, b = _model("d_width", width=codec.D, identity=False), _model("width_d", width=codec.D, identity=False)
    opt_a, opt_b = build_optimizer(a, ocfg), build_optimizer(b, ocfg)
    _steps(a, opt_a, 0, 1)
    sd = _saved(opt_a.state_dict())
    with pytest.raises(RuntimeError, match="convert_optimizer_layout"):
        opt_b.load_state_dict(sd)
    opt_b.load_state_dict(convert_optimizer_layout(sd, opt_b))
    for (_, oa), (_, ob) in zip(opt_a.named, opt_b.named):           # the stored-shape tensors moved: each is the transpose
        pa = [p for g in oa.param_groups for p in g["params"]]
        pb = [p for g in ob.param_groups for p in g["params"]]
        if pa[0] is a.embedding.table_dw:
            for key, value in oa.state[pa[0]].items():
                moved = ob.state[pb[0]][key]
                same_shape = torch.is_tensor(value) and value.ndim == 2 and value.shape == pa[0].shape
                assert torch.equal(moved, value.t() if same_shape else value), key
    with pytest.raises(RuntimeError, match="convert_optimizer_layout"):
        opt_a.load_state_dict(_saved(opt_b.state_dict()))             # and back the other way


@pytest.mark.parametrize("name", ["adamw", "muon", "polar_muon_adamw"])
def test_default_layout_optimizer_state_is_as_on_main(name):
    """No param carries the flag: Optimizers.state_dict() has no layout record and loads as before."""
    from models.optim import LAYOUT_KEY, build_optimizer
    m = _model("width_d")
    opt = build_optimizer(m, dict(OCFG, name=name))
    _steps(m, opt, 0, 1)
    sd = _saved(opt.state_dict())
    assert LAYOUT_KEY not in sd
    opt.load_state_dict(sd)


def test_input_weight_has_the_same_parameter_position_in_both_layouts():
    """Optimizer state is matched by position: the input weight must sit at the same index in both layouts."""
    names = [[n for n, _ in _model(layout, residual=True).named_parameters()] for layout in ("width_d", "d_width")]
    assert [n.replace("projection.weight", "table_dw") for n in names[0]] == names[1]


# ---- KE2 review, 10 Dec: strict load in both directions at width == D; the einsum fallback is the path taken --------------------

@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize("src,dst", [("width_d", "d_width"), ("d_width", "width_d")])
def test_width_equal_d_refused_in_both_directions(strict, src, dst):
    rows, lens = _rows()
    codec = _codec(False)
    a = eh.KASInput(rows, lens, codec.D, codec, layout=src)
    b = eh.KASInput(rows, lens, codec.D, codec, layout=dst)
    assert a.input_weight.shape == b.input_weight.shape
    with pytest.raises(RuntimeError, match="convert_input_layout"):
        b.load_state_dict(a.state_dict(), strict=strict)
    b.load_state_dict(eh.convert_input_layout(a.state_dict(), "", to=dst), strict=strict)
    assert torch.equal(a.input_weight.t(), b.input_weight)


def test_path_taken_identity_in_place_non_identity_einsum():
    """d_width reads table_dw in place only for the identity codec outside compile (pos_major False); the non-identity codec
    takes the einsum path (pos_major True); width_d always rebuilds the table."""
    rows, lens = _rows()
    assert eh.KASInput(rows, lens, W, _codec(True), layout="d_width")._lookup()[2] is False
    assert eh.KASInput(rows, lens, W, _codec(False), layout="d_width")._lookup()[2] is True
    assert eh.KASInput(rows, lens, W, _codec(True), layout="width_d")._lookup()[2] is True


def test_torch_compile_takes_the_einsum_fallback_and_matches_eager():
    """Under real torch.compile (backend eager: dynamo traces, no codegen; the valid-row mask splits the graph, as on main)
    the identity check is False, so d_width runs
    the einsums on table_dw.t(); output and gradients equal the eager width_d module (fp32 rtol 1e-5 / atol 1e-6)."""
    a, b = _pair(True)
    seen = []
    lookup = b._lookup

    def spy():
        out = lookup()
        seen.append(out[2])
        return out
    b._lookup = spy
    ids = torch.randint(0, V, (2, 7), generator=torch.Generator().manual_seed(6))
    torch._dynamo.reset()
    yb = torch.compile(b, backend="eager")(ids)
    ya = a(ids)
    ya.sum().backward()
    yb.sum().backward()
    assert seen and all(seen)                                         # every lookup under compile was pos_major: the einsum path
    assert _close(ya, yb, torch.float32) and _close(*_grads(a, b), torch.float32)


# ---- TSAI on #1799: a hash probe for the KASInput default (forward and forward_bags, fixed seed), main vs this branch ------

def test_default_layout_hash_probe_equals_main(tmp_path):
    """head_v5/kas_input_hash_probe.py on main's embedding_head.py (class main MAIN_BEFORE) and on this branch's: the same
    sha256 for every output and parameter gradient (identity and random codec, input residual off and on), fp32 and bf16."""
    import argparse
    from head_v5 import kas_input_hash_probe as probe
    try:
        src = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{MAIN_BEFORE}:teams/06-performance/head_v5/embedding_head.py"],
                                      stderr=subprocess.DEVNULL)
    except (subprocess.CalledProcessError, FileNotFoundError):
        pytest.skip(f"no git checkout with commit {MAIN_BEFORE[:8]} to read main's embedding_head.py from")
    (tmp_path / "head_v5").mkdir()
    (tmp_path / "head_v5" / "embedding_head.py").write_bytes(src)
    hashes = {}
    for root in (tmp_path, ROOT):
        eh_mod, _ = probe.load_embedding_head(root)
        for dtype in ("float32", "bfloat16"):
            args = argparse.Namespace(V=300, width=24, tokens=64, bag_size=8, seed=0, random_codec_c=4, param_dtype=dtype)
            for identity in (True, False):
                for residual in (False, True):
                    hashes.setdefault((dtype, identity, residual), []).append(
                        probe.run_case(eh_mod, args, identity, residual, torch.device("cpu"), getattr(torch, dtype)))
    for case, (main_hashes, branch_hashes) in hashes.items():
        assert main_hashes == branch_hashes, case


# ---- review, 11 Dec: copy.deepcopy drops a plain tensor attribute, so the flag must follow the layout ------------------------

def test_flag_follows_the_layout_through_copies():
    """copy.deepcopy (module and model), framework.to64 (deepcopy, then .double()) and pickling keep table_dw flagged;
    the default layout flags nothing."""
    import copy
    import pickle
    from correctness.framework import to64
    from models.optim import logical_transpose
    m = _model("d_width")
    copies = {"deepcopy model": copy.deepcopy(m), "deepcopy module": copy.deepcopy(m.embedding),
              "to64": to64(m), "pickle": pickle.loads(pickle.dumps(m))}
    for how, c in copies.items():
        emb = c.embedding if hasattr(c, "embedding") else c
        assert logical_transpose(emb.table_dw), how
        assert emb.logical_transpose_parameters() == [emb.table_dw], how
    assert to64(m).embedding.table_dw.dtype == torch.float64
    w = _model("width_d")
    assert w.embedding.logical_transpose_parameters() == []
    assert not any(logical_transpose(p) for p in copy.deepcopy(w).parameters())


@pytest.mark.parametrize("impl", ["loop", "batched"])
@pytest.mark.parametrize("name", ["muon", "polar_muon_adamw"])
@pytest.mark.parametrize("how", ["deepcopy", "to64", "attribute dropped"])
def test_copied_d_width_model_steps_like_the_default_layout(name, how, impl):
    """Build the optimizer on a copied d_width model and step: the same logical weights as the default layout. Muon is
    bit-equal (torch.equal); polar_muon_adamw within fp32 rtol 1e-5 / atol 1e-6 (to64: fp64). 'attribute dropped' deletes the
    flag from table_dw: build_optimizer sets it again from the module's layout. Without the flag, muon's step uses the
    stored shape's max(1, rows / cols) ** 0.5 (the ratio to the logical step is sqrt(D / width) for D >= width; sqrt(2) only
    at [4096, 8192]) and polar equalizes the other axis (relative 0.34 and 0.16 here), so both cases discriminate."""
    import copy
    from correctness.framework import to64
    from models.optim import build_optimizer
    ocfg = dict(OCFG, name=name, muon_impl=impl)
    a, b = _model("width_d"), _model("d_width")
    if how == "deepcopy":
        b = copy.deepcopy(b)
    elif how == "to64":
        a, b = to64(a), to64(b)
    else:
        del b.embedding.table_dw.logical_transpose
    opt_a, opt_b = build_optimizer(a, ocfg), build_optimizer(b, ocfg)
    _steps(a, opt_a, 0, 3)
    _steps(b, opt_b, 0, 3)
    if name == "muon":
        assert torch.equal(_logical(a), _logical(b))
    else:
        assert torch.allclose(_logical(a), _logical(b), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("impl", ["loop", "foreach"])
@pytest.mark.parametrize("how", ["deepcopy", "to64", "attribute dropped"])
def test_copied_d_width_model_records_its_layout_in_the_adamw_state(how, impl):
    """AdamW is elementwise, so the layout cannot change its step; what must hold is that the optimizer of a copied d_width
    model records the layout, so its checkpoint is refused by the other layout and converted by name."""
    import copy
    from correctness.framework import to64
    from models.optim import LAYOUT_KEY, build_optimizer
    b = _model("d_width")
    b = copy.deepcopy(b) if how == "deepcopy" else to64(b) if how == "to64" else b
    if how == "attribute dropped":
        del b.embedding.table_dw.logical_transpose
    opt = build_optimizer(b, dict(OCFG, name="adamw", adamw_impl=impl))
    _steps(b, opt, 0, 1)
    record = opt.state_dict().get(LAYOUT_KEY, {})
    params = [p for _, o in opt.named for g in o.param_groups for p in g["params"]]
    assert [params[i] for idx in record.values() for i in idx] == [b.embedding.table_dw]


@pytest.mark.parametrize("width", ["4096-like", "width == D"])
def test_optimizer_state_converter_refuses_an_unknown_state_key(width):
    """convert_optimizer_layout transposes the state keys it names (STORED_SHAPE_STATE) and refuses any other 2D state key,
    also at width == D where the shapes cannot tell the layouts apart. The input weight's state is found by name."""
    from models.optim import build_optimizer, convert_optimizer_layout
    ocfg = dict(OCFG, name="muon")
    kw = {} if width == "4096-like" else dict(width=_codec(False).D, identity=False)
    a, b = _model("width_d", **kw), _model("d_width", **kw)
    opt_a, opt_b = build_optimizer(a, ocfg), build_optimizer(b, ocfg)
    _steps(a, opt_a, 0, 1)
    sd = _saved(opt_a.state_dict())
    weight = a.embedding.input_weight
    for name, o in opt_a.named:
        params = [p for g in o.param_groups for p in g["params"]]
        if any(p is weight for p in params):
            index = next(i for i, p in enumerate(params) if p is weight)
            break
    entry = sd[name]["state"][index]
    entry["some_new_moment"] = entry["buf"].clone()
    with pytest.raises(ValueError, match="unknown state key 'some_new_moment'"):
        convert_optimizer_layout(sd, opt_b)


@pytest.mark.parametrize("name", ["adamw", "muon", "polar_muon_adamw"])
def test_optimizer_state_round_trip_is_bit_equal(name):
    """width_d -> d_width -> width_d through convert_optimizer_layout: every optimizer state tensor comes back bit-equal."""
    from models.optim import build_optimizer, convert_optimizer_layout
    ocfg = dict(OCFG, name=name)
    a, b = _model("width_d", residual=True), _model("d_width", residual=True)
    opt_a, opt_b = build_optimizer(a, ocfg), build_optimizer(b, ocfg)
    _steps(a, opt_a, 0, 2)
    start = _saved(opt_a.state_dict())
    back = convert_optimizer_layout(convert_optimizer_layout(start, opt_b), opt_a)
    assert back.keys() == start.keys()
    for key, osd in start.items():
        for i, entry in osd["state"].items():
            for k, v in entry.items():
                got = back[key]["state"][i][k]
                assert (torch.equal(got, v) if torch.is_tensor(v) else got == v), (key, i, k)


def test_flag_follows_load_state_dict_assign_and_reassignment():
    """load_state_dict(..., assign=True) and table_dw = nn.Parameter(...) put a new Parameter in place: it is flagged too."""
    from models.optim import logical_transpose
    m = _model("d_width")
    sd = {k: v.clone() for k, v in m.state_dict().items()}
    m.load_state_dict(sd, assign=True)
    assert logical_transpose(m.embedding.table_dw)
    m.embedding.table_dw = torch.nn.Parameter(m.embedding.table_dw.detach().clone())
    assert logical_transpose(m.embedding.table_dw)
    w = _model("width_d")
    w.load_state_dict({k: v.clone() for k, v in w.state_dict().items()}, assign=True)
    assert not logical_transpose(w.embedding.input_weight)


@pytest.mark.parametrize("mode", ["overwrite", "swap"])
@pytest.mark.parametrize("convert", ["double", "bfloat16"])
def test_flag_follows_conversions_that_replace_the_parameter(mode, convert):
    """With torch.__future__'s overwrite or swap conversion modes, .double() and .to(bfloat16) replace the Parameter object:
    KASInput._apply flags the new one (the default mode keeps the same object, so it never needed this)."""
    from models.optim import logical_transpose
    setter = {"overwrite": torch.__future__.set_overwrite_module_params_on_conversion,
              "swap": torch.__future__.set_swap_module_params_on_conversion}[mode]
    getter = {"overwrite": torch.__future__.get_overwrite_module_params_on_conversion,
              "swap": torch.__future__.get_swap_module_params_on_conversion}[mode]
    before = getter()
    m = _model("d_width")
    setter(True)
    try:
        m = m.double() if convert == "double" else m.to(torch.bfloat16)
    finally:
        setter(before)
    assert logical_transpose(m.embedding.table_dw)
    assert m.embedding.table_dw.dtype == (torch.float64 if convert == "double" else torch.bfloat16)
