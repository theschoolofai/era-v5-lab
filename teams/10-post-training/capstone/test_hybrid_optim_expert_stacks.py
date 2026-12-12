"""Hybrid Muon on Team 5's production expert stacks (#1877): W_gate, W_up [E, d, h] and W_down [E, h, d].

Builds the real `MoEBlock` from teams/05-architecture/production/router_mtp.py (CPU, tiny config) and checks:
  * the three 3-D stacks go to Muon in their own group (expert_stack=True, weight_decay 0.0), as the production
    v5/optim/groups.py `muon_experts` does; router.gate.weight and the shared expert stay on Muon (2-D, as today);
    every other non-2D parameter stays on AdamW;
  * a step on a stack equals one 2-D Muon step per expert slice on its nn.Linear [out, in] view, and an idle slice
    (all-zero gradient, no tokens routed) gets no update and no momentum change (#875 guard, per slice);
  * the stack momentum `buf` saves and restores through HybridOptimizer.state_dict() (AGENTS rule B.2);
  * a model with only 2-D experts (the harness layout) gets the same groups and bit-identical steps as main
    3d7c3f8f (main's Muon.step is copied below as the reference);
  * lab rule 6: after one forward + backward, the only all-zero gradients are the idle expert's slices.

    python -m pytest capstone/test_hybrid_optim_expert_stacks.py -q
"""
from __future__ import annotations

import copy
import importlib.util
import io
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

HERE = Path(__file__).resolve().parent
TEAMS = HERE.parents[1]
ROUTER_MTP = TEAMS / "05-architecture" / "production" / "router_mtp.py"
sys.path[:0] = [str(HERE)]
import hybrid_optim as ho  # noqa: E402

MUON_LR = 6e-3
IDLE = 3  # the expert the router bias keeps idle


def _team5():
    spec = importlib.util.spec_from_file_location("t05_production_router_mtp", ROUTER_MTP)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # @dataclass looks its module up in sys.modules
    spec.loader.exec_module(mod)
    return mod


T5 = _team5()


def _cfg(n_expert=4, d_model=8, d_ff=6):
    return T5.R3Config(n_expert=n_expert, n_shared=1, top_k=1, bias_gamma=0.0, vocab_size=16,
                       d_model=d_model, d_ff=d_ff, seq_len=8)


class _Tiny(nn.Module):
    """The production MoEBlock plus the other non-2D kinds a model carries: a 1-D gain, a 3-D depthwise conv
    weight, a 3-D codebook, and near-miss names (a 3-D tensor whose name only ends in W_gate, a 4-D W_down)."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.moe = T5.MoEBlock(_cfg())
        self.norm = nn.Parameter(torch.ones(8))
        self.conv = nn.Conv1d(8, 8, 3, padding=1, groups=8, bias=False)
        self.G = nn.Parameter(torch.randn(2, 4, 4))
        self.moe2_W_gate = nn.Parameter(torch.randn(2, 4, 4))
        self.W_down = nn.Parameter(torch.randn(2, 2, 3, 3))
        self.emb = nn.Parameter(torch.randn(16, 8))
        with torch.no_grad():
            self.moe.router_bias[IDLE] = -50.0  # the bias picks the experts: expert IDLE gets no token

    def loss(self, seed: int) -> torch.Tensor:
        g = torch.Generator().manual_seed(seed)
        x = torch.randn(2, 6, 8, generator=g)
        valid = torch.ones(2, 6, dtype=torch.bool)
        y = self.moe(x * self.norm, valid)
        y = y + self.conv(y.transpose(1, 2)).transpose(1, 2)
        extra = self.G.sum() + self.moe2_W_gate.sum() + self.W_down.sum() + self.emb.pow(2).sum()
        return (y * torch.randn(y.shape, generator=g)).sum() + 1e-3 * extra


STACKS = ("moe.W_gate", "moe.W_up", "moe.W_down")


def _build(model, **kw):
    return ho.build_optimizer(model.named_parameters(), kind="hybrid_muon", lr=1e-3, muon_lr=MUON_LR, wd=0.1, **kw)


def _ids(params):
    return [id(p) for p in params]


@pytest.mark.parametrize("dt_gate_optim", ["shape", "adamw"])
def test_production_stacks_go_to_muon_and_every_other_non_2d_param_stays_on_adamw(dt_gate_optim):
    model = _Tiny()
    named = dict(model.named_parameters())
    marker = named["emb"]
    opt = _build(model, dt_gate_optim=dt_gate_optim, marker_param=marker, marker_lr=1e-4)
    muon, adamw = dict(opt.named)["muon"], dict(opt.named)["adamw"]
    assert [n for n, _ in opt.named] == ["muon", "adamw"]

    experts = [g for g in muon.param_groups if g.get("expert_stack")]
    assert len(experts) == 1 and _ids(experts[0]["params"]) == _ids(named[n] for n in STACKS)
    assert experts[0]["weight_decay"] == 0.0 and experts[0]["lr"] == MUON_LR
    main_groups = [g for g in muon.param_groups if not g.get("expert_stack")]
    assert len(main_groups) == 1
    two_d = ["moe.router.gate.weight", "moe.shared.0.gate.weight", "moe.shared.0.up.weight", "moe.shared.0.down.weight"]
    assert _ids(main_groups[0]["params"]) == _ids(named[n] for n in two_d)  # router gate: 2-D -> Muon, as on main

    on_adamw = {n for n, p in named.items() if any(p is q for g in adamw.param_groups for q in g["params"])}
    assert on_adamw == {"norm", "conv.weight", "G", "moe2_W_gate", "W_down", "emb"}
    assert _ids(adamw.param_groups[1]["params"]) == [id(marker)]  # the marker stays elementwise
    assert opt.meta["muon_expert_stacks"] == 3
    assert opt.meta["rule"] == "shape (ndim==2 -> Muon wd=0.0; non-2D -> AdamW)"  # kept; extension in rule_expert_stacks
    assert opt.meta["rule_expert_stacks"] == ho.RULE_EXPERT_STACKS
    assert opt.meta["muon_params"] == sum(named[n].numel() for n in two_d + list(STACKS))


def _ref_slice_opt(w_slice: torch.Tensor, skip_zero_grad: bool = True):
    """Team 10's own 2-D Muon path on one expert slice, in its nn.Linear [out, in] view."""
    q = nn.Parameter(w_slice.detach().t().clone())
    return q, ho.Muon([q], lr=MUON_LR, weight_decay=0.0, skip_zero_grad=skip_zero_grad, **ho.MUON_DEFAULTS)


def test_one_step_idle_slice_is_untouched_and_each_active_slice_equals_a_2d_muon_step():
    model = _Tiny()
    opt = _build(model)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    opt.zero_grad()
    model.loss(1).backward()
    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters()}
    for n in STACKS:
        assert int(torch.count_nonzero(grads[n][IDLE])) == 0, n
        assert all(int(torch.count_nonzero(grads[n][e])) > 0 for e in range(4) if e != IDLE), n
    opt.step()
    muon = dict(opt.named)["muon"]
    named = dict(model.named_parameters())
    for n in STACKS:
        p = named[n]
        buf = muon.state[p]["buf"]
        assert torch.equal(p.detach()[IDLE], before[n][IDLE]), f"{n}: the idle expert moved"
        assert int(torch.count_nonzero(buf[IDLE])) == 0, f"{n}: the idle expert's momentum changed"
        for e in range(4):
            if e == IDLE:
                continue
            assert not torch.equal(p.detach()[e], before[n][e]), f"{n}[{e}] did not move"
            q, ref = _ref_slice_opt(before[n][e])
            q.grad = grads[n][e].t().clone()
            ref.step()
            torch.testing.assert_close(p.detach()[e], q.detach().t(), rtol=0, atol=1e-7)
            torch.testing.assert_close(buf[e], ref.state[q]["buf"].t(), rtol=0, atol=0)


@pytest.mark.parametrize("skip_zero_grad", [True, False])
@pytest.mark.parametrize("shape", [(3, 5, 7), (3, 7, 5)])  # out > in and out < in: both NS sides, both scales
def test_three_steps_with_changing_idle_slices_equal_independent_2d_steps(shape, skip_zero_grad):
    torch.manual_seed(1)
    p = nn.Parameter(torch.randn(shape))
    opt = ho.build_optimizer([("blocks.0.moe.W_up", p)], muon_lr=MUON_LR, skip_zero_grad_muon=skip_zero_grad)
    refs = [_ref_slice_opt(p[e], skip_zero_grad) for e in range(shape[0])]
    idle_by_step = [{1}, {0, 2}, set()]
    g = torch.Generator().manual_seed(2)
    for idle in idle_by_step:
        grad = torch.randn(shape, generator=g)
        for e in idle:
            grad[e] = 0.0
        p.grad = grad.clone()
        opt.step()
        for e, (q, ref) in enumerate(refs):
            q.grad = grad[e].t().clone()
            ref.step()
    muon = dict(opt.named)["muon"]
    for e, (q, ref) in enumerate(refs):
        torch.testing.assert_close(p.detach()[e], q.detach().t(), rtol=0, atol=1e-7)
        torch.testing.assert_close(muon.state[p]["buf"][e], ref.state[q]["buf"].t(), rtol=0, atol=1e-7)


def test_expert_stack_momentum_saves_and_restores():
    model = _Tiny()
    opt = _build(model)
    for s in range(2):
        opt.zero_grad()
        model.loss(s).backward()
        opt.step()
    blob = io.BytesIO()
    torch.save({"model": model.state_dict(), "optim": opt.state_dict()}, blob)
    blob.seek(0)
    saved = torch.load(blob, weights_only=False)

    resumed = _Tiny()
    resumed.load_state_dict(saved["model"])
    opt2 = _build(resumed)
    opt2.load_state_dict(saved["optim"])
    m1, m2 = dict(opt.named)["muon"], dict(opt2.named)["muon"]
    n1, n2 = dict(model.named_parameters()), dict(resumed.named_parameters())
    for n in STACKS:
        b1, b2 = m1.state[n1[n]]["buf"], m2.state[n2[n]]["buf"]
        assert b1.shape == n1[n].shape and int(torch.count_nonzero(b1)) > 0
        assert torch.equal(b1, b2), n
    assert [g.get("expert_stack", False) for g in m2.param_groups] == [False, True]
    for m, o in ((model, opt), (resumed, opt2)):
        o.zero_grad()
        m.loss(7).backward()
        o.step()
    for (n, a), (_, b) in zip(model.named_parameters(), resumed.named_parameters()):
        assert torch.equal(a, b), f"{n} differs after the resumed step"


# ---- main 3d7c3f8f reference: capstone/hybrid_optim.py Muon.step, copied verbatim (2-D path) ----
class _MainMuon(torch.optim.Optimizer):
    def __init__(self, params, lr, momentum=0.95, nesterov=True, ns_steps=5, weight_decay=0.0, skip_zero_grad=True):
        super().__init__(params, dict(lr=float(lr), momentum=float(momentum), nesterov=bool(nesterov), ns_steps=int(ns_steps),
                                      weight_decay=float(weight_decay), skip_zero_grad=bool(skip_zero_grad)))

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            by_shape = {}
            skip_zero = bool(group.get("skip_zero_grad", True))
            for p in group["params"]:
                if p.grad is None:
                    continue
                if skip_zero and int(torch.count_nonzero(p.grad)) == 0:
                    continue
                state = self.state[p]
                if "buf" not in state:
                    state["buf"] = torch.zeros_like(p.grad)
                by_shape.setdefault((tuple(p.shape), p.dtype), []).append(p)
            for (shape, _), ps in by_shape.items():
                bufs = [self.state[p]["buf"] for p in ps]
                grads = [p.grad for p in ps]
                torch._foreach_lerp_(bufs, grads, 1.0 - group["momentum"])
                gs = torch._foreach_lerp(grads, bufs, group["momentum"]) if group["nesterov"] else bufs
                U = ho.zeropower_batched(torch.stack(gs), group["ns_steps"])
                if group["weight_decay"]:
                    torch._foreach_mul_(ps, 1.0 - group["lr"] * group["weight_decay"])
                alpha = -group["lr"] * (max(1.0, shape[0] / shape[1]) ** 0.5)
                torch._foreach_add_(ps, [u.to(p.dtype) for u, p in zip(U.unbind(0), ps)], alpha=alpha)


class _Harness(nn.Module):
    """The harness layout: per-expert nn.Linear (2-D) experts, a 2-D router, 1-D norms and biases."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(3)
        self.router = nn.Linear(8, 4, bias=False)
        self.experts = nn.ModuleList(nn.ModuleDict({"up": nn.Linear(8, 6), "down": nn.Linear(6, 8)}) for _ in range(4))
        self.norm = nn.Parameter(torch.ones(8))
        self.dt = nn.Module()
        self.dt.gate = nn.Parameter(torch.full((4, 8), 0.1))  # named "dt.gate": dt_gate_optim="adamw" sends it to AdamW

    def loss(self, seed):
        g = torch.Generator().manual_seed(seed)
        x = torch.randn(10, 8, generator=g) * self.norm
        choice = self.router(x).argmax(-1).clamp(max=2)  # expert 3 always idle: its grads are exact zeros
        out = torch.zeros_like(x)
        for e, ex in enumerate(self.experts):
            out = out + (choice == e).float()[:, None] * ex["down"](torch.relu(ex["up"](x)))
        return (out + x @ self.dt.gate.t() @ self.router.weight).pow(2).mean()


@pytest.mark.parametrize("dt_gate_optim", ["shape", "adamw"])
def test_a_2d_expert_model_gets_main_groups_and_bit_identical_steps(dt_gate_optim):
    a, b = _Harness(), _Harness()
    b.load_state_dict(a.state_dict())
    opt = ho.build_optimizer(a.named_parameters(), lr=1e-3, muon_lr=MUON_LR, wd=0.1, dt_gate_optim=dt_gate_optim)
    named = list(b.named_parameters())
    is_m = [p.ndim == 2 and not (dt_gate_optim == "adamw" and n.endswith(".gate")) for n, p in named]
    ref_m = _MainMuon([{"params": [p for (_, p), m in zip(named, is_m) if m], "lr": MUON_LR, "base_lr": MUON_LR}],
                      lr=MUON_LR, weight_decay=0.0, **ho.MUON_DEFAULTS)
    ref_a = torch.optim.AdamW([{"params": [p for (_, p), m in zip(named, is_m) if not m], "lr": 1e-3, "base_lr": 1e-3}],
                              lr=1e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
    muon, adamw = dict(opt.named)["muon"], dict(opt.named)["adamw"]
    for mine, ref in ((muon, ref_m), (adamw, ref_a)):
        assert [{k: v for k, v in g.items() if k != "params"} for g in mine.param_groups] == \
               [{k: v for k, v in g.items() if k != "params"} for g in ref.param_groups]
        assert [len(g["params"]) for g in mine.param_groups] == [len(g["params"]) for g in ref.param_groups]
    assert opt.meta["muon_expert_stacks"] == 0
    for s in range(3):
        for m, opts in ((a, (opt,)), (b, (ref_m, ref_a))):
            for o in opts:
                o.zero_grad()
            m.loss(s).backward()
            for o in opts:
                o.step()
    for (n, x), (_, y) in zip(a.named_parameters(), b.named_parameters()):
        assert torch.equal(x, y), n
    assert int(torch.count_nonzero(muon.state[a.experts[3]["up"].weight].get("buf", torch.zeros(1)))) == 0


def test_gradient_coverage_after_one_forward_backward_of_the_moe_block():
    """Lab rule 6: list every trainable parameter whose gradient is None or all zero, and every all-zero expert
    slice. Allowed: only the idle expert's slices (the router bias routes no token to it). No fast path is involved:
    the routing change is in the optimizer, the forward and backward are Team 5's code unchanged."""
    torch.manual_seed(0)
    block = T5.MoEBlock(_cfg())
    with torch.no_grad():
        block.router_bias[IDLE] = -50.0
    x = torch.randn(2, 6, 8, generator=torch.Generator().manual_seed(1))
    block(x, torch.ones(2, 6, dtype=torch.bool)).pow(2).sum().backward()
    none_or_zero = [n for n, p in block.named_parameters() if p.grad is None or int(torch.count_nonzero(p.grad)) == 0]
    zero_slices = [f"{n}[{e}]" for n, p in block.named_parameters() if p.ndim == 3
                   for e in range(p.shape[0]) if int(torch.count_nonzero(p.grad[e])) == 0]
    assert none_or_zero == []
    assert zero_slices == [f"W_gate[{IDLE}]", f"W_up[{IDLE}]", f"W_down[{IDLE}]"]
    assert sorted(n for n, _ in block.named_parameters()) == sorted([
        "router.gate.weight", "W_gate", "W_up", "W_down",
        "shared.0.gate.weight", "shared.0.up.weight", "shared.0.down.weight"])
