"""Muon on a parameter stored transposed (logical_transpose = True), for the KASInput layout="d_width" table.

TSAI item 3 of the KASInput layout decision: one Muon step must give the same update after the transpose. A matrix W
[rows, cols] and its stored transpose Q = W.T with Q.logical_transpose = True get the same gradient (G and G.T); after
every step Q.T must equal W within REL_TOL of the update (bit for bit on Linux torch 2.15 CPU). Covers muon and polar_muon_adamw, loop and batched, with momentum and weight decay.
Also: without the flag the two layouts differ (the case the flag exists for), a flagged and an unflagged matrix of the
same stored shape do not share a batched stack. EXPERIMENTAL: opt-in through the flag, which only KASInput
layout="d_width" sets; with no flagged parameter the optimizers take main's path. The group routing of table_dw
against projection.weight is tested with the layout (test in the layout commit).
"""
import pytest
import torch
from torch import nn

from models.optim import Muon, MuonAdamW, logical_transpose

SHAPES = [(16, 32), (32, 16), (7, 12), (12, 7), (9, 9), (512, 1024)]
REL_TOL = 1e-5                      # relative to the update norm
IMPLS = ("loop", "batched")
STEPS = 3


def _grads(shape, steps, seed):
    generator = torch.Generator().manual_seed(seed)
    return [torch.randn(shape, generator=generator) for _ in range(steps)]


def _polar_group(params, impl, weight_decay):
    return {"params": params, "kind": "muon", "lr": 0.02, "momentum": 0.95, "beta2": 0.95, "ns_steps": 5,
            "weight_decay": weight_decay, "impl": impl}


def _make(kind, params, impl, weight_decay):
    if kind == "muon":
        return Muon(params, lr=0.02, momentum=0.95, weight_decay=weight_decay, impl=impl)
    return MuonAdamW([_polar_group(params, impl, weight_decay)])


def _run_pair(kind, shape, impl, weight_decay, flag, seed=5):
    """W [rows, cols] in the default layout and Q = W.T stored transposed; same gradients, STEPS steps each."""
    w0 = torch.randn(shape, generator=torch.Generator().manual_seed(seed + 100))
    w = nn.Parameter(w0.clone())
    q = nn.Parameter(w0.T.contiguous())
    if flag:
        q.logical_transpose = True
    opt_w, opt_q = _make(kind, [w], impl, weight_decay), _make(kind, [q], impl, weight_decay)
    for g in _grads(shape, STEPS, seed):
        w.grad, q.grad = g.clone(), g.T.contiguous()
        opt_w.step()
        opt_q.step()
    return w0, w.detach(), q.detach().T


@pytest.mark.parametrize("kind", ["muon", "polar"])
@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("weight_decay", [0.0, 0.1])
def test_transposed_storage_gives_the_same_update(kind, impl, shape, weight_decay):
    w0, w, q_logical = _run_pair(kind, shape, impl, weight_decay, flag=True)
    assert not torch.equal(w, w0)
    # Stated tolerance on the update, not bit-equality: bit-equal on Linux torch 2.15 CPU, one ulp apart on other
    # builds (Adinath, Windows torch 2.5.1). Muon's Newton-Schulz runs in bf16 on CPU, as on main.
    step, diff = (w - w0).norm(), (q_logical - w).norm()
    assert diff <= REL_TOL * step, (diff / step).item()


@pytest.mark.parametrize("kind", ["muon", "polar"])
@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("shape", [(16, 32), (32, 16)])
def test_without_the_flag_the_layouts_differ(kind, impl, shape):
    """The control: the stored shape sets max(1, rows/cols)**0.5 (and, in polar, the rows that are equalized)."""
    w0, w, q_logical = _run_pair(kind, shape, impl, 0.0, flag=False)
    step_w, step_q = (w - w0).norm().item(), (q_logical - w0).norm().item()
    assert abs(max(step_w, step_q) / min(step_w, step_q) - 2 ** 0.5) < 0.05, (step_w, step_q)


@pytest.mark.parametrize("kind", ["muon", "polar"])
def test_flagged_and_unflagged_of_one_stored_shape_do_not_share_a_stack(kind):
    """Batched buckets key on the flag: an unflagged [12, 7] next to a flagged [12, 7] updates as it does alone."""
    shape = (12, 7)
    c0 = torch.randn(shape, generator=torch.Generator().manual_seed(3))
    alone, mixed, flagged = nn.Parameter(c0.clone()), nn.Parameter(c0.clone()), nn.Parameter(c0.clone())
    flagged.logical_transpose = True
    opt_alone = _make(kind, [alone], "batched", 0.0)
    opt_mixed = _make(kind, [mixed, flagged], "batched", 0.0)
    for g in _grads(shape, STEPS, 8):
        alone.grad, mixed.grad, flagged.grad = g.clone(), g.clone(), g.clone()
        opt_alone.step()
        opt_mixed.step()
    assert torch.equal(mixed, alone)
    assert not torch.allclose(flagged, alone)


def test_flag_on_a_non_matrix_is_refused():
    p = nn.Parameter(torch.zeros(4))
    p.logical_transpose = True
    with pytest.raises(ValueError, match="2D"):
        logical_transpose(p)


def test_flag_survives_dtype_and_device_moves_of_the_module():
    m = nn.Module()
    m.table_dw = nn.Parameter(torch.zeros(6, 4))
    m.table_dw.logical_transpose = True
    m.to(torch.float64)
    assert logical_transpose(m.table_dw)

