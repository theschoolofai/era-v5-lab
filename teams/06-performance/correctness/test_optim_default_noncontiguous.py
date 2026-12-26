"""Default optimizer path (no logical_transpose parameter) against main's models/optim.py, with non-contiguous gradients.

The EXPERIMENTAL input layout (d_width) touches models/optim.py only for flagged parameters. This checks that nothing else
moved: unflagged 2D parameters whose gradients are transposed views (non-contiguous, as a .t() in a model can produce) step
bit-for-bit as on main, for every optimizer and implementation, in parameters and optimizer state. A contiguous copy made
for every parameter instead of only the flagged one changes the polar loop's fp32 rounding (about 2e-7) and fails here.
"""
from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
MAIN_BEFORE = "fed6faa57222457d384336973867e893d88911ef"   # class main just before the layout change
SHAPES = [(16, 32), (32, 16), (24, 24), (8, 40)]
OCFG = {"lr": 1e-2, "muon_lr": 0.02, "weight_decay": 0.1}
CASES = [("adamw", {}), ("adamw", {"adamw_impl": "foreach"}),
         ("muon", {}), ("muon", {"muon_impl": "batched"}),
         ("polar_muon_adamw", {}), ("polar_muon_adamw", {"muon_impl": "batched"})]


@pytest.fixture(scope="module")
def optim_main(tmp_path_factory):
    try:
        src = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{MAIN_BEFORE}:teams/06-performance/models/optim.py"],
                                      stderr=subprocess.DEVNULL)
    except (subprocess.CalledProcessError, FileNotFoundError):
        pytest.skip(f"no git checkout with commit {MAIN_BEFORE[:8]} to read main's models/optim.py from")
    assert b"logical_transpose" not in src
    path = tmp_path_factory.mktemp("optim_main") / "optim_main.py"
    path.write_bytes(src)
    spec = importlib.util.spec_from_file_location("optim_main", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _model():
    torch.manual_seed(7)
    m = torch.nn.Module()
    for i, shape in enumerate(SHAPES):
        m.register_parameter(f"w{i}", torch.nn.Parameter(torch.randn(shape) * 0.1))
    m.register_parameter("bias", torch.nn.Parameter(torch.zeros(SHAPES[0][1])))
    return m


def _steps(m, opt, n=3):
    for s in range(n):
        g = torch.Generator().manual_seed(500 + s)
        opt.zero_grad()
        for name, p in m.named_parameters():
            if p.dim() == 2:   # a transposed view: same values on both sides, non-contiguous memory
                p.grad = torch.randn(p.shape[::-1], generator=g).t()
                assert not p.grad.is_contiguous()
            else:
                p.grad = torch.randn(p.shape, generator=g)
        opt.step()


def _tensors(obj, prefix=""):
    if torch.is_tensor(obj):
        yield prefix, obj
    elif isinstance(obj, dict):
        for k in sorted(obj, key=str):
            yield from _tensors(obj[k], f"{prefix}/{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            yield from _tensors(v, f"{prefix}/{i}")


@pytest.mark.parametrize("name,extra", CASES, ids=[f"{n}-{'-'.join(e.values()) or 'loop'}" for n, e in CASES])
def test_default_path_equals_main_with_noncontiguous_gradients(optim_main, name, extra):
    from models import optim
    ocfg = dict(OCFG, name=name, **extra)
    a, b = _model(), _model()
    opt_main, opt_branch = optim_main.build_optimizer(a, ocfg), optim.build_optimizer(b, ocfg)
    _steps(a, opt_main)
    _steps(b, opt_branch)
    for (n, pa), (_, pb) in zip(a.named_parameters(), b.named_parameters()):
        assert torch.equal(pa, pb), n
    state_main, state_branch = dict(_tensors(opt_main.state_dict())), dict(_tensors(opt_branch.state_dict()))
    assert state_main.keys() == state_branch.keys()
    for k in state_main:
        assert torch.equal(state_main[k], state_branch[k]), k
