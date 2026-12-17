"""Unit tests for Study 39 zero-extra-state ExpertMuon-Compass & warmup gating."""
from __future__ import annotations

import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent
CAPSTONE = ROOT.parents[1] / "capstone"
if CAPSTONE.is_dir() and str(CAPSTONE) not in sys.path:
    sys.path.insert(0, str(CAPSTONE))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import hybrid_optim as ho  # noqa: E402
from compass_s39 import make_compass_muon_cls  # noqa: E402


def test_compass_muon_zero_extra_state_and_warmup_gate():
    torch.manual_seed(0)
    # 4 routed experts of identical shape + 1 shared expert
    e_params = [torch.nn.Parameter(torch.randn(16, 12)) for _ in range(4)]
    s_param = torch.nn.Parameter(torch.randn(16, 12))
    names = {id(p): f"blocks.0.moe.experts.{i}.w1" for i, p in enumerate(e_params)}
    names[id(s_param)] = "blocks.0.moe.shared.0.w1"

    CompassCls = make_compass_muon_cls(ho.Muon)
    opt = CompassCls(
        [{"params": e_params, "lr": 1e-3}, {"params": [s_param], "lr": 1e-4}],
        lr=1e-3, momentum=0.95, nesterov=True, ns_steps=3, weight_decay=0.1, skip_zero_grad=True,
        param_names=names, compass_start_step=2,
    )

    # Step 1: below warmup gate -> standard Muon only
    for p in [*e_params, s_param]:
        p.grad = torch.randn_like(p)
    opt.step()
    assert opt.compass_step_count == 1 and opt.compass_applied_steps == 0

    # Step 2: warmup gate open -> Compass applied to 4 routed experts, zero extra state keys!
    for p in [*e_params, s_param]:
        p.grad = torch.randn_like(p)
    opt.step()
    assert opt.compass_step_count == 2 and opt.compass_applied_steps == 1
    assert opt.last_compass_stats["n_routed_scaled"] == 4
    assert 0.5 < opt.last_compass_stats["alpha_e_mean"] <= 1.0
    for p in [*e_params, s_param]:
        assert set(opt.state[p].keys()) == {"buf"}  # ZERO extra state tensors!
