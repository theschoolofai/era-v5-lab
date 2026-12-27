"""Stand-in unit tests for Study 43 (arms, gradient geometry exactness, summary)."""
from __future__ import annotations

import math
import torch

import rlvr_s43 as s43


def test_arms_cover_seed8888_lowlr_and_cfa_band():
    names = [p.name for p in s43.ARMS_43]
    assert names == [
        "Base_36B_s8888",
        "Muon_RLVR_1e4_s8888",
        "Muon_RLVR_LowLR_5e5_s8888",
        "Muon_RLVR_HiddenCFA_lam2_s8888",
        "Muon_RLVR_HiddenCFA_lam1_s8888",
    ]
    assert s43.SEED == 8888 and s43.CODE_EVAL_SEED == 8888
    by_name = {p.name: p for p in s43.ARMS_43}
    assert by_name["Muon_RLVR_LowLR_5e5_s8888"].muon_lr == 5e-5
    assert by_name["Muon_RLVR_LowLR_5e5_s8888"].cfa_lambda == 0.0
    assert by_name["Muon_RLVR_HiddenCFA_lam2_s8888"].cfa_lambda == 2.0
    assert by_name["Muon_RLVR_HiddenCFA_lam1_s8888"].cfa_lambda == 1.0


def test_measure_cfa_grad_geometry_exact_orthogonal_and_opposite():
    p1 = torch.nn.Parameter(torch.zeros(4))
    p2 = torch.nn.Parameter(torch.zeros(4))
    # Orthogonal gradients: g_rl = [3, 0, 0, 0], g_cfa = [0, 4, 0, 0]
    p1.grad = torch.tensor([3.0, 0.0, 0.0, 0.0])
    p2.grad = torch.tensor([0.0, 0.0, 0.0, 0.0])
    rl_cpu = {0: p1.grad.detach().clone(), 1: p2.grad.detach().clone()}
    p1.grad = torch.tensor([3.0, 4.0, 0.0, 0.0])
    geom = s43.measure_cfa_grad_geometry(rl_cpu, [p1, p2])
    assert abs(geom["rl_grad_norm"] - 3.0) < 1e-5
    assert abs(geom["cfa_scaled_grad_norm"] - 4.0) < 1e-5
    assert abs(geom["total_grad_norm"] - 5.0) < 1e-5
    assert abs(geom["cos_rl_cfa"] - 0.0) < 1e-5
    assert abs(geom["cos_total_rl"] - 0.6) < 1e-5
    assert abs(geom["cfa_to_rl_grad_ratio"] - (4.0 / 3.0)) < 1e-4

    # Opposing gradients: g_rl = [1, 0, 0, 0], g_cfa = [-0.5, 0, 0, 0] -> cos=-1, cos_total_rl=+1
    p1.grad = torch.tensor([1.0, 0.0, 0.0, 0.0])
    rl_cpu2 = {0: p1.grad.detach().clone()}
    p1.grad = torch.tensor([0.5, 0.0, 0.0, 0.0])
    geom2 = s43.measure_cfa_grad_geometry(rl_cpu2, [p1])
    assert abs(geom2["cos_rl_cfa"] - (-1.0)) < 1e-5
    assert abs(geom2["cos_total_rl"] - 1.0) < 1e-5

    summ = s43.summarize_grad_geometry([{"epochs": [{"grad_geometry": geom}, {"grad_geometry": geom2}]}])
    assert summ is not None and summ["n_updates"] == 2
    assert math.isclose(summ["mean_cos_rl_cfa"], -0.5, abs_tol=1e-4)
