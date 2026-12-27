"""Standalone CPU unit and artifact verification tests for Study 51."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import pipeline_s51 as s51  # noqa: E402
import verify_s51  # noqa: E402


def test_arms_plan_and_causal_isolation():
    assert len(s51.ARMS_51) == 5
    assert s51.ALL_ARM_NAMES == [
        "Base_Qwen4",
        "S2_FreezeHC_1e4_to_S3_PlainRLVR_1e4",
        "S2_FreezeHC_3e5_to_S3_PlainRLVR_3e5",
        "S2_FreezeHC_3e5_to_S3_FixedHCFA2_3e5",
        "S2_FreezeHC_3e5_to_S3_NormGatedHCFA_rho0p5_3e5",
    ]
    for arm in s51.ARMS_51:
        assert arm.freeze_hc is True
    assert s51.ARMS_51[3].s3_cfa_lambda == 2.0 and s51.ARMS_51[3].s3_max_cfa_grad_ratio is None
    assert s51.ARMS_51[4].s3_cfa_lambda == 2.0 and s51.ARMS_51[4].s3_max_cfa_grad_ratio == 0.5


def test_apply_norm_gated_cfa_s51_caps_high_orthogonal_ratio_exactly():
    p = torch.nn.Parameter(torch.zeros(4, 4, dtype=torch.bfloat16))
    g_rl = torch.zeros(4, 4, dtype=torch.float32)
    g_rl[0, 0] = 1.0
    g_cfa = torch.zeros(4, 4, dtype=torch.float32)
    g_cfa[1, 1] = 24.0
    p.grad = (g_rl + g_cfa).to(torch.bfloat16)

    geom = s51.apply_norm_gated_cfa_s51({0: g_rl.clone()}, [p], max_cfa_grad_ratio=0.5)
    assert geom["norm_gated"] is True
    assert math.isclose(geom["raw_cfa_to_rl_grad_ratio"], 24.0, rel_tol=1e-2)
    assert math.isclose(geom["cfa_to_rl_grad_ratio"], 0.5, rel_tol=2e-2)
    assert math.isclose(geom["applied_cfa_scale"], 0.5 / 24.0, rel_tol=2e-2)
    assert geom["cos_total_rl"] > 0.88
    assert math.isclose(float(p.grad[0, 0].item()), 1.0, rel_tol=2e-2)
    assert math.isclose(float(p.grad[1, 1].item()), 0.5, rel_tol=2e-2)


def test_apply_norm_gated_cfa_s51_noop_when_below_rho_or_disabled():
    p = torch.nn.Parameter(torch.zeros(4, 4, dtype=torch.float32))
    g_rl = torch.zeros(4, 4)
    g_rl[0, 0] = 2.0
    g_cfa = torch.zeros(4, 4)
    g_cfa[1, 1] = 0.5
    p.grad = g_rl + g_cfa
    before = p.grad.clone()

    g1 = s51.apply_norm_gated_cfa_s51({0: g_rl.clone()}, [p], max_cfa_grad_ratio=0.5)
    assert g1["norm_gated"] is False and g1["applied_cfa_scale"] == 1.0
    assert torch.equal(p.grad, before)

    g2 = s51.apply_norm_gated_cfa_s51({0: g_rl.clone()}, [p], max_cfa_grad_ratio=None)
    assert g2["norm_gated"] is False and g2["applied_cfa_scale"] == 1.0
    assert torch.equal(p.grad, before)


def test_summarize_grad_geometry_s51():
    logs = [
        {
            "epochs": [
                {
                    "grad_geometry": {
                        "rl_grad_norm": 1.0,
                        "cfa_scaled_grad_norm": 0.5,
                        "raw_cfa_to_rl_grad_ratio": 20.0,
                        "cfa_to_rl_grad_ratio": 0.5,
                        "applied_cfa_scale": 0.025,
                        "cos_rl_cfa": 0.0,
                        "cos_total_rl": 0.894,
                        "norm_gated": True,
                    }
                },
                {
                    "grad_geometry": {
                        "rl_grad_norm": 2.0,
                        "cfa_scaled_grad_norm": 0.8,
                        "raw_cfa_to_rl_grad_ratio": 0.4,
                        "cfa_to_rl_grad_ratio": 0.4,
                        "applied_cfa_scale": 1.0,
                        "cos_rl_cfa": 0.02,
                        "cos_total_rl": 0.93,
                        "norm_gated": False,
                    }
                },
            ]
        }
    ]
    s = s51.summarize_grad_geometry_s51(logs)
    assert s is not None
    assert s["n_updates"] == 2 and s["n_norm_gated"] == 1
    assert math.isclose(s["max_raw_cfa_to_rl_grad_ratio"], 20.0)
    assert math.isclose(s["max_eff_cfa_to_rl_grad_ratio"], 0.5)


def test_verify_study51_artifacts():
    assert verify_s51.main() == 0
