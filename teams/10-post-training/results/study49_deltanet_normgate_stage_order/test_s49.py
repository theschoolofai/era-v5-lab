"""CPU unit tests for Study 49 Norm-Gated Hidden-CFA and Stage-3 Q-Restore helpers."""
from __future__ import annotations

import math
from pathlib import Path
import sys
import types

import pytest
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import pipeline_s49 as s49  # noqa: E402


def test_apply_norm_gated_cfa_caps_exploding_ratio_exact_in_fp32():
    torch.manual_seed(0)
    p1 = torch.nn.Parameter(torch.randn(8, 8))
    p2 = torch.nn.Parameter(torch.randn(8, 8))
    params = [p1, p2]
    g_rl_1 = torch.ones_like(p1) * 0.1
    g_rl_2 = torch.zeros_like(p2)
    g_cfa_1 = torch.randn_like(p1) * 5.0  # >> 0.5 * ||g_rl||
    g_cfa_2 = torch.randn_like(p2) * 5.0
    p1.grad = (g_rl_1 + g_cfa_1).clone()
    p2.grad = (g_rl_2 + g_cfa_2).clone()
    rl_cpu = {0: g_rl_1.clone(), 1: g_rl_2.clone()}

    geom = s49.apply_norm_gated_cfa(rl_cpu, params, max_cfa_grad_ratio=0.5)
    assert geom["norm_gated"] is True
    assert geom["raw_cfa_to_rl_grad_ratio"] > 10.0
    assert geom["cfa_to_rl_grad_ratio"] == pytest.approx(0.5, rel=1e-4, abs=1e-4)
    assert 0.0 < geom["applied_cfa_scale"] < 0.1


def test_apply_norm_gated_cfa_noop_when_under_cap_or_disabled():
    p = torch.nn.Parameter(torch.randn(4, 4))
    g_rl = torch.ones_like(p) * 2.0
    g_cfa = torch.ones_like(p) * 0.2  # ratio = 0.1 <= 0.5
    p.grad = (g_rl + g_cfa).clone()
    before = p.grad.clone()
    geom = s49.apply_norm_gated_cfa({0: g_rl.clone()}, [p], max_cfa_grad_ratio=0.5)
    assert geom["norm_gated"] is False
    assert geom["applied_cfa_scale"] == 1.0
    torch.testing.assert_close(p.grad, before)

    geom_off = s49.apply_norm_gated_cfa({0: g_rl.clone()}, [p], max_cfa_grad_ratio=None)
    assert geom_off["norm_gated"] is False
    torch.testing.assert_close(p.grad, before)


def test_apply_q_restore_from_snap_restores_only_self_attn_q_proj():
    q_snap = torch.zeros(4, 4)
    k_snap = torch.zeros(4, 4)
    q_cur = torch.ones(4, 4) * 2.0
    k_cur = torch.ones(4, 4) * 3.0
    learner = types.SimpleNamespace(
        active_names=["model.layers.3.self_attn.q_proj.weight", "model.layers.3.self_attn.k_proj.weight"],
        params=[torch.nn.Parameter(q_cur.clone()), torch.nn.Parameter(k_cur.clone())],
        masters=[q_cur.clone(), k_cur.clone()],
    )
    snap = {
        "model.layers.3.self_attn.q_proj.weight": q_snap.clone(),
        "model.layers.3.self_attn.k_proj.weight": k_snap.clone(),
    }
    info = s49.apply_q_restore_from_snap(learner, snap)
    assert info["restored_matrices"] == 1
    assert info["delta_frobenius_removed"] == pytest.approx(math.sqrt(16 * 4.0), rel=1e-5)
    torch.testing.assert_close(learner.params[0].detach(), q_snap)
    torch.testing.assert_close(learner.masters[0], q_snap)
    torch.testing.assert_close(learner.params[1].detach(), k_cur)
    torch.testing.assert_close(learner.masters[1], k_cur)


def test_verify_s49_passes_all_eight_manifest_files():
    import subprocess

    proc = subprocess.run(
        [sys.executable, str(HERE / "verify_s49.py")],
        cwd=HERE,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "STUDY_49_VERIFY_PASS" in proc.stdout
