"""Unit tests for Study 40: NIAH-KV@3K task generation & scoring, ECHO common-mode metrics, and Q-Restore."""
from __future__ import annotations

import torch

from pref_s40 import (
    ARMS_40,
    build_niah_tasks,
    compute_echo_metrics,
    score_niah_reply,
)


def test_niah_tasks_and_scoring():
    tasks = build_niah_tasks(n_tasks=16, filler_lines=20, seed=40000)
    assert len(tasks) == 16
    for t in tasks:
        assert t["target_code"] in t["prompt"]
        assert len(t["distractor_codes"]) == 4
        for d in t["distractor_codes"]:
            assert d != t["target_code"] and d in t["prompt"]
    t0 = tasks[0]
    assert score_niah_reply(t0["target_code"], t0["target_code"], t0["distractor_codes"])["exact_strict"] == 1
    # Hedge naming both target and distractor MUST fail strict exact match!
    hedge = f"Either {t0['target_code']} or {t0['distractor_codes'][0]}"
    sc_hedge = score_niah_reply(hedge, t0["target_code"], t0["distractor_codes"])
    assert sc_hedge["exact_strict"] == 0 and sc_hedge["has_distractor"] == 1
    assert score_niah_reply(t0["distractor_codes"][0], t0["target_code"], t0["distractor_codes"])["exact_strict"] == 0


def test_echo_common_mode_metric_detects_shared_offset():
    torch.manual_seed(40)
    h_base = torch.randn(4, 16, 32)
    mask = torch.ones(4, 16, dtype=torch.bool)
    w_head = torch.randn(100, 32)

    # Zero drift -> all zeros
    m0 = compute_echo_metrics(h_base, h_base, mask, w_head)
    assert m0["common_mode_norm"] == 0.0 and m0["common_mode_energy_frac"] == 0.0

    # Pure common-mode shift aligned with vocab token 7 -> energy frac == 1.0 and strong vocab_well_z!
    offset = w_head[7] / w_head[7].norm() * 2.0
    h_cm = h_base + offset[None, None, :]
    m_cm = compute_echo_metrics(h_cm, h_base, mask, w_head)
    assert abs(m_cm["common_mode_norm"] - 2.0) < 1e-4
    assert abs(m_cm["common_mode_energy_frac"] - 1.0) < 1e-4
    assert m_cm["vocab_well_z"] > 2.5

    # Pure zero-mean random noise -> small common-mode energy frac
    noise = torch.randn(4, 16, 32)
    noise = noise - noise.mean(dim=(0, 1), keepdim=True)
    m_noise = compute_echo_metrics(h_base + noise, h_base, mask, w_head)
    assert m_noise["common_mode_norm"] < 1e-4
    assert m_noise["common_mode_energy_frac"] < 1e-5
    assert len(ARMS_40) == 5
