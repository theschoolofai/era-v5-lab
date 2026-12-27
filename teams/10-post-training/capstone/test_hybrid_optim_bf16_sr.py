"""Tests for opt-in BF16 stochastic rounding in capstone/hybrid_optim.py and sft_g5.py."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch

CAPSTONE_DIR = Path(__file__).resolve().parent
if str(CAPSTONE_DIR) not in sys.path:
    sys.path.insert(0, str(CAPSTONE_DIR))

import hybrid_optim as ho  # noqa: E402
import sft_g5  # noqa: E402


def test_to_bf16_stochastic_unbiased_both_signs_and_special_values():
    gen = torch.Generator().manual_seed(1234)
    # Test positive and negative non-BF16-representable values across scales.
    for val in (0.02011, -0.02011, 1.337e-3, -1.337e-3, 0.37123, -0.37123):
        x = torch.full((200_000,), val, dtype=torch.float32)
        y = ho.to_bf16_stochastic(x, generator=gen)
        assert y.dtype == torch.bfloat16
        mean = y.float().mean().item()
        se = y.float().std().item() / math.sqrt(x.numel())
        assert abs(mean - val) <= 4.0 * max(se, 1e-7), f"biased for {val}: mean={mean}, se={se}"

    # Exact BF16 values (low 16 bits == 0) must stay unchanged.
    exact = torch.tensor([0.0, -0.0, 1.0, -1.0, 0.5, -0.25, 3.5], dtype=torch.bfloat16)
    out = ho.to_bf16_stochastic(exact.float(), generator=gen)
    assert torch.equal(out.view(torch.int16), exact.view(torch.int16))

    # Special values (NaN, +Inf, -Inf) preserved cleanly.
    special = torch.tensor([float("nan"), float("inf"), float("-inf")], dtype=torch.float32)
    s_out = ho.to_bf16_stochastic(special, generator=gen)
    assert torch.isnan(s_out[0])
    assert torch.isposinf(s_out[1])
    assert torch.isneginf(s_out[2])

    # Non-FP32 input raises TypeError.
    with pytest.raises(TypeError):
        ho.to_bf16_stochastic(exact)


def test_to_bf16_stochastic_deterministic_with_seed():
    x = torch.randn(64, 64, dtype=torch.float32) * 0.02
    g1 = torch.Generator().manual_seed(999)
    g2 = torch.Generator().manual_seed(999)
    assert torch.equal(ho.to_bf16_stochastic(x, g1), ho.to_bf16_stochastic(x, g2))


def test_default_off_is_bit_identical_on_bf16_and_fp32():
    for dtype in (torch.float32, torch.bfloat16):
        torch.manual_seed(7)
        w1 = torch.nn.Parameter((torch.randn(32, 32) * 0.02).to(dtype))
        w2 = torch.nn.Parameter(w1.detach().clone())
        g = (torch.randn(32, 32) * 0.1).to(dtype)

        opt1 = ho.Muon([w1], lr=2e-4, weight_decay=0.05)
        opt2 = ho.Muon([w2], lr=2e-4, weight_decay=0.05, bf16_stochastic_rounding=False)
        w1.grad = g.clone()
        w2.grad = g.clone()
        opt1.step()
        opt2.step()
        assert torch.equal(w1.detach(), w2.detach())


def test_bf16_sr_muon_rescues_low_lr_update_survival_and_cosine():
    torch.manual_seed(42)
    base_bf16 = (torch.randn(256, 256) * 0.02).to(torch.bfloat16)
    grad_bf16 = (torch.randn(256, 256) * 0.05).to(torch.bfloat16)

    w_fp32 = torch.nn.Parameter(base_bf16.float().clone())
    w_rtn = torch.nn.Parameter(base_bf16.clone())
    w_sr = torch.nn.Parameter(base_bf16.clone())

    # Scale lr to 5e-5 on [256, 256] (matches lr / sqrt(d) of production [2048, 2048] at ~1.4e-4).
    lr = 5e-5
    opt_fp32 = ho.Muon([w_fp32], lr=lr, weight_decay=0.0)
    opt_rtn = ho.Muon([w_rtn], lr=lr, weight_decay=0.0, bf16_stochastic_rounding=False)
    opt_sr = ho.Muon([w_sr], lr=lr, weight_decay=0.0, bf16_stochastic_rounding=True, sr_seed=77)

    # Single-step delta survival check
    for w, opt, g in ((w_fp32, opt_fp32, grad_bf16.float()), (w_rtn, opt_rtn, grad_bf16), (w_sr, opt_sr, grad_bf16)):
        w.grad = g.clone()
        opt.step()

    delta_ref = w_fp32.detach() - base_bf16.float()
    d2 = delta_ref.pow(2).sum().item()
    surv_rtn = ((w_rtn.detach().float() - base_bf16.float()) * delta_ref).sum().item() / d2
    surv_sr = ((w_sr.detach().float() - base_bf16.float()) * delta_ref).sum().item() / d2
    assert surv_rtn < 0.15, f"expected RTN erasure at lr=2e-4, got {surv_rtn}"
    assert 0.85 <= surv_sr <= 1.15, f"expected SR ~1.0 survival, got {surv_sr}"
    assert w_sr.dtype == torch.bfloat16
    assert opt_sr.state[w_sr]["buf"].dtype == torch.bfloat16

    # 19 more steps -> 20-step cumulative direction cosine vs FP32 master
    for _ in range(19):
        for w, opt, g in ((w_fp32, opt_fp32, grad_bf16.float()), (w_rtn, opt_rtn, grad_bf16), (w_sr, opt_sr, grad_bf16)):
            w.grad = g.clone()
            opt.step()

    d_ref20 = (w_fp32.detach() - base_bf16.float()).flatten()
    d_rtn20 = (w_rtn.detach().float() - base_bf16.float()).flatten()
    d_sr20 = (w_sr.detach().float() - base_bf16.float()).flatten()
    cos_rtn = torch.nn.functional.cosine_similarity(d_rtn20[None], d_ref20[None]).item()
    cos_sr = torch.nn.functional.cosine_similarity(d_sr20[None], d_ref20[None]).item()
    assert cos_sr > 2.5 * max(cos_rtn, 1e-6), f"expected SR cosine >> RTN cosine: sr={cos_sr}, rtn={cos_rtn}"


def test_muon_sr_state_dict_resume_exact_parity():
    torch.manual_seed(19)
    w_cont = torch.nn.Parameter((torch.randn(32, 32) * 0.02).to(torch.bfloat16))
    w_res = torch.nn.Parameter(w_cont.detach().clone())
    g1 = (torch.randn(32, 32) * 0.05).to(torch.bfloat16)
    g2 = (torch.randn(32, 32) * 0.05).to(torch.bfloat16)

    opt_cont = ho.Muon([w_cont], lr=5e-5, weight_decay=0.0, bf16_stochastic_rounding=True, sr_seed=321)
    w_cont.grad = g1.clone()
    opt_cont.step()
    w_cont.grad = g2.clone()
    opt_cont.step()

    opt_a = ho.Muon([w_res], lr=5e-5, weight_decay=0.0, bf16_stochastic_rounding=True, sr_seed=321)
    w_res.grad = g1.clone()
    opt_a.step()
    saved = opt_a.state_dict()
    assert "sr_generator_states" in saved

    opt_b = ho.Muon([w_res], lr=5e-5, weight_decay=0.0, bf16_stochastic_rounding=True, sr_seed=321)
    opt_b.load_state_dict(saved)
    w_res.grad = g2.clone()
    opt_b.step()
    assert torch.equal(w_cont.detach(), w_res.detach())


def test_build_optimizer_fail_closed_and_sft_g5_cli_wiring(tmp_path):
    w = torch.nn.Parameter((torch.randn(16, 16) * 0.02).to(torch.bfloat16))
    b = torch.nn.Parameter(torch.zeros(16, dtype=torch.float32))
    hopt = ho.build_optimizer(
        [("proj.weight", w), ("proj.bias", b)],
        kind="hybrid_muon",
        muon_lr=2e-4,
        muon_wd=0.0,
        bf16_stochastic_rounding=True,
        muon_sr_seed=11,
    )
    assert hopt.meta["bf16_stochastic_rounding"] is True
    assert hopt.meta["bf16_sr_matrices"] == 1
    w.grad = torch.randn_like(w)
    b.grad = torch.randn_like(b)
    hopt.step()
    assert w.dtype == torch.bfloat16
    assert b.dtype == torch.float32

    # Fail closed: bf16_stochastic_rounding=True with adamw must raise (both BF16 and FP32).
    w_fp32 = torch.nn.Parameter(torch.randn(16, 16, dtype=torch.float32))
    for p_test in (w, w_fp32):
        with pytest.raises(ValueError, match="requires kind='hybrid_muon'"):
            ho.build_optimizer(
                [("proj.weight", p_test), ("proj.bias", b)],
                kind="adamw",
                lr=3e-4,
                bf16_stochastic_rounding=True,
            )

    # Fail closed: bf16_stochastic_rounding=True with only FP32 Muon params must raise.
    with pytest.raises(ValueError, match="requires at least one bfloat16 Muon parameter"):
        ho.build_optimizer(
            [("proj.weight", w_fp32), ("proj.bias", b)],
            kind="hybrid_muon",
            muon_lr=2e-4,
            muon_wd=0.0,
            bf16_stochastic_rounding=True,
        )

    assert sft_g5._RESUME_DEFAULT_OMIT["bf16_stochastic_rounding"] is False
    req = [
        "--adapter-config", str(tmp_path / "adapter.json"),
        "--train", str(tmp_path / "train.jsonl"),
        "--eval", str(tmp_path / "eval.jsonl"),
        "--method", "full",
        "--out", str(tmp_path / "out"),
    ]
    ns_off = sft_g5.parse_args(req)
    ns_on_adamw = sft_g5.parse_args([*req, "--bf16-stochastic-rounding"])
    ns_on_muon = sft_g5.parse_args([*req, "--optimizer", "hybrid_muon", "--bf16-stochastic-rounding"])
    assert ns_off.bf16_stochastic_rounding is False
    assert ns_on_adamw.bf16_stochastic_rounding is True
    assert ns_on_adamw.optimizer == "adamw"
    assert ns_on_muon.bf16_stochastic_rounding is True
    assert ns_on_muon.optimizer == "hybrid_muon"

    # Fail closed in sft_g5 before loading rows or building the model when optimizer is default adamw.
    with pytest.raises(SystemExit, match="--bf16-stochastic-rounding requires --optimizer hybrid_muon"):
        sft_g5.run(ns_on_adamw)
