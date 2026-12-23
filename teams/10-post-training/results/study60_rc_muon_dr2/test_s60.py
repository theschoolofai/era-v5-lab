"""Unit tests for Study 60 RC-Muon + zero-master BF16_SR + verifier (CPU, <3s)."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from data_s60 import EXPECTED_CKPT_SHA256, EXPECTED_TOK_SHA256, SEEDS, SftRow, collate_sft_batch
from rc_muon_s60 import (
    Study60MuonOptimizer,
    clock_params,
    philox4x32_10_batched_u16,
    philox_key_u32_s60,
    sr_bf16_from_u16_s60,
)
from study_s60 import ALL_ARMS, compute_study60_bootstrap, write_sha256sums
from verify_s60 import verify_out_dir


def test_clock_and_d1_parity() -> None:
    for d in (0.001, 0.01, 0.1, 1.0, 2.0, 8.0, 64.0):
        a, beta, tau, bc = clock_params(d, 0.0)
        assert abs(a - (-math.expm1(d * math.log(0.95)))) < 1e-12
        assert abs(beta - (1.0 - a)) < 1e-12
        assert abs(tau - d) < 1e-12
        assert abs(bc - a) < 1e-12

    torch.manual_seed(60)
    w = (torch.randn(8, 16) * 0.25).to(torch.bfloat16)
    g = (torch.randn(8, 16) * 0.05).to(torch.bfloat16)
    mref = {"blocks.0.attn.q.weight": 50.0}
    outs = []
    for arm in ALL_ARMS:
        p = torch.nn.Parameter(w.clone())
        opt = Study60MuonOptimizer(
            [("blocks.0.attn.q.weight", p)],
            arm=arm,
            seed=6011,
            mref=mref,
            static_q={"blocks.0.attn.q.weight": 1.0},
            static_mu={"blocks.0.attn.q.weight": 1.0},
            force_d_one=True,
        )
        p.grad = g.clone()
        opt.step({"blocks.0.attn.q.weight": 50})
        outs.append((p.data.clone(), opt.m_bufs[0].clone(), list(opt.tau)))
    for o in outs[1:]:
        assert torch.equal(o[0], outs[0][0])
        assert torch.equal(o[1], outs[0][1])
        assert o[2] == outs[0][2]


def test_idle_freeze_and_sr_moments() -> None:
    torch.manual_seed(61)
    p = torch.nn.Parameter((torch.randn(8, 8) * 0.3).to(torch.bfloat16))
    opt = Study60MuonOptimizer([("blocks.0.moe.experts.0.up.weight", p)], arm="C_rc", seed=6011, mref={"blocks.0.moe.experts.0.up.weight": 10.0})
    p.grad = (torch.randn(8, 8) * 0.1).to(torch.bfloat16)
    opt.step({"blocks.0.moe.experts.0.up.weight": 10})
    w0, m0, t0, ns0, rng0 = p.data.clone(), opt.m_bufs[0].clone(), list(opt.tau), opt.ns_calls, opt.rng_draws
    p.grad = (torch.randn(8, 8) * 0.1).to(torch.bfloat16)
    opt.step({"blocks.0.moe.experts.0.up.weight": 0})
    assert torch.equal(p.data, w0) and torch.equal(opt.m_bufs[0], m0) and opt.tau == t0
    assert opt.ns_calls == ns0 and opt.rng_draws == rng0

    # Exhaustive 65,536 draw check at signed boundary
    u16 = torch.arange(65536, dtype=torch.int32)
    w_exact = float(torch.tensor(-1.0, dtype=torch.bfloat16).float().item())
    u = 0.25 * (2.0**-8)
    v = torch.full((65536,), w_exact + u, dtype=torch.float32)
    got = sr_bf16_from_u16_s60(v, u16).float().double()
    assert abs(float((got - w_exact).mean().item()) - u) < 1e-12


def test_collate_p_excludes_trailing_unused_and_verifier_synthetic() -> None:
    # Trailing unused token after last supervised label must NOT be in P!
    row = SftRow(
        row_id="r0",
        source="code",
        h_int=1,
        input_ids=(10, 11, 12, 13, 14, 15),
        loss_mask=(0, 0, 1, 1, 0, 0),  # shifted targets at input positions 1, 2 -> last S pos = 2, pos 3..4 trailing unused!
        prompt_len=2,
        n_tokens=6,
        n_trained=2,
    )
    _inp, _tgt, valid, s_mask, p_mask = collate_sft_batch([row], "cpu")
    assert valid[0].tolist() == [True, True, True, True, True]
    assert s_mask[0].tolist() == [False, True, True, False, False]
    assert p_mask[0].tolist() == [True, True, True, False, False]

    # Batched Philox determinism
    k0, k1 = philox_key_u32_s60(6011, 3)
    a = philox4x32_10_batched_u16(torch.tensor([k0]), torch.tensor([k1]), 5, 32)
    b = philox4x32_10_batched_u16(torch.tensor([k0]), torch.tensor([k1]), 5, 32)
    assert torch.equal(a, b) and int(a.min()) >= 0 and int(a.max()) <= 65535

    # Synthetic full verifier pass
    with tempfile.TemporaryDirectory() as td:
        out = Path(td)
        base_ev = {
            "eval_seconds": 0.1,
            "test_token_nll": 3.0,
            "test_total_tokens": 20,
            "drift_token_nll": 4.0,
            "drift_token_kl": 0.0,
            "drift_total_tokens": 20,
            "route_change_frac_vs_base": 0.0,
            "test_nll_sum_per_row": [15.0, 15.0, 15.0, 15.0],
            "test_tok_cnt_per_row": [5, 5, 5, 5],
            "test_source_per_row": ["code", "code", "math", "math"],
            "drift_nll_sum_per_row": [20.0, 20.0, 20.0, 20.0],
            "drift_kl_sum_per_row": [0.0, 0.0, 0.0, 0.0],
            "drift_tok_cnt_per_row": [5, 5, 5, 5],
        }
        (out / "eval_base.json").write_text(json.dumps(base_ev))
        evals = {"base": base_ev}
        fits = {}
        for sd in SEEDS:
            for arm in ALL_ARMS:
                rk = f"{sd}_{arm}"
                ev = dict(base_ev)
                ev["test_nll_sum_per_row"] = [10.0, 10.0, 10.0, 10.0]
                ev["drift_kl_sum_per_row"] = [0.5, 0.5, 0.5, 0.5]
                (out / f"eval_{rk}.json").write_text(json.dumps(ev))
                evals[rk] = ev
                ft = {
                    "seed": sd,
                    "arm": arm,
                    "completed_steps": 64,
                    "fit_seconds": 10.0,
                    "peak_allocated_gib": 2.5,
                    "frozen_ok": True,
                    "aborted_reason": None,
                    "replay_check": {"q_rel_l1": 0.0, "mu_rel_l1": 0.0, "pass": True} if arm in ("B1", "B2") else None,
                }
                (out / f"fit_{rk}.json").write_text(json.dumps(ft))
                fits[rk] = ft
        bs = compute_study60_bootstrap(evals, fits)
        code_sha = {
            fn: hashlib.sha256((HERE / fn).read_bytes()).hexdigest()
            for fn in ("data_s60.py", "rc_muon_s60.py", "study_s60.py", "verify_s60.py")
        }
        rs = {
            "study": 60,
            "status": "complete",
            "aborted_reason": None,
            "ckpt_sha256": EXPECTED_CKPT_SHA256,
            "tok_sha256": EXPECTED_TOK_SHA256,
            "code_sha256": code_sha,
            "n_fits": 24,
            "n_evals": 25,
            "bootstrap": bs,
        }
        (out / "run_summary.json").write_text(json.dumps(rs))
        write_sha256sums(out)
        res = verify_out_dir(out)
        assert res["status"] == "STUDY60_VERIFY_PASS" and res["promote"] is False

        # Verify code_sha256 mismatch is rejected.
        rs_bad = dict(rs)
        rs_bad["code_sha256"] = dict(code_sha)
        rs_bad["code_sha256"]["study_s60.py"] = "0" * 64
        (out / "run_summary.json").write_text(json.dumps(rs_bad))
        write_sha256sums(out)
        try:
            verify_out_dir(out)
            raise AssertionError("Expected code_sha256 mismatch to fail")
        except AssertionError as exc:
            assert "code_sha256 mismatch" in str(exc)
