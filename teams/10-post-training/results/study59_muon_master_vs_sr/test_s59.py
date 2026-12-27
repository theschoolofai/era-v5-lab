"""Fast CPU unit tests for Study 59 (Philox, signed binades, Muon 4-arm invariants, synthetic verifier)."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from muon_sr_s59 import (
    Study59MuonOptimizer,
    adjacent_bf16_endpoints,
    bf16_rn,
    bf16_sr_exact,
    directional_bf16_gap,
    ns5_fp32,
    philox4x32_10_u32,
    philox_key_u32,
)
from study_s59 import atomic_write_json, compute_study59_bootstrap, write_sha256sums
from tasks_s59 import SEEDS
from verify_s59 import verify


def test_philox_and_directional_gap():
    k0, k1 = philox_key_u32(5911, "blocks.0.attn.q.weight", "-")
    u1 = philox4x32_10_u32(1024, 1, k0, k1, "cpu")
    u2 = philox4x32_10_u32(1024, 1, k0, k1, "cpu")
    u3 = philox4x32_10_u32(1024, 2, k0, k1, "cpu")
    assert torch.equal(u1, u2)
    assert not torch.equal(u1, u3)
    assert int(u1.min().item()) >= 0 and int(u1.max().item()) <= 0xFFFFFFFF

    # Directional gap at 1.0: +d sees 2^-7, -d sees 2^-8; symmetric at -1.0
    w = torch.tensor([1.0, 1.0, -1.0, -1.0], dtype=torch.bfloat16)
    d = torch.tensor([1e-4, -1e-4, -1e-4, 1e-4], dtype=torch.float32)
    h = directional_bf16_gap(w, d)
    exp = torch.tensor([2.0**-7, 2.0**-8, 2.0**-7, 2.0**-8], dtype=torch.float64)
    assert torch.allclose(h, exp, atol=0.0, rtol=0.0)


def test_ns5_and_signed_sr():
    torch.manual_seed(59)
    for sh in ((16, 8), (8, 16), (8, 8)):
        X = ns5_fp32(torch.randn(sh, dtype=torch.float32))
        assert X.shape == sh and bool(torch.isfinite(X).all())
    # Negative value strictly between -1.0 - 2^-7 and -1.0
    v = torch.tensor([-1.0 - 2.0**-9], dtype=torch.float32)
    a, b = adjacent_bf16_endpoints(v)
    assert float(a.item()) == -(1.0 + 2.0**-7) and float(b.item()) == -1.0
    # prob_b = (v - a)/(b - a) = 0.75 -> u=0.5 picks b=-1.0, u=0.9 picks a=-1-2^-7
    assert float(bf16_sr_exact(v, torch.tensor([0.5], dtype=torch.float64)).item()) == -1.0
    assert float(bf16_sr_exact(v, torch.tensor([0.9], dtype=torch.float64)).item()) == -(1.0 + 2.0**-7)


def test_verify_s59_synthetic(tmp_path: Path):
    def make_ev(nll: float, kl: float):
        return {
            "eval_seconds": 1.0,
            "test_nll_mean": nll,
            "test_nll_c_mean": nll,
            "test_nll_r_mean": nll,
            "drift_kl_mean": kl,
            "drift_nll_mean": 3.5,
            "route_change_frac_vs_base": 0.01,
            "test_nll_per_string": [nll] * 512,
            "test_nll_c_per_string": [nll] * 512,
            "test_nll_r_per_string": [nll] * 512,
            "drift_kl_per_string": [kl] * 512,
        }

    evals = {"base": make_ev(3.80, 0.0)}
    atomic_write_json(tmp_path / "eval_base.json", evals["base"])
    fits = {}
    ep_map = {"Z": (2.50, 0.02), "N": (3.10, 0.01), "RR": (2.49, 0.02), "RS": (2.45, 0.021), "SR": (2.51, 0.02), "SS": (2.48, 0.02)}
    for sd in SEEDS:
        for arm in ("Z", "N", "R", "S"):
            fobj = {
                "seed": sd,
                "arm": arm,
                "completed_steps": 80,
                "target_steps": 80,
                "fit_seconds": 50.0 if arm in ("Z", "N") else 52.0,
                "export_cast_seconds": 0.1 if arm in ("R", "S") else 0.0,
                "peak_allocated_gib": 3.0 if arm in ("Z", "N") else 3.5,
                "peak_reserved_gib": 4.0 if arm in ("Z", "N") else 4.5,
                "has_master": arm in ("R", "S"),
                "master_immutable_ok": True,
                "frozen_ok": True,
                "step1_grad_sha256": f"g_{sd}",
                "step1_weights_sha256": f"w_sr_{sd}" if arm in ("Z", "S") else f"w_rn_{sd}",
                "loss_trace": [3.5] * 80,
                "telemetry": [],
            }
            fits[f"{sd}_{arm}"] = fobj
            atomic_write_json(tmp_path / f"fit_{sd}_{arm}.json", fobj)
        for ep, (nll, kl) in ep_map.items():
            ev = make_ev(nll, kl)
            evals[f"{sd}_{ep}"] = ev
            atomic_write_json(tmp_path / f"eval_{sd}_{ep}.json", ev)

    boot = compute_study59_bootstrap(evals, fits)
    summary = {
        "study": 59,
        "status": "complete",
        "aborted_reason": None,
        "n_fits": 16,
        "n_evals": 25,
        "bootstrap": boot,
    }
    atomic_write_json(tmp_path / "run_summary.json", summary)
    write_sha256sums(tmp_path)

    res = verify(tmp_path)
    assert res["status"] == "STUDY59_VERIFY_PASS"
    assert res["promote_RS"] is True
