"""Unit tests for Study 57 (batched FP32 K/S/P parity, SR invariance, fork non-interference, bootstrap)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from pion_s57 import (
    compute_ksp_directions,
    disable_tf32,
    run_step1_enum_check,
    run_step2_numerics_check,
    sr_bf16_write,
)
from study_s57 import compute_batched_ksp, run_paired_bootstrap


def test_step1_and_step2_numerics():
    e1 = run_step1_enum_check()
    assert e1["pass"] and e1["max_abs_err"] <= 1e-12
    e2 = run_step2_numerics_check()
    assert e2["pass"] and e2["svd_worst_rel"] <= 1e-8 and e2["quarter_ulp_pass"]


def test_batched_ksp_matches_scalar_fp32():
    disable_tf32()
    rng = np.random.Generator(np.random.PCG64(999))
    active_G = {
        "b0.gate": torch.from_numpy(rng.standard_normal((768, 512)).astype(np.float32)),
        "b0.up": torch.from_numpy(rng.standard_normal((768, 512)).astype(np.float32)),
        "b0.down": torch.from_numpy(rng.standard_normal((512, 768)).astype(np.float32)),
    }
    batched = compute_batched_ksp(active_G, "K", need_all_arms=True)
    for name, G in active_G.items():
        ref = compute_ksp_directions(G, compute_dtype=torch.float32)
        for arm in ("K", "S", "P"):
            rel = float(torch.linalg.vector_norm(batched[name][arm] - ref[arm]).item()) / max(
                float(torch.linalg.vector_norm(ref[arm]).item()), 1e-12
            )
            assert rel < 1e-5, f"{name} {arm} rel={rel}"
        assert abs(batched[name]["r"] - ref["r"]) < 1e-6


def test_sr_counter_independent_of_skips():
    w = torch.ones((32, 32), dtype=torch.bfloat16)
    d = torch.full((32, 32), 0.1234, dtype=torch.float32)
    out1 = sr_bf16_write(w, d, seed=5711, step=5, tensor_name="blocks.0.moe.experts.0.gate.weight")
    out2 = sr_bf16_write(w, d, seed=5711, step=5, tensor_name="blocks.0.moe.experts.0.gate.weight")
    out_other = sr_bf16_write(w, d, seed=5711, step=6, tensor_name="blocks.0.moe.experts.0.gate.weight")
    assert torch.equal(out1.view(torch.int16), out2.view(torch.int16))
    assert not torch.equal(out1.view(torch.int16), out_other.view(torch.int16))


def test_paired_bootstrap_deterministic():
    rng = np.random.Generator(np.random.PCG64(123))
    arms = {}
    for s in (5711, 5712, 5713):
        base = rng.uniform(0.2, 0.3, size=256)
        arms[f"{s}_K"] = {"final_quartet_J": base.tolist()}
        arms[f"{s}_S"] = {"final_quartet_J": (base + 0.005).tolist()}
        arms[f"{s}_P"] = {"final_quartet_J": (base + 0.020).tolist()}
    b1 = run_paired_bootstrap(arms, n_draws=2000)
    b2 = run_paired_bootstrap(arms, n_draws=2000)
    assert b1 == b2
    assert b1["P_minus_K"]["mean_pp"] > 1.9
    assert b1["P_minus_S"]["mean_pp"] > 1.4
