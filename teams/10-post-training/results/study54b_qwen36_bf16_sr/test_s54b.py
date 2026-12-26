"""CPU unit and integration tests for Study 54 Phase B (zero-memory BF16 SR on 35B DeltaNet MoE)."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
TEAM = HERE.parents[1]
for path in (HERE, TEAM / "capstone"):
    if path.is_dir() and str(path) not in sys.path:
        sys.path.insert(0, str(path))

import sr_muon_s54b as s54b
import verify_s54b as v54b
from muon_learner_s28 import MuonLearner36B


class _FakeDeltaNet(nn.Module):
    def __init__(self, d=32, k=32, v=64):
        super().__init__()
        self.key_dim = k
        self.value_dim = v
        self.in_proj_qkv = nn.Linear(d, 2 * k + v, bias=False)
        self.out_proj = nn.Linear(v, d, bias=False)


class _FakeSelfAttn(nn.Module):
    def __init__(self, d=32):
        super().__init__()
        self.q_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)


class _FakeShared(nn.Module):
    def __init__(self, d=32):
        super().__init__()
        self.gate_proj = nn.Linear(d, d, bias=False)
        self.up_proj = nn.Linear(d, d, bias=False)
        self.down_proj = nn.Linear(d, d, bias=False)


class _FakeMLP(nn.Module):
    def __init__(self, d=32):
        super().__init__()
        self.gate = nn.Linear(d, 4, bias=False)
        self.shared_expert = _FakeShared(d)
        self.experts = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(2)])


class _FakeLayer(nn.Module):
    def __init__(self, d=32, delta=True):
        super().__init__()
        if delta:
            self.linear_attn = _FakeDeltaNet(d, k=d, v=2 * d)
        else:
            self.self_attn = _FakeSelfAttn(d)
        self.mlp = _FakeMLP(d)


class _FakeQwen36(nn.Module):
    def __init__(self, d=32):
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(64, d)
        self.model.layers = nn.ModuleList([_FakeLayer(d, delta=True), _FakeLayer(d, delta=False)])
        self.lm_head = nn.Linear(d, 64, bias=False)
        self.to(torch.bfloat16)
        self.lm_head.float()


def test_to_bf16_stochastic_unbiased_and_specials():
    x = torch.full((40_000,), 1.003, dtype=torch.float32)
    gen = torch.Generator().manual_seed(5454)
    y = s54b.to_bf16_stochastic(x, generator=gen)
    assert y.dtype == torch.bfloat16
    assert abs(y.float().mean().item() - 1.003) < 5e-4

    specials = torch.tensor([0.0, -0.0, float("inf"), float("-inf"), float("nan"), 1e-40], dtype=torch.float32)
    out = s54b.to_bf16_stochastic(specials, generator=torch.Generator().manual_seed(1))
    assert torch.signbit(out[0]).item() is False and out[0].item() == 0.0
    assert torch.signbit(out[1]).item() is True and out[1].item() == 0.0
    assert torch.isposinf(out[2]).item() and torch.isneginf(out[3]).item()
    assert torch.isnan(out[4]).item() and torch.isfinite(out[5]).item()


def test_fp32_master_exact_parity_with_muon_learner_s28():
    torch.manual_seed(11)
    m1 = _FakeQwen36(32)
    m2 = _FakeQwen36(32)
    m2.load_state_dict(m1.state_dict())

    ref = MuonLearner36B(m1)
    ref.configure(muon_lr=1e-4, use_muonh=False, freeze_shared=True, partition_qkv=True, ns_steps=5)
    cand = s54b.PrecisionMuonLearner36B(m2)
    cand.configure(muon_lr=1e-4, rounding_mode="fp32_master", freeze_shared=True, partition_qkv=True, ns_steps=5)

    for step in range(3):
        torch.manual_seed(100 + step)
        for p1, p2 in zip(ref.params, cand.params, strict=True):
            g = (torch.randn_like(p1.float()) * 0.05).to(torch.bfloat16)
            p1.grad = g.clone()
            p2.grad = g.clone()
        gn1, sk1 = ref.update()
        gn2, sk2 = cand.update()
        assert abs(gn1 - gn2) < 1e-6 and sk1 == sk2

    for p1, p2 in zip(ref.params, cand.params, strict=True):
        assert torch.equal(p1, p2)
    ps = cand.precision_summary()
    assert ps["master_bytes_allocated"] > 0
    assert abs(ps["mean_delta_survival_ratio"] - 1.0) < 1e-6
    assert ps["frozen_routed_digest"]["pass"] and ps["frozen_shared_digest"]["pass"]


def test_bf16_sr_zero_masters_seeded_repro_and_survival_gap():
    torch.manual_seed(22)
    m_rtn = _FakeQwen36(64)
    m_sr1 = _FakeQwen36(64)
    m_sr2 = _FakeQwen36(64)
    m_sr1.load_state_dict(m_rtn.state_dict())
    m_sr2.load_state_dict(m_rtn.state_dict())

    # Set weights at realistic magnitude (~0.5) so lr=1e-4 on d=64 is strongly sub-ULP
    with torch.no_grad():
        for m in (m_rtn, m_sr1, m_sr2):
            for p in m.parameters():
                if p.dtype == torch.bfloat16:
                    p.mul_(5.0)

    l_rtn = s54b.PrecisionMuonLearner36B(m_rtn)
    l_sr1 = s54b.PrecisionMuonLearner36B(m_sr1)
    l_sr2 = s54b.PrecisionMuonLearner36B(m_sr2)
    l_rtn.configure(muon_lr=1e-4, rounding_mode="bf16_rtn", freeze_shared=True, partition_qkv=True)
    l_sr1.configure(muon_lr=1e-4, rounding_mode="bf16_sr", sr_seed=777, freeze_shared=True, partition_qkv=True)
    l_sr2.configure(muon_lr=1e-4, rounding_mode="bf16_sr", sr_seed=777, freeze_shared=True, partition_qkv=True)

    assert l_rtn.master_bytes_allocated == 0
    assert l_sr1.master_bytes_allocated == 0
    assert len(l_sr1.masters) == 0

    for step in range(4):
        torch.manual_seed(500 + step)
        for p_r, p_s1, p_s2 in zip(l_rtn.params, l_sr1.params, l_sr2.params, strict=True):
            g = (torch.randn_like(p_r.float()) * 0.05).to(torch.bfloat16)
            p_r.grad = g.clone()
            p_s1.grad = g.clone()
            p_s2.grad = g.clone()
        l_rtn.update()
        l_sr1.update()
        l_sr2.update()

    for p_s1, p_s2 in zip(l_sr1.params, l_sr2.params, strict=True):
        assert torch.equal(p_s1, p_s2)

    s_rtn = l_rtn.precision_summary()
    s_sr = l_sr1.precision_summary()
    assert s_rtn["mean_delta_survival_ratio"] < 0.15
    assert 0.85 <= s_sr["mean_delta_survival_ratio"] <= 1.15
    assert s_rtn["frozen_routed_digest"]["pass"] and s_sr["frozen_routed_digest"]["pass"]
    assert s_rtn["frozen_shared_digest"]["pass"] and s_sr["frozen_shared_digest"]["pass"]


def test_verify_s54b_manifest_and_hygiene_rejects_tamper(tmp_path):
    fp = "a" * 64
    run_obj = {"study": "study54b_qwen36_bf16_sr", "hardware": v54b.HARDWARE, "fingerprint": fp, "status": "DONE"}
    (tmp_path / "run.json").write_text(json.dumps(run_obj) + "\n")
    (tmp_path / "paired.json").write_text(json.dumps({"stage2_simpo": {}, "stage3_rlvr": {}}) + "\n")
    for name in v54b.ARMS:
        obj = {
            "arm": name,
            "hardware": v54b.HARDWARE,
            "fingerprint": fp,
            "seed": 5454,
            "pref_eval": {"pref_acc_mean": 0.6},
            "echo": {"common_mode_norm": 0.1},
            "kl_drift_nats": 0.01,
            "seconds": 1.0,
            "route_flips": 0,
        }
        if name in (v54b.BASE_ARM, *v54b.S3_ARMS):
            obj["code_eval"] = {"pass@1": 0.5}
        if name != v54b.BASE_ARM:
            obj["precision_summary"] = {
                "master_bytes_allocated": 1024 if "FP32Master" in name else 0,
                "frozen_routed_digest": {"pass": True},
                "frozen_shared_digest": {"pass": True},
            }
        (tmp_path / f"{name}.json").write_text(json.dumps(obj) + "\n")

    lines = [f"{v54b.sha256_file(p)}  {p.name}\n" for p in sorted(tmp_path.glob("*.json"))]
    (tmp_path / "SHA256SUMS.txt").write_text("".join(lines))

    res = v54b.verify(tmp_path)
    assert len(res["arms"]) == len(v54b.ARMS)

    # Tampering fails verification
    (tmp_path / "Base_36B.json").write_text(json.dumps({"arm": "Base_36B", "hardware": "H200"}) + "\n")
    with pytest.raises(ValueError):
        v54b.verify(tmp_path)


def test_echo_arg_order_and_pipeline_imports():
    import inspect
    import pipeline_s54b

    src = inspect.getsource(pipeline_s54b.run_study54b)
    assert "compute_echo_metrics(echo_after, echo_base, echo_mask, model.lm_head.weight)" in src
    assert "niah_res['exact_strict']" in src
    assert pipeline_s54b._prompt_key("  Hello   World ") == "hello world"
