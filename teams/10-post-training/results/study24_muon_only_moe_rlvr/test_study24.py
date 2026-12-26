"""CPU regression tests for the public Study 24 learner and its parameter adapter."""
from __future__ import annotations

import copy
import torch
from torch import nn

from muon_learner_s24 import MuonLearner


class _TinyAttn(nn.Module):
    def __init__(self, d=16):
        super().__init__()
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)


class _TinyExpert(nn.Module):
    def __init__(self, d=16, ff=8):
        super().__init__()
        self.gate_proj = nn.Linear(d, ff, bias=False)
        self.up_proj = nn.Linear(d, ff, bias=False)
        self.down_proj = nn.Linear(ff, d, bias=False)


class _TinyMoE(nn.Module):
    def __init__(self, d=16, ff=8, n_routed=4):
        super().__init__()
        self.gate = nn.Linear(d, n_routed, bias=False)
        self.shared_expert_gate = nn.Linear(d, 1, bias=False)
        self.shared_expert = _TinyExpert(d, ff)
        self.experts = nn.ModuleList([_TinyExpert(d, ff) for _ in range(n_routed)])


class _TinyLayer(nn.Module):
    def __init__(self, d=16, ff=8):
        super().__init__()
        self.self_attn = _TinyAttn(d)
        self.mlp = _TinyMoE(d, ff)


class _TinyQwenMoE(nn.Module):
    def __init__(self, layers=2, d=16, ff=8):
        super().__init__()
        self.layers = nn.ModuleList([_TinyLayer(d, ff) for _ in range(layers)])
        self.embed_tokens = nn.Embedding(32, d)
        self.lm_head = nn.Linear(d, 32, bias=False)


def test_muon_learner_routing_with_and_without_shared_freeze():
    torch.manual_seed(0)
    m = _TinyQwenMoE(layers=2)
    learner = MuonLearner(m)

    r_with = learner.configure(muon_lr=3e-4, freeze_shared=False)
    # 2 layers * (q_proj + v_proj + gate + shared_gate + 3 shared_expert) = 14 matrices
    assert r_with["muon_matrices"] == 14
    assert r_with["adamw_matrices"] == 0 and r_with["adamw_params"] == 0
    assert r_with["shared_matrices_trainable"] == 6 and r_with["shared_matrices_frozen"] == 0
    assert r_with["routed_matrices_frozen"] == 24

    r_freeze = learner.configure(muon_lr=3e-4, freeze_shared=True)
    assert r_freeze["muon_matrices"] == 8
    assert r_freeze["shared_matrices_trainable"] == 0 and r_freeze["shared_matrices_frozen"] == 6
    assert not any(p.requires_grad for _, p in learner.shared_named)
    assert not any(p.requires_grad for _, p in learner.routed_named)
    for layer in m.layers:
        assert layer.mlp.gate.weight.requires_grad
        assert layer.mlp.shared_expert_gate.weight.requires_grad
        assert not layer.self_attn.k_proj.weight.requires_grad
        assert not layer.self_attn.o_proj.weight.requires_grad


def test_muon_30x_vs_1x_displacement_ratio_and_zero_grad_skip():
    torch.manual_seed(7)
    m1 = _TinyQwenMoE(layers=2)
    m2 = copy.deepcopy(m1)
    l1, l2 = MuonLearner(m1), MuonLearner(m2)
    l1.configure(muon_lr=1e-5, freeze_shared=False)
    l2.configure(muon_lr=3e-4, freeze_shared=False)

    g = torch.Generator().manual_seed(99)
    for idx, (p1, p2) in enumerate(zip(l1.params, l2.params, strict=True)):
        grad = torch.zeros_like(p1) if idx % 3 == 0 else torch.randn(p1.shape, generator=g)
        p1.grad = grad.clone()
        p2.grad = grad.clone()

    _, skip1 = l1.update()
    _, skip2 = l2.update()
    assert skip1 == skip2 == 5  # indices 0, 3, 6, 9, 12

    d1 = l1.displacement_and_freeze_report()
    d2 = l2.displacement_and_freeze_report()
    assert d1["frozen_routed_sha256"]["pass"] and d2["frozen_routed_sha256"]["pass"]
    assert d1["nonzero_delta_matrices"] == d2["nonzero_delta_matrices"] == 9
    ratio = d2["delta_frobenius_total"] / d1["delta_frobenius_total"]
    assert abs(ratio - 30.0) < 1e-2, f"expected 30.0x displacement ratio, got {ratio}"


def test_freeze_shared_sha256_gate_and_save_load_bit_parity(tmp_path):
    torch.manual_seed(13)
    m = _TinyQwenMoE(layers=2)
    learner = MuonLearner(m)
    learner.configure(muon_lr=3e-4, freeze_shared=True)
    gate = m.layers[0].mlp.gate.weight
    shared_gate = m.layers[0].mlp.shared_expert_gate.weight
    before = [p.detach().clone() for p in (gate, shared_gate)]
    inputs = torch.randn(4, 16)
    (m.layers[0].mlp.gate(inputs).sum() + m.layers[0].mlp.shared_expert_gate(inputs).sum()).backward()
    learner.update()
    for initial, trained in zip(before, (gate, shared_gate), strict=True):
        assert not torch.equal(initial, trained)
    diag = learner.displacement_and_freeze_report()
    assert diag["frozen_routed_sha256"]["pass"] is True
    assert diag["frozen_shared_sha256"]["pass"] is True
    assert diag["frozen_shared_sha256"]["expected_frozen"] is True

    ckpt = tmp_path / "learner.pt"
    learner.save(ckpt)
    snap_before = [p.detach().clone() for p in learner.params]
    learner.configure(muon_lr=1e-5, freeze_shared=False)
    learner.load(ckpt)
    assert learner.muon_lr == 3e-4 and learner.freeze_shared is True
    for a, b in zip(snap_before, learner.params, strict=True):
        assert torch.equal(a, b)
