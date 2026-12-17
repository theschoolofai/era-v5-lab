"""Standalone CPU unit and artifact verification tests for Study 50 (Qwen/Qwen4-35B-A3B)."""
from __future__ import annotations

import math
from pathlib import Path
import sys

import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent / "study28_qwen36_35b_deltanet_muon_rlvr", HERE.parent.parent / "capstone"):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import muon_learner_s50 as ml50
import pipeline_s50 as s50
import verify_s50


class _TinyQwen4StandIn(nn.Module):
    """Minimal pure-PyTorch stand-in mirroring Qwen4-35B-A3B exact parameter naming."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.embed_tokens = nn.Embedding(32, 16)
        self.model.language_model.hyper_connection_mixer = nn.Module()
        self.model.language_model.hyper_connection_mixer.input_mix_weight_down = nn.Linear(16, 4, bias=False)
        self.model.language_model.hyper_connection_mixer.input_mix_weight_up = nn.Linear(4, 16, bias=False)

        layers = nn.ModuleList()
        l0 = nn.Module()
        l0.linear_attn = nn.Module()
        l0.linear_attn.key_dim = 8
        l0.linear_attn.value_dim = 8
        l0.linear_attn.in_proj_qkv = nn.Linear(16, 24, bias=False)
        l0.linear_attn.out_proj = nn.Linear(8, 16, bias=False)
        l0.attn_hyper_connection = nn.Module()
        l0.attn_hyper_connection.block_inject_weight = nn.Linear(16, 4, bias=False)
        l0.mlp_hyper_connection = nn.Module()
        l0.mlp_hyper_connection.block_inject_weight = nn.Linear(16, 4, bias=False)
        l0.mlp = nn.Module()
        l0.mlp.gate = nn.Linear(16, 4, bias=False)
        l0.mlp.experts = nn.Module()
        l0.mlp.experts.gate_up_proj = nn.Parameter(torch.randn(4, 16, 16))
        l0.mlp.experts.down_proj = nn.Parameter(torch.randn(4, 16, 8))
        l0.mlp.shared_expert = nn.Module()
        l0.mlp.shared_expert.gate_proj = nn.Linear(16, 8, bias=False)
        l0.mlp.shared_expert.up_proj = nn.Linear(16, 8, bias=False)
        l0.mlp.shared_expert.down_proj = nn.Linear(8, 16, bias=False)
        l0.mlp.shared_expert_gate = nn.Linear(16, 1, bias=False)
        layers.append(l0)

        l1 = nn.Module()
        l1.ple = nn.Module()
        l1.ple.ple_embedding = nn.Module()
        l1.ple.ple_embedding.ngram_embedding = nn.Embedding(64, 8)
        l1.ple.key_proj = nn.Linear(8, 16, bias=False)
        l1.ple.value_proj = nn.Linear(8, 16, bias=False)
        l1.self_attn = nn.Module()
        l1.self_attn.q_proj = nn.Linear(16, 16, bias=False)
        l1.self_attn.v_proj = nn.Linear(16, 16, bias=False)
        l1.self_attn.indexer = nn.Module()
        l1.self_attn.indexer.index_qk_proj = nn.Linear(16, 8, bias=False)
        l1.attn_hyper_connection = nn.Module()
        l1.attn_hyper_connection.input_mix_weight_down = nn.Linear(16, 4, bias=False)
        l1.mlp = nn.Module()
        l1.mlp.gate = nn.Linear(16, 4, bias=False)
        l1.mlp.experts = nn.Module()
        l1.mlp.experts.gate_up_proj = nn.Parameter(torch.randn(4, 16, 16))
        l1.mlp.shared_expert = nn.Module()
        l1.mlp.shared_expert.gate_proj = nn.Linear(16, 8, bias=False)
        l1.mlp.shared_expert.up_proj = nn.Linear(16, 8, bias=False)
        l1.mlp.shared_expert.down_proj = nn.Linear(8, 16, bias=False)
        layers.append(l1)
        self.model.language_model.layers = layers
        self.lm_head = nn.Linear(16, 32, bias=False)


def test_classify_qwen4_all_families():
    m = _TinyQwen4StandIn()
    kinds = {ml50.classify_qwen4_param(n, p) for n, p in m.named_parameters()}
    for expected in ("ple_embed", "ple_proj", "hyper_connection", "indexer", "linear_attn", "self_attn", "gate", "shared", "routed", "embed_head"):
        assert expected in kinds, f"Missing family {expected}; got {kinds}"


def test_freeze_hc_and_freeze_shared_and_q_restore():
    m = _TinyQwen4StandIn()
    learner = ml50.MuonLearnerQwen4(m)

    learner.configure(muon_lr=1e-2, freeze_shared=True, freeze_hc=False, partition_qkv=True, ns_steps=1)
    assert learner.routing_summary()["hc_frozen_count"] == 0
    for p in learner.params:
        p.grad = torch.randn_like(p)
    learner.update()
    fc = learner.freeze_checks()
    assert fc["routed_unchanged"] and fc["shared_unchanged"] and fc["ple_embed_unchanged"]
    assert not fc["hc_unchanged"]
    disp = learner.displacement_by_family()
    assert disp["hyper_connection"]["delta_frob"] > 0.0
    assert disp["indexer"]["delta_frob"] > 0.0
    assert disp["ple_proj"]["delta_frob"] > 0.0

    snap0 = {k: v.clone() for k, v in learner.initial.items()}
    q_meta = s50.apply_q_restore_from_snap_s50(learner, snap0)
    assert q_meta["restored_matrices"] == 1
    assert q_meta["delta_frobenius_removed"] > 0.0

    learner.configure(muon_lr=1e-2, freeze_shared=True, freeze_hc=True, partition_qkv=True, ns_steps=1)
    assert learner.routing_summary()["hc_frozen_count"] > 0
    for p in learner.params:
        p.grad = torch.randn_like(p)
    learner.update()
    fc2 = learner.freeze_checks()
    assert fc2["routed_unchanged"] and fc2["shared_unchanged"] and fc2["ple_embed_unchanged"] and fc2["hc_unchanged"]
    assert learner.displacement_by_family()["hyper_connection"]["delta_frob"] == 0.0


def test_grad_geometry_exact_orthogonal_and_parallel():
    p1 = nn.Parameter(torch.zeros(4, 4))
    p1.grad = torch.tensor([[3.0, 4.0, 0.0, 0.0]] * 4)
    rl_cpu = {0: torch.tensor([[3.0, 0.0, 0.0, 0.0]] * 4)}
    g = s50._measure_grad_geom_s50(rl_cpu, [p1])
    assert math.isclose(g["cfa_to_rl_grad_ratio"], 4.0 / 3.0, rel_tol=1e-5)
    assert abs(g["cos_rl_cfa"]) < 1e-6
    assert math.isclose(g["cos_total_rl"], 3.0 / 5.0, rel_tol=1e-5)


def test_slice_code_eval_matched64():
    counts = [4] * 32 + [0] * 32 + [2] * 32
    sub = s50._slice_code_eval({"success_counts": counts}, 64)
    assert sub["problems"] == 64
    assert sub["samples"] == 256
    assert math.isclose(sub["pass1"], 0.5, rel_tol=1e-6)
    assert sub["solved_ge3"] == 32


def test_verify_s50_passes_all_seven_manifest_files():
    summary = verify_s50.verify_study50()
    assert summary["manifest_ok"] == 7
    assert summary["arms"]["Base_Qwen4"]["pass_cnt_96"] == 240
    assert summary["arms"]["S2_TrainHC_to_S3_PlainRLVR"]["pass_cnt_96"] == 226
    assert summary["arms"]["S2_TrainHC_to_S3_FixedHCFA2"]["pass_cnt_96"] == 240
