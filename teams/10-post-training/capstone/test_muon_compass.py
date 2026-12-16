"""Tests for zero-extra-state, single-pass batched opt-in ExpertMuon-Compass in hybrid_optim and sft_g5.

    python -m pytest teams/10-post-training/capstone/test_muon_compass.py -q
"""
from __future__ import annotations

import argparse
import copy
import math
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

HERE = Path(__file__).resolve().parent
TEAM10 = HERE.parent
TEAM5 = TEAM10.parent / "05-architecture"
for p in (HERE, TEAM10 / "rl-loop", TEAM10 / "sft", TEAM10 / "chat-format", TEAM5 / "harness"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import hybrid_optim as ho  # noqa: E402
import sft_g5  # noqa: E402


class _TinySwiGLU(nn.Module):
    def __init__(self, d: int, ff: int):
        super().__init__()
        self.gate = nn.Linear(d, ff, bias=False)
        self.up = nn.Linear(d, ff, bias=False)
        self.down = nn.Linear(ff, d, bias=False)


class _TinyMoE(nn.Module):
    def __init__(self, d: int, ff: int, n_routed: int = 4, n_shared: int = 1):
        super().__init__()
        self.experts = nn.ModuleList([_TinySwiGLU(d, ff) for _ in range(n_routed)])
        self.shared = nn.ModuleList([_TinySwiGLU(d, ff) for _ in range(n_shared)])


class _TinyBlock(nn.Module):
    def __init__(self, d: int, ff: int, n_routed: int = 4):
        super().__init__()
        self.attn_q = nn.Linear(d, d, bias=False)
        self.moe = _TinyMoE(d, ff, n_routed=n_routed)


class _TinyMoEModel(nn.Module):
    def __init__(self, layers: int = 2, d: int = 16, ff: int = 8, n_routed: int = 4):
        super().__init__()
        self.blocks = nn.ModuleList([_TinyBlock(d, ff, n_routed=n_routed) for _ in range(layers)])


def _assign_grads(model: nn.Module, seed: int, *, zero_routed_idx: tuple[int, ...] = ()) -> None:
    g = torch.Generator().manual_seed(seed)
    for name, p in model.named_parameters():
        if any(f".experts.{idx}." in name for idx in zero_routed_idx):
            p.grad = torch.zeros_like(p)
        else:
            p.grad = torch.randn(p.shape, generator=g, dtype=p.dtype)


def _reference_per_family_step(
    model: nn.Module,
    bufs: dict[str, torch.Tensor],
    *,
    lr: float,
    momentum: float = 0.95,
    nesterov: bool = True,
    ns_steps: int = 5,
    wd: float = 0.1,
    lr_ratio: float = 1.0,
) -> None:
    """Naive per-family reference implementation matching Study 39/41 compass_s39.py."""
    fams: dict[tuple[str, tuple[int, ...]], list[tuple[str, torch.Tensor]]] = {}
    plain: dict[tuple[int, ...], list[tuple[str, torch.Tensor]]] = {}
    for name, p in model.named_parameters():
        if p.grad is None or int(torch.count_nonzero(p.grad)) == 0:
            continue
        if name not in bufs:
            bufs[name] = torch.zeros_like(p.grad)
        fam = ho.routed_expert_family(name)
        if fam is not None:
            fams.setdefault((fam, tuple(p.shape)), []).append((name, p))
        else:
            plain.setdefault(tuple(p.shape), []).append((name, p))

    for key, items in list(fams.items()):
        if len(items) < 2:
            plain.setdefault(key[1], []).extend(items)
            del fams[key]

    with torch.no_grad():
        for shape, items in plain.items():
            bs = [bufs[n] for n, _ in items]
            gs_raw = [p.grad for _, p in items]
            torch._foreach_lerp_(bs, gs_raw, 1.0 - momentum)
            gs = torch._foreach_lerp(gs_raw, bs, momentum) if nesterov else bs
            U = ho.zeropower_batched(torch.stack(gs), ns_steps)
            ps = [p for _, p in items]
            if wd:
                torch._foreach_mul_(ps, 1.0 - lr * wd)
            alpha = -lr * math.sqrt(max(1.0, shape[0] / shape[1]))
            torch._foreach_add_(ps, [u.to(p.dtype) for u, p in zip(U.unbind(0), ps)], alpha=alpha)

        for (_fam, shape), items in fams.items():
            bs = [bufs[n] for n, _ in items]
            gs_raw = [p.grad for _, p in items]
            torch._foreach_lerp_(bs, gs_raw, 1.0 - momentum)
            gs = torch._foreach_lerp(gs_raw, bs, momentum) if nesterov else bs
            U = ho.zeropower_batched(torch.stack(gs), ns_steps).float()
            G = torch.stack([g.float() for g in gs_raw])
            dot_mat = (U * G).sum(dim=(-2, -1))
            onorm = U.norm(dim=(-2, -1)).clamp_min(1e-12)
            gnorm = G.norm(dim=(-2, -1)).clamp_min(1e-12)
            cos_mat = (dot_mat / (onorm * gnorm)).clamp_min(0.0)
            a_bar = cos_mat.mean().clamp_min(1e-12)
            v_e = (cos_mat / a_bar).clamp_max(1.0)
            c_e = v_e / v_e.mean().clamp_min(1e-12)
            dot_row = (U * G).sum(dim=-1)
            orn = U.norm(dim=-1).clamp_min(1e-12)
            grn = G.norm(dim=-1).clamp_min(1e-12)
            b_er = (dot_row / (orn * grn)).clamp_min(0.0)
            b_bar = b_er.mean(dim=-1, keepdim=True).clamp_min(1e-12)
            q_er = (b_er / b_bar).clamp_max(1.0)
            h_er = 1.0 + lr_ratio * (q_er - 1.0)
            alpha_e = torch.sqrt(((h_er * h_er) * (orn * orn)).sum(dim=-1) / (onorm * onorm))
            U_scaled = U * (c_e * alpha_e)[:, None, None]
            ps = [p for _, p in items]
            if wd:
                torch._foreach_mul_(ps, 1.0 - lr * wd)
            alpha = -lr * math.sqrt(max(1.0, shape[0] / shape[1]))
            torch._foreach_add_(ps, [u.to(p.dtype) for u, p in zip(U_scaled.unbind(0), ps)], alpha=alpha)


def test_routed_expert_family_recognition_excludes_shared():
    assert ho.routed_expert_family("blocks.0.moe.experts.7.gate.weight") == "blocks.0.moe.experts.*.gate.weight"
    assert ho.routed_expert_family("blocks.3.moe.experts.12.down.weight") == "blocks.3.moe.experts.*.down.weight"
    assert ho.routed_expert_family("blocks.0.moe.shared.0.gate.weight") is None
    assert ho.routed_expert_family("blocks.0.attn.q.weight") is None
    assert ho.routed_expert_family("head.weight") is None


def test_compass_off_is_bit_identical_to_plain_muon():
    torch.manual_seed(11)
    m_plain = _TinyMoEModel()
    m_off = copy.deepcopy(m_plain)
    opt_plain = ho.build_optimizer(m_plain.named_parameters(), kind="hybrid_muon", muon_lr=4e-3, muon_wd=0.1)
    opt_off = ho.build_optimizer(
        m_off.named_parameters(), kind="hybrid_muon", muon_lr=4e-3, muon_wd=0.1, muon_compass_start_step=0
    )
    for step in range(4):
        _assign_grads(m_plain, 100 + step, zero_routed_idx=(2,))
        _assign_grads(m_off, 100 + step, zero_routed_idx=(2,))
        opt_plain.step()
        opt_off.step()
    for (n1, p1), (n2, p2) in zip(m_plain.named_parameters(), m_off.named_parameters(), strict=True):
        assert n1 == n2
        assert torch.equal(p1, p2), f"Mismatch on {n1}"
    # state_dict has no extra Compass keys when off
    sd_muon = opt_off.state_dict()["optimizers"]["muon"]
    assert "compass_step_count" not in sd_muon


def test_single_pass_compass_matches_per_family_reference_and_keeps_zero_extra_state():
    torch.manual_seed(22)
    m_fast = _TinyMoEModel(layers=2, d=16, ff=8, n_routed=4)
    m_ref = copy.deepcopy(m_fast)
    opt_fast = ho.build_optimizer(
        m_fast.named_parameters(),
        kind="hybrid_muon",
        muon_lr=4e-3,
        muon_wd=0.1,
        muon_compass_start_step=1,
        muon_compass_lr_ratio=1.0,
    )
    ref_bufs: dict[str, torch.Tensor] = {}
    for step in range(5):
        # Step 2 leaves only 1 active routed expert to verify singleton fallback -> plain Muon
        zeros = (1, 2, 3) if step == 2 else (3,)
        _assign_grads(m_fast, 200 + step, zero_routed_idx=zeros)
        _assign_grads(m_ref, 200 + step, zero_routed_idx=zeros)
        opt_fast.step()
        _reference_per_family_step(m_ref, ref_bufs, lr=4e-3, wd=0.1, lr_ratio=1.0)

    max_diff = 0.0
    for (n1, p1), (n2, p2) in zip(m_fast.named_parameters(), m_ref.named_parameters(), strict=True):
        assert n1 == n2
        diff = float((p1 - p2).abs().max().item())
        max_diff = max(max_diff, diff)
    assert max_diff < 1e-6, f"Parity drift {max_diff}"

    muon_opt = dict(opt_fast.named)["muon"]
    assert muon_opt.compass_applied_steps == 5
    for p, st in muon_opt.state.items():
        assert set(st.keys()) == {"buf"}, f"Unexpected extra per-param state keys: {set(st.keys())}"
    assert opt_fast.summary(1.0)["compass_applied_steps"] == 5


def test_warmup_gating_and_resume_continuity():
    torch.manual_seed(33)
    m_plain = _TinyMoEModel()
    m_warm = copy.deepcopy(m_plain)
    m_resumed = copy.deepcopy(m_plain)

    opt_plain = ho.build_optimizer(m_plain.named_parameters(), kind="hybrid_muon", muon_lr=4e-3, muon_wd=0.1)
    opt_warm = ho.build_optimizer(
        m_warm.named_parameters(), kind="hybrid_muon", muon_lr=4e-3, muon_wd=0.1, muon_compass_start_step=3
    )

    # Steps 1 and 2 are before start_step=3 -> must match plain Muon exactly
    for step in (1, 2):
        _assign_grads(m_plain, 300 + step)
        _assign_grads(m_warm, 300 + step)
        opt_plain.step()
        opt_warm.step()
    for p1, p2 in zip(m_plain.parameters(), m_warm.parameters(), strict=True):
        assert torch.equal(p1, p2)
    assert dict(opt_warm.named)["muon"].compass_applied_steps == 0

    # Save checkpoint at step 2 and resume into m_resumed
    m_resumed.load_state_dict(copy.deepcopy(m_warm.state_dict()))
    opt_resumed = ho.build_optimizer(
        m_resumed.named_parameters(), kind="hybrid_muon", muon_lr=4e-3, muon_wd=0.1, muon_compass_start_step=3
    )
    opt_resumed.load_state_dict(copy.deepcopy(opt_warm.state_dict()))

    # Step 3 activates Compass on both continuous and resumed optimizers -> routed diverges from plain, shared/attn identical
    _assign_grads(m_plain, 303)
    _assign_grads(m_warm, 303)
    _assign_grads(m_resumed, 303)
    opt_plain.step()
    opt_warm.step()
    opt_resumed.step()

    assert dict(opt_warm.named)["muon"].compass_applied_steps == 1
    assert dict(opt_resumed.named)["muon"].compass_applied_steps == 1

    routed_changed = 0
    for (n, pp), (_, pw), (_, pr) in zip(
        m_plain.named_parameters(), m_warm.named_parameters(), m_resumed.named_parameters(), strict=True
    ):
        assert torch.equal(pw, pr), f"Resumed diverged on {n}"
        if ho.routed_expert_family(n) is not None:
            if not torch.allclose(pp, pw, atol=1e-7):
                routed_changed += 1
        else:
            assert torch.equal(pp, pw), f"Non-routed param {n} should not be altered by Compass"
    assert routed_changed > 0


def test_validation_guards_and_sft_g5_resume_key_default_invariance(tmp_path):
    m_no_moe = nn.Linear(8, 8, bias=False)
    with pytest.raises(ValueError, match="routed-expert"):
        ho.build_optimizer(m_no_moe.named_parameters(), kind="hybrid_muon", muon_compass_start_step=1)
    with pytest.raises(ValueError, match="compass_start_step"):
        ho.build_optimizer(_TinyMoEModel().named_parameters(), kind="hybrid_muon", muon_compass_start_step=-1)
    with pytest.raises(ValueError, match="compass_lr_ratio"):
        ho.build_optimizer(_TinyMoEModel().named_parameters(), kind="hybrid_muon", muon_compass_lr_ratio=-0.5)

    # Verify sft_g5._RESUME_DEFAULT_OMIT preserves exact legacy resume keys when Compass is off
    assert sft_g5._RESUME_DEFAULT_OMIT["muon_compass_start_step"] == 0
    assert sft_g5._RESUME_DEFAULT_OMIT["muon_compass_lr_ratio"] == 1.0
    train_f = tmp_path / "train.jsonl"
    train_f.write_text('{"text":"ok"}\n', encoding="utf-8")
    m = _TinyMoEModel(layers=1, d=8, ff=4, n_routed=2)
    base_args = argparse.Namespace(
        train=train_f,
        method="full", steps=10, batch=4, micro_tokens=64, lr=1e-4, optimizer="hybrid_muon",
        muon_lr=4e-3, muon_wd=0.1, muon_ns_steps=5, shared_muon_lr=None,
        full_targets="g5_mlp", freeze_shared_experts=False, train_router=False, marker_rows=False,
        wd=0.0, warmup=0, seed=1234,
    )
    args_off = copy.copy(base_args)
    args_off.muon_compass_start_step = 0
    args_off.muon_compass_lr_ratio = 1.0
    args_on = copy.copy(base_args)
    args_on.muon_compass_start_step = 61
    args_on.muon_compass_lr_ratio = 1.0
    k_legacy = sft_g5.resume_key(base_args, {"v": 1}, m)
    k_off = sft_g5.resume_key(args_off, {"v": 1}, m)
    k_on = sft_g5.resume_key(args_on, {"v": 1}, m)
    assert k_off == k_legacy
    assert k_on != k_legacy
