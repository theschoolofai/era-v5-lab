"""T04 C16: 96 to 384 expert expansion with optimizer carry (teams/04-ke2/expert_growth/).

Sizes are inputs: KE2_GROWTH_OLD / KE2_GROWTH_NEW (defaults 96 / 384, the real counts), KE2_GROWTH_D_MODEL, KE2_GROWTH_HIDDEN,
KE2_GROWTH_BLOCKS, KE2_GROWTH_STEPS (carried updates in the end-to-end test; default 5 keeps the suite fast, the proof uses 200).
KE2_V5_REVIEW_T05 points at a Team 5 review checkout; without it the pinned optimizer copy (a1591b6) runs.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "expert_growth"))

import source
from toy_moe import ToyConfig, ToyMoE, loss_sum, make_batches, optimizer_config, train_step

pytestmark = pytest.mark.no_kronecker


def test_pinned_source_matches_pin_json():
    root, kind = source.resolve_source(None)
    info = source.source_info(root, kind)
    assert info["matches_pin"], info
    groups, optim = source.load_optim(root)
    assert callable(groups.build_groups) and callable(optim.build_optimizers)
    assert hasattr(optim, "Muon")


def small_cfg(**over) -> ToyConfig:
    base = dict(
        vocab=64,
        d_model=int(os.environ.get("KE2_GROWTH_D_MODEL", "16")),
        hidden=int(os.environ.get("KE2_GROWTH_HIDDEN", "8")),
        n_blocks=int(os.environ.get("KE2_GROWTH_BLOCKS", "2")),
        n_experts=int(os.environ.get("KE2_GROWTH_OLD", "96")),
        top_k=2,
        seq=8,
        batch=4,
    )
    base.update(over)
    return ToyConfig(**base)


def test_toy_moe_matches_production_groups():
    root, _ = source.resolve_source(None)
    groups_mod, _ = source.load_optim(root)
    torch.manual_seed(0)
    model = ToyMoE(small_cfg())
    groups = groups_mod.build_groups(model)
    groups_mod.check_partition(model, groups)
    experts = sorted(n for n, _ in groups["muon_experts"].params)
    gates = sorted(n for n, _ in groups["adamw_gates"].params)
    assert experts == sorted(f"blocks.{b}.moe.experts.{w}" for b in range(2) for w in ("W_gate", "W_up", "W_down"))
    assert gates == [f"blocks.{b}.moe.router.gate.weight" for b in range(2)]
    assert all(p.ndim == 3 and p.shape[0] == 96 for _, p in groups["muon_experts"].params)
    assert all(p.shape == (96, 16) for _, p in groups["adamw_gates"].params)
    assert sorted(n for n, _ in groups["muon"].params) == ["embed", "head"]
    assert sorted(n for n, _ in groups["adamw_nodecay"].params) == [f"blocks.{b}.norm" for b in range(2)]


def test_toy_moe_loss_and_one_production_step():
    root, _ = source.resolve_source(None)
    groups_mod, optim_mod = source.load_optim(root)
    torch.manual_seed(0)
    cfg = small_cfg()
    model = ToyMoE(cfg)
    batches = make_batches(cfg, n=2, seed=1)
    assert batches[0]["x"].shape == (4, 8) and batches[0]["y"].shape == (4, 8)
    assert int((batches[0]["y"] == -100).sum()) == 4  # last position of every row is not scored
    loss = loss_sum(model, batches[0])
    assert torch.isfinite(loss) and loss.ndim == 0
    opt = optim_mod.build_optimizers(groups_mod.build_groups(model), optimizer_config())
    train_step(model, opt, batches[0])
    muon = dict(opt.named)["muon"]
    for name, p in model.named_parameters():
        if p.ndim == 3:
            assert "buf" in muon.state[p] and muon.state[p]["buf"].shape == p.shape, name
