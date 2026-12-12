"""freeze_router must find Team 5's PRODUCTION router (production/router_mtp.py: MoEBlock.router.gate.weight).

The patterns in router.py were written for OLMoE (`mlp.gate.weight`) and the lab harness (`moe.router.weight`). The
production MoE block names its router `router.gate.weight`, so on a production checkpoint freeze_router raised
"no router parameters match" before step 0. The shared experts also have a `gate` Linear (`shared.N.gate.weight`) and
the routed experts a `W_gate` tensor; neither is a router and neither may be frozen.

    python -m pytest rl-loop/test_router_production_names.py -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
TEAM5 = HERE.parents[1] / "05-architecture"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(TEAM5 / "production"))
import router  # noqa: E402
import router_mtp  # noqa: E402


def production_moe_model(n_blocks=2):
    """blocks.N.moe = Team 5's production MoEBlock, as the full model names it."""
    torch.manual_seed(0)
    cfg = router_mtp.R3Config(n_expert=4, n_shared=1, top_k=2, bias_gamma=0.001, vocab_size=16, d_model=8, d_ff=16,
                              seq_len=8)
    blocks = nn.ModuleList()
    for _ in range(n_blocks):
        block = nn.Module()
        block.moe = router_mtp.MoEBlock(cfg)
        blocks.append(block)
    model = nn.Module()
    model.blocks = blocks
    return model


def test_freeze_router_finds_exactly_the_production_router_gate():
    m = production_moe_model()
    names = router.freeze_router(m)
    assert names == ["blocks.0.moe.router.gate.weight", "blocks.1.moe.router.gate.weight"]


def test_shared_expert_gates_and_expert_weights_stay_trainable():
    m = production_moe_model()
    router.freeze_router(m)
    frozen = {n for n, p in m.named_parameters() if not p.requires_grad}
    assert frozen == {"blocks.0.moe.router.gate.weight", "blocks.1.moe.router.gate.weight"}
    assert m.blocks[0].moe.shared[0].gate.weight.requires_grad
    assert m.blocks[0].moe.W_gate.requires_grad


def test_router_bias_is_still_a_buffer_the_checksum_covers():
    m = production_moe_model()
    router.freeze_router(m)
    assert "blocks.0.moe.router_bias" in dict(m.named_buffers())
    assert router.router_bias_checksum(m) is not None


def test_lab_and_olmoe_names_still_match():
    rx = router.ROUTER_PATTERNS
    for name in ("blocks.0.moe.router.weight", "model.layers.3.mlp.gate.weight", "blocks.7.moe.router.gate.weight"):
        model, p = _named(name)
        assert router.router_params(model, rx) == [(name, p)], name
    for name in ("blocks.0.moe.shared.0.gate.weight", "blocks.0.moe.W_gate", "model.layers.0.mlp.experts.gate_up_proj"):
        assert router.router_params(_named(name)[0], rx) == [], name


def _named(name):
    """A module whose only parameter is registered under `name` (dots become nested modules)."""
    root = nn.Module()
    mod = root
    *parents, leaf = name.split(".")
    for part in parents:
        child = nn.Module()
        mod.add_module(part, child)
        mod = child
    p = nn.Parameter(torch.zeros(1))
    mod.register_parameter(leaf, p)
    return root, p
