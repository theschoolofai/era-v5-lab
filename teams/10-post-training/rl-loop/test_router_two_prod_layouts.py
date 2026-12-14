"""Router and balancer-bias names for BOTH production MoE layouts on main (#1877), and the lab names still work.

Main holds two production MoE layouts, and #1877 asks Team 5 which one the checkpoint uses. Team 10's code accepts both
and refuses anything else:
    A  teams/05-architecture/production/router_mtp.py MoEBlock   router `<layer>.router.gate.weight`, bias buffer
       `<layer>.router_bias`, routed experts W_gate/W_up/W_down, shared experts `shared.N.{gate,up,down}`
    B  teams/05-architecture/tests/r3_pin/moe.py MoEFFN          router `<layer>.router.gate.weight`, bias buffer
       `<layer>.router.logit_bias`, routed experts W_gate/W_up/W_down, shared expert `shared_{gate,up,down}`
    lab  harness/week2 MoE                                        router `<layer>.moe.router.weight`, `<layer>.router_bias`
Both production modules are Team 5's real classes, imported from main at a tiny size (CPU, torch only). The lab layout is
a name-only stand-in (its real class is covered by capstone/test_router_bias_kas.py).

    python -m pytest rl-loop/test_router_two_prod_layouts.py -q
"""
from __future__ import annotations

import hashlib
import importlib.util
import re
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
TEAM10 = HERE.parent
TEAM5 = TEAM10.parent / "05-architecture"
sys.path.insert(0, str(HERE))
import router  # noqa: E402
import team5_adapter as ta  # noqa: E402


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # dataclasses need the module registered
    spec.loader.exec_module(mod)
    return mod


prod_a = _load("t10_1877_router_mtp", TEAM5 / "production" / "router_mtp.py")
prod_b = _load("t10_1877_r3_pin_moe", TEAM5 / "tests" / "r3_pin" / "moe.py")
mac = _load("t10_1877_make_adapter_config", TEAM10 / "capstone" / "make_adapter_config.py")
ADAPTER_ROUTERS = tuple(mac.ROUTER_PATTERNS)


def _moe_a():
    cfg = prod_a.R3Config(n_expert=4, n_shared=1, top_k=2, bias_gamma=0.001, vocab_size=16, d_model=8, d_ff=16, seq_len=8)
    return prod_a.MoEBlock(cfg)


def _moe_b():
    return prod_b.MoEFFN(prod_b.MoEConfig(d_model=8, d_hidden=16, d_shared_hidden=16, num_experts=4, top_k=2))


class _LabMoE(nn.Module):
    """harness/week2 names only: `router` is an nn.Linear, `router_bias` a buffer beside it, shared experts `shared.N`."""

    def __init__(self, bias=True):
        super().__init__()
        self.router = nn.Linear(8, 4, bias=False)
        if bias:
            self.register_buffer("router_bias", torch.zeros(4))
        self.shared = nn.ModuleList([nn.Module()])
        self.shared[0].gate = nn.Linear(8, 16, bias=False)


def _model(make, n=2, parent="moe", root="blocks"):
    """<root>.N.<parent> = one MoE layer. parent "ffn" checks that the production names do not depend on `moe`."""
    torch.manual_seed(0)
    blocks = nn.ModuleList()
    for _ in range(n):
        blk = nn.Module()
        blk.add_module(parent, make())
        blocks.append(blk)
    m = nn.Module()
    m.add_module(root, blocks)
    return m


LAYOUTS = {
    "A": (_moe_a, "router_bias"),
    "B": (_moe_b, "router.logit_bias"),
}


def test_production_classes_have_the_names_1877_quotes():
    a, b = _moe_a(), _moe_b()
    pa, ba = set(dict(a.named_parameters())), set(dict(a.named_buffers()))
    pb, bb = set(dict(b.named_parameters())), set(dict(b.named_buffers()))
    assert {"router.gate.weight", "W_gate", "W_up", "W_down", "shared.0.gate.weight"} <= pa and "router_bias" in ba
    assert {"router.gate.weight", "W_gate", "W_up", "W_down", "shared_gate.weight", "shared_up.weight",
            "shared_down.weight"} <= pb
    assert "router.logit_bias" in bb and "router_bias" not in bb
    assert "logit_bias" not in dict(b.router.named_parameters())  # a buffer, never trained


def test_bias_checksum_finds_the_buffer_in_both_layouts():
    for key, (make, bias) in LAYOUTS.items():
        for parent in ("moe", "ffn"):
            m = _model(make, parent=parent)
            names = [n for n, _ in router.router_bias_buffers(m)]
            assert names == [f"blocks.0.{parent}.{bias}", f"blocks.1.{parent}.{bias}"], (key, parent)
            ck = router.router_bias_checksum(m)
            assert ck is not None and ck == router.router_bias_checksum(m)
            buf = dict(m.named_buffers())[f"blocks.1.{parent}.{bias}"]
            with torch.no_grad():
                buf[0] += 1e-3  # what one balancer step does
            assert router.router_bias_checksum(m) != ck, (key, parent)
            rec = router.router_bias_record(m, ck, router.router_bias_checksum(m),
                                            {"moe": {"num_experts": 4, "bias_gamma": 0.001}})
            assert rec["buffers"] == 2 and rec["pass"] is False and "changed" in rec["reason"]


def test_layout_b_real_balancer_step_moves_the_checked_buffer():
    m = _model(_moe_b, n=1)
    moe = m.blocks[0].moe
    moe.train()
    before = router.router_bias_checksum(m)
    moe.router(torch.randn(2, 5, 8))  # counts load
    moe.router.update_balance()
    assert router.router_bias_checksum(m) != before


def test_layer_with_both_bias_names_is_refused():
    for key, (make, _) in LAYOUTS.items():
        m = _model(make)
        layer = m.blocks[1].moe
        if key == "A":
            layer.router.register_buffer("logit_bias", torch.zeros(4))
        else:
            layer.register_buffer("router_bias", torch.zeros(4))
        with pytest.raises(ValueError, match="both router_bias and router.logit_bias"):
            router.router_bias_checksum(m)
        with pytest.raises(ValueError, match="both"):
            router.router_bias_buffers(m)


def test_production_router_with_no_bias_buffer_is_refused():
    for key, (make, _) in LAYOUTS.items():
        for drop_all in (False, True):
            m = _model(make)
            for i in ((0, 1) if drop_all else (1,)):
                layer = m.blocks[i].moe
                if key == "A":
                    del layer._buffers["router_bias"]
                else:
                    del layer.router._buffers["logit_bias"]
            with pytest.raises(ValueError, match="no router_bias or router.logit_bias buffer"):
                router.router_bias_checksum(m)


def test_renamed_production_bias_is_refused_not_skipped():
    """A third name (here DeepSeek's e_score_correction_bias) is not guessed: the layer counts as having no bias."""
    m = _model(_moe_b, n=1)
    r = m.blocks[0].moe.router
    r.register_buffer("e_score_correction_bias", r._buffers.pop("logit_bias"))
    with pytest.raises(ValueError, match="no router_bias or router.logit_bias buffer"):
        router.router_bias_checksum(m)


def test_lab_names_keep_their_contract_and_their_checksum_bytes():
    m = _model(_LabMoE)
    found = sorted((n, b) for n, b in m.named_buffers() if n.endswith("router_bias"))  # the pre-#1877 rule
    h = hashlib.sha256()
    for name, b in found:
        t = b.detach().to("cpu").contiguous()
        h.update(f"{name}|{tuple(t.shape)}|{t.dtype}|".encode())
        h.update(t.view(torch.uint8).numpy().tobytes())
    assert router.router_bias_checksum(m) == h.hexdigest()  # recorded evidence checksums stay valid
    assert router.router_bias_checksum(_model(lambda: _LabMoE(bias=False))) is None  # none at all: record decides
    mixed = _model(_LabMoE)
    del mixed.blocks[1].moe._buffers["router_bias"]
    with pytest.raises(ValueError, match="no router_bias or router.logit_bias buffer"):
        router.router_bias_checksum(mixed)


def test_models_without_team5_routers_still_return_none():
    olmoe = nn.Module()
    olmoe.mlp = nn.Module()
    olmoe.mlp.gate = nn.Linear(4, 4, bias=False)  # model.layers.N.mlp.gate.weight: no balancer bias
    assert router.router_bias_checksum(olmoe) is None
    assert router.router_bias_checksum(nn.Linear(2, 2)) is None


def test_adapter_router_patterns_match_exactly_the_router_in_both_layouts():
    for key, (make, _) in LAYOUTS.items():
        for parent in ("moe", "ffn"):
            m = _model(make, parent=parent)
            want = [f"blocks.0.{parent}.router.gate.weight", f"blocks.1.{parent}.router.gate.weight"]
            assert [n for n, _ in router.router_params(m, ADAPTER_ROUTERS)] == want, (key, parent)
            assert router.freeze_router(m, ADAPTER_ROUTERS) == want
            frozen = {n for n, p in m.named_parameters() if not p.requires_grad}
            assert frozen == set(want), (key, parent)  # W_gate and every shared-expert gate stay trainable
            router.assert_router_frozen(m, ADAPTER_ROUTERS)
            trainable_rx = [re.compile(p) for p in mac.TRAINABLE_PATTERNS]
            trainable = {n for n, _ in m.named_parameters() if any(r.search(n) for r in trainable_rx)}
            assert trainable == set(dict(m.named_parameters())) - set(want), (key, parent)


def test_lab_router_name_still_matches():
    m = _model(_LabMoE)
    want = ["blocks.0.moe.router.weight", "blocks.1.moe.router.weight"]
    assert [n for n, _ in router.router_params(m, ADAPTER_ROUTERS)] == want
    assert [n for n, _ in router.router_params(m)] == want  # router.ROUTER_PATTERNS on main
    trainable_rx = [re.compile(p) for p in mac.TRAINABLE_PATTERNS]
    trainable = {n for n, _ in m.named_parameters() if any(r.search(n) for r in trainable_rx)}
    assert trainable == set(dict(m.named_parameters())) - set(want)
    old_rx = re.compile(r"^(?!.*\.moe\.router\.).*")  # the pre-#1877 trainable pattern selects the same set
    assert trainable == {n for n, _ in m.named_parameters() if old_rx.search(n)}


def test_adapter_select_reads_the_router_name_from_the_module():
    tcfg = {"router_patterns": list(ADAPTER_ROUTERS), "trainable_patterns": list(mac.TRAINABLE_PATTERNS)}
    for cls, make in ((prod_a.MoEBlock, _moe_a), (prod_b.MoEFFN, _moe_b), (_LabMoE, _LabMoE)):
        m = _model(make, parent="ffn" if cls is not _LabMoE else "moe")
        sel = ta._select(m, cls, tcfg)
        leaf = "router.weight" if cls is _LabMoE else "router.gate.weight"
        parent = "moe" if cls is _LabMoE else "ffn"
        assert sel["router_names"] == [f"blocks.0.{parent}.{leaf}", f"blocks.1.{parent}.{leaf}"], cls.__name__
        assert not set(sel["trainable_names"]) & set(sel["router_names"])
    odd = _model(_LabMoE)
    odd.blocks[0].moe.router = nn.Sequential(nn.Linear(8, 4, bias=False))  # neither known router form
    with pytest.raises(ta.ArtifactError, match="G10 knows an nn.Linear `router` or a `router.gate` nn.Linear"):
        ta._select(odd, _LabMoE, tcfg)
