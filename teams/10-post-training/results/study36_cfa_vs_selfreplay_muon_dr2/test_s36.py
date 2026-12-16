"""Unit tests for Study 36 CFA / Hidden-CFA / Compass / Router-Alignment mechanics."""
from __future__ import annotations

import math
import torch
import torch.nn as nn

from cfa_s36 import (
    build_cfa_anchor_cache,
    build_random_anchor_ids,
    cfa_anchor_loss,
    cluster_dev_prompts,
    extract_kas_unembedding,
    forward_hidden_and_logits,
    measure_router_input_alignment,
    worst_k_forgetting_curve,
)


class _TinyMoE(nn.Module):
    def __init__(self, d: int, n_exp: int = 4):
        super().__init__()
        self.router = nn.Linear(d, n_exp, bias=False)
        self.register_buffer("router_bias", torch.zeros(n_exp))

    def forward(self, x):
        _ = self.router(x)
        return x


class _TinyBlock(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.lin = nn.Linear(d, d, bias=False)
        self.moe = _TinyMoE(d)

    def forward(self, x, valid=None):
        return x + 0.1 * self.moe(self.lin(x))


class _TinyKASHead(nn.Module):
    def __init__(self, d: int, v: int, r: int = 4):
        super().__init__()
        self.W_out = nn.Parameter(torch.randn(d, 8) * 0.5)
        self.tok_u = nn.Parameter(torch.randn(v, r) * 0.5)
        self.tok_c = nn.Parameter(torch.randn(r, d) * 0.5)
        self.unigram = nn.Parameter(torch.randn(v) * 0.2)
        self.register_buffer("pos_feat", torch.randn(v, 8) * 0.5)

    def forward(self, h):
        base = torch.matmul(h, self.W_out)
        base_logits = torch.matmul(base, self.pos_feat.t())
        corr = torch.matmul(torch.matmul(h, self.tok_c.t()), self.tok_u.t())
        return base_logits + corr + self.unigram


class _TinyLM(nn.Module):
    def __init__(self, v: int = 32, d: int = 16):
        super().__init__()
        self.embedding = nn.Embedding(v, d)
        self.blocks = nn.ModuleList([_TinyBlock(d), _TinyBlock(d)])
        self.norm = nn.LayerNorm(d)
        self.head = _TinyKASHead(d, v)

    def forward(self, ids, valid=None):
        x = self.embedding(ids)
        for blk in self.blocks:
            x = blk(x, valid)
        h = self.norm(x)
        return self.head(h)


def test_kas_unembedding_and_cfa_zero_at_init():
    torch.manual_seed(0)
    lm = _TinyLM(v=32, d=16)
    E, b = extract_kas_unembedding(lm, "cpu")
    assert E.shape == (32, 16) and b.shape == (32,)
    h_in = torch.randn(2, 5, 16)
    torch.testing.assert_close(lm.head(h_in), torch.nn.functional.linear(h_in, E, b), rtol=1e-4, atol=1e-4)

    E_norm = E / E.norm(dim=-1).mean()
    ids = build_random_anchor_ids(32, forbidden_ids={0, 1, 2}, n_rows=6, seq_len=8, seed=42)
    assert set(ids.reshape(-1).tolist()).isdisjoint({0, 1, 2})

    cache = build_cfa_anchor_cache(lm, ids, E_norm, device="cpu", batch_size=3, use_bf16=False)
    assert cache["mu_star"].shape == (6, 8, 16)
    assert cache["h_star"].shape == (6, 8, 16)
    assert math.isclose(float(cache["w_tilde"].mean().item()), 1.0, rel_tol=1e-3)

    # At initialization (theta == theta*), both MMD^2 and Hidden-CFA are ~0 (up to fp16 cache rounding)
    loss_mmd = cfa_anchor_loss(lm, ids[:2], E_norm, cache["mu_star"][:2], None, cache["w_tilde"][:2], mode="mmd2", use_bf16=False)
    loss_hid = cfa_anchor_loss(lm, ids[:2], None, None, cache["h_star"][:2], cache["w_tilde"][:2], mode="hidden", use_bf16=False)
    assert float(loss_mmd.item()) < 1e-4
    assert float(loss_hid.item()) < 1e-4

    # Perturbing weights produces strictly positive loss and finite nonzero gradients!
    with torch.no_grad():
        lm.blocks[0].lin.weight.add_(1.5)
    loss_mmd2 = cfa_anchor_loss(lm, ids[:2], E_norm, cache["mu_star"][:2], None, cache["w_tilde"][:2], mode="mmd2", use_bf16=False)
    loss_mmd2.backward()
    assert float(loss_mmd2.item()) > 1e-4 and float(loss_mmd2.item()) > 100.0 * float(loss_mmd.item())
    assert lm.blocks[0].lin.weight.grad is not None and float(lm.blocks[0].lin.weight.grad.norm().item()) > 0

    lm.zero_grad()
    loss_hid2 = cfa_anchor_loss(lm, ids[:2], None, None, cache["h_star"][:2], cache["w_tilde"][:2], mode="hidden", use_bf16=False)
    loss_hid2.backward()
    assert float(loss_hid2.item()) > 1e-4
    assert lm.blocks[0].lin.weight.grad is not None and float(lm.blocks[0].lin.weight.grad.norm().item()) > 0


def test_direct_hidden_parity_and_probes():
    torch.manual_seed(7)
    lm = _TinyLM(v=32, d=16)
    ids = torch.randint(0, 32, (2, 6))
    valid = torch.ones_like(ids, dtype=torch.bool)
    h1, _ = forward_hidden_and_logits(lm, ids, valid, need_logits=True)
    h2, logits2 = forward_hidden_and_logits(lm, ids, valid, need_logits=False)
    assert logits2 is None
    torch.testing.assert_close(h1, h2, rtol=0, atol=1e-6)

    ra = measure_router_input_alignment(lm, ids)
    assert "L0_router_in_cos" in ra and "L1_router_in_cos" in ra

    wk = worst_k_forgetting_curve({"a": 0.10, "b": 0.06, "c": 0.02, "d": -0.05}, ks=(1, 2, 4))
    assert math.isclose(wk["worst_1_bpb"], 0.10)
    assert math.isclose(wk["worst_2_bpb"], 0.08)

    cl = cluster_dev_prompts([
        {"input_ids": [1, 2, 3, 4], "prompt_len": 2},
        {"input_ids": [1, 2, 9, 8], "prompt_len": 2},
        {"input_ids": [5, 6, 7, 8], "prompt_len": 2},
    ])
    assert cl["n_rows"] == 3 and cl["n_unique_prompts"] == 2
