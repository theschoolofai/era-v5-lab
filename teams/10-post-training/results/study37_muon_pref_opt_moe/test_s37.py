"""Unit tests for Study 37 Muon-only MoE Preference Optimization (SimPO, SimPO+NLL, SimPO+CFA, Cached-Ref DPO)."""
from __future__ import annotations

import math
import torch
import torch.nn as nn

from pref_s37 import (
    branch_logp,
    build_hidden_cfa_cache_hf,
    dpo_pair_loss,
    encode_pref_pair,
    hidden_cfa_loss_hf,
    paired_bootstrap_ci,
    simpo_pair_loss,
)


class _Out:
    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)


class _TinyBackbone(nn.Module):
    def __init__(self, v: int = 128, d: int = 16):
        super().__init__()
        self.emb = nn.Embedding(v, d)
        self.fc = nn.Linear(d, d, bias=False)

    def forward(self, input_ids, use_cache=False):
        h = self.fc(self.emb(input_ids))
        return _Out(last_hidden_state=h)


class _TinyCausalLM(nn.Module):
    def __init__(self, v: int = 128, d: int = 16):
        super().__init__()
        self.model = _TinyBackbone(v, d)
        self.lm_head = nn.Linear(d, v, bias=False)
        self.config = _Out(vocab_size=v)

    def forward(self, input_ids, use_cache=False):
        h = self.model(input_ids, use_cache=use_cache).last_hidden_state
        return _Out(logits=self.lm_head(h))


class _TinyTok:
    eos_token_id = 127

    def encode(self, text: str, add_special_tokens=False):
        return [32 + (ord(c) % 64) for c in text]


def test_simpo_dpo_and_hidden_cfa_math():
    torch.manual_seed(0)
    m = _TinyCausalLM(v=128, d=16)
    tok = _TinyTok()
    enc = encode_pref_pair(tok, {"id": "p0", "prompt": "What is 2+2?", "chosen": "4", "rejected": "555"}, max_len=64)
    assert enc["chosen_ids"][-1] == 127 and enc["rejected_ids"][-1] == 127
    assert enc["chosen_plen"] == enc["rejected_plen"]

    c_sum, c_mean, c_n = branch_logp(m, enc["chosen_ids"], enc["chosen_plen"], "cpu")
    r_sum, r_mean, r_n = branch_logp(m, enc["rejected_ids"], enc["rejected_plen"], "cpu")
    assert c_n == 2 and r_n == 4  # "4"+eos, "555"+eos

    # DPO at init (pol == ref) must equal log(2) exactly!
    l_dpo, mg_dpo = dpo_pair_loss(c_sum, r_sum, float(c_sum.item()), float(r_sum.item()), beta=0.1)
    assert math.isclose(float(l_dpo.item()), math.log(2.0), rel_tol=1e-5)
    assert abs(mg_dpo) < 1e-6

    # SimPO + NLL backward produces finite nonzero gradients
    l_simpo, _ = simpo_pair_loss(c_mean, r_mean, beta=2.0, gamma=0.5, nll_alpha=0.5)
    l_simpo.backward()
    assert m.model.fc.weight.grad is not None and float(m.model.fc.weight.grad.norm().item()) > 0

    # Hidden-CFA: 0 at init, strictly positive after perturbation, skips lm_head!
    m.zero_grad()
    cache = build_hidden_cfa_cache_hf(m, 128, n_rows=6, seq_len=8, seed=1, device="cpu", batch_size=3)
    l0 = hidden_cfa_loss_hf(m, cache["anchor_ids"][:2], cache["h_star"][:2], cache["w_tilde"][:2])
    assert float(l0.item()) < 1e-4
    with torch.no_grad():
        m.model.fc.weight.add_(0.5)
    l1 = hidden_cfa_loss_hf(m, cache["anchor_ids"][:2], cache["h_star"][:2], cache["w_tilde"][:2])
    l1.backward()
    assert float(l1.item()) > 1e-2
    assert m.model.fc.weight.grad is not None and m.lm_head.weight.grad is None


def test_paired_bootstrap_ci():
    ci = paired_bootstrap_ci([1, 1, 1, 1, 1, 0], [0, 0, 0, 1, 1, 0], n_boot=500, seed=7)
    assert ci["gained"] == 3 and ci["lost"] == 0 and ci["diff"] == 0.5 and ci["ci_lo"] >= 0.0
