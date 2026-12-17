"""Unit tests for Study 38 (3:1 Gated DeltaNet + 256E MoE Muon-only Preference Opt + Hidden-CFA)."""
from __future__ import annotations

import math
import torch
import torch.nn as nn

from pref_s38 import (
    branch_logp,
    build_hidden_cfa_cache_36b,
    dpo_pair_loss,
    encode_pref_pair,
    hidden_cfa_loss_36b,
    paired_bootstrap_ci,
    simpo_pair_loss,
    strong_base_forgetting_breakdown,
    text_backbone,
    text_vocab_size,
)


class _Out:
    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)


class _TinyLangModel(nn.Module):
    def __init__(self, v=128, d=16):
        super().__init__()
        self.emb = nn.Embedding(v, d)
        self.fc = nn.Linear(d, d, bias=False)

    def forward(self, input_ids, use_cache=False):
        return _Out(last_hidden_state=self.fc(self.emb(input_ids)))


class _TinyVLMWrapper(nn.Module):
    def __init__(self, v=128, d=16):
        super().__init__()
        self.language_model = _TinyLangModel(v, d)


class _TinyQwen36VLM(nn.Module):
    def __init__(self, v=128, d=16):
        super().__init__()
        self.model = _TinyVLMWrapper(v, d)
        self.lm_head = nn.Linear(d, v, bias=False)
        self.config = _Out(text_config=_Out(vocab_size=v))

    def forward(self, input_ids, use_cache=False, logits_to_keep=None):
        h = self.model.language_model(input_ids, use_cache=use_cache).last_hidden_state
        if logits_to_keep is not None:
            h = h[:, logits_to_keep, :]
        return _Out(logits=self.lm_head(h))


class _TinyTok:
    eos_token_id = 127

    def encode(self, text: str, add_special_tokens=False):
        return [32 + (ord(c) % 64) for c in text]


def test_vlm_backbone_hidden_cfa_and_losses():
    torch.manual_seed(0)
    m = _TinyQwen36VLM(v=128, d=16)
    assert text_backbone(m) is m.model.language_model
    assert text_vocab_size(m) == 128

    tok = _TinyTok()
    enc = encode_pref_pair(tok, {"id": "p0", "prompt": "2+2?", "chosen": "4", "rejected": "555"}, max_len=64)
    c_sum, c_mean, c_n = branch_logp(m, enc["chosen_ids"], enc["chosen_plen"], "cpu")
    r_sum, r_mean, r_n = branch_logp(m, enc["rejected_ids"], enc["rejected_plen"], "cpu")
    assert c_n == 2 and r_n == 4

    l_dpo, mg_dpo = dpo_pair_loss(c_sum, r_sum, float(c_sum.item()), float(r_sum.item()))
    assert math.isclose(float(l_dpo.item()), math.log(2.0), rel_tol=1e-5) and abs(mg_dpo) < 1e-6

    l_simpo, _ = simpo_pair_loss(c_mean, r_mean)
    l_simpo.backward()
    assert m.model.language_model.fc.weight.grad is not None

    m.zero_grad()
    cache = build_hidden_cfa_cache_36b(m, 128, n_rows=6, seq_len=8, seed=1, device="cpu", batch_size=3)
    l0 = hidden_cfa_loss_36b(m, cache["anchor_ids"][:2], cache["h_star"][:2], cache["w_tilde"][:2])
    assert float(l0.item()) < 1e-4
    with torch.no_grad():
        m.model.language_model.fc.weight.add_(0.5)
    l1 = hidden_cfa_loss_36b(m, cache["anchor_ids"][:2], cache["h_star"][:2], cache["w_tilde"][:2])
    l1.backward()
    assert float(l1.item()) > 1e-2
    assert m.lm_head.weight.grad is None


def test_forgetting_breakdown_and_ci():
    fb = strong_base_forgetting_breakdown([4, 1, 3, 2], [4, 4, 3, 0])
    assert fb["base_solved_ge3"] == 3 and fb["arm_solved_ge3"] == 2
    assert fb["gained_problems"] == 1 and fb["lost_problems"] == 1
    assert fb["hard_forgot_ge2"] == 1 and fb["hard_gained_ge2"] == 1
    ci = paired_bootstrap_ci([1, 1, 1, 0], [0, 0, 1, 0], n_boot=500, seed=1)
    assert ci["gained"] == 2 and ci["lost"] == 0 and ci["diff"] == 0.5


def test_shared_runner_modules_import_from_repo():
    import recovery
    import s8_capture
    import study_io
    import train_s28
    import verify_s19
    import verify_service

    assert callable(study_io.digest)
    assert hasattr(recovery, "Checkpoint")
    assert hasattr(s8_capture, "RolloutCapture")
    assert hasattr(train_s28, "DetailedVerifier")
    assert callable(train_s28.token_loss)
    assert callable(verify_service.fixture)
    assert callable(verify_s19.score)
