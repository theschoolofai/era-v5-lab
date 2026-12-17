"""CPU tests for Muon-only preference optimization (pref_optim.py).

    ~/.venvs/era-v5/bin/python -m pytest -q teams/10-post-training/capstone/test_pref_optim.py
"""
from __future__ import annotations

import copy
import json
import math
import random
import subprocess
import sys
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

HERE = Path(__file__).resolve().parent
TEAM10 = HERE.parent
for p in (HERE, TEAM10 / "adapters"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import hybrid_optim as ho  # noqa: E402
import pref_optim as po  # noqa: E402
import preference_record as pr  # noqa: E402

STOP = 3
PROV = {"source": "test", "revision": "r0", "config": "c0", "split": "train",
        "language": "en", "transformation": "none"}


def make_record(pair_id, prompt, chosen_tail, rejected_tail, stop=STOP):
    return pr.build_pair(pair_id, prompt, chosen_tail, rejected_tail, stop_id=stop, provenance=PROV)


class _TinySwiGLU(nn.Module):
    def __init__(self, d, ff):
        super().__init__()
        self.gate = nn.Linear(d, ff, bias=False)
        self.up = nn.Linear(d, ff, bias=False)
        self.down = nn.Linear(ff, d, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class _TinyMoE(nn.Module):
    def __init__(self, d, ff, n_routed=4):
        super().__init__()
        self.router = nn.Linear(d, n_routed, bias=False)
        self.register_buffer("router_bias", torch.zeros(n_routed))
        self.experts = nn.ModuleList([_TinySwiGLU(d, ff) for _ in range(n_routed)])
        self.shared = nn.ModuleList([_TinySwiGLU(d, ff)])

    def forward(self, x):
        weights = torch.softmax(self.router(x) + self.router_bias, dim=-1)
        out = self.shared[0](x)
        for i, expert in enumerate(self.experts):
            out = out + weights[..., i:i + 1] * expert(x)
        return out


class _TinyBlock(nn.Module):
    def __init__(self, d, ff):
        super().__init__()
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.moe = _TinyMoE(d, ff)
        self.ln1 = nn.LayerNorm(d)
        self.ln2 = nn.LayerNorm(d)

    def forward(self, x, attention_mask=None):
        _, length, _ = x.shape
        h = self.ln1(x)
        scores = self.q(h) @ self.k(h).transpose(-1, -2) / math.sqrt(x.shape[-1])
        causal = torch.triu(torch.ones(length, length, dtype=torch.bool, device=x.device), diagonal=1)
        scores = scores.masked_fill(causal, float("-inf"))
        if attention_mask is not None:
            scores = scores.masked_fill(~attention_mask[:, None, :], float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        x = x + self.o(attn @ self.v(h))
        return x + self.moe(self.ln2(x))


class _Backbone(nn.Module):
    def __init__(self, vocab, d, ff, layers, max_len):
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(max_len, d)
        self.blocks = nn.ModuleList([_TinyBlock(d, ff) for _ in range(layers)])
        self.ln_f = nn.LayerNorm(d)

    def hidden(self, input_ids, attention_mask=None):
        pos = torch.arange(input_ids.shape[1], device=input_ids.device)
        x = self.embed(input_ids) + self.pos(pos).unsqueeze(0)
        for block in self.blocks:
            x = block(x, attention_mask)
        return self.ln_f(x)


class TinyCausalLM(nn.Module):
    """Tiny causal LM exposing forward_hidden; forward returns logits via lm_head."""

    def __init__(self, vocab=64, d=32, ff=16, layers=2, max_len=64):
        super().__init__()
        self.backbone = _Backbone(vocab, d, ff, layers, max_len)
        self.lm_head = nn.Linear(d, vocab, bias=False)

    def forward_hidden(self, input_ids, attention_mask=None):
        return self.backbone.hidden(input_ids, attention_mask)

    def forward(self, input_ids, attention_mask=None):
        return SimpleNamespace(logits=self.lm_head(self.forward_hidden(input_ids, attention_mask)))


class TinyBackboneLM(nn.Module):
    """Model exposing only .model(...).last_hidden_state plus a separate lm_head."""

    def __init__(self, vocab=64, d=32, ff=16, layers=2, max_len=64):
        super().__init__()
        self.model = _Backbone(vocab, d, ff, layers, max_len)
        self.lm_head = nn.Linear(d, vocab, bias=False)

    def forward(self, input_ids, attention_mask=None):
        return SimpleNamespace(logits=self.lm_head(self.model.hidden(input_ids, attention_mask)))


class _BackboneWithModelForward(_Backbone):
    def forward(self, input_ids, attention_mask=None):
        return SimpleNamespace(last_hidden_state=self.hidden(input_ids, attention_mask))


class TinyDotModelLM(nn.Module):
    """Variant whose .model submodule is itself callable returning last_hidden_state."""

    def __init__(self, vocab=64, d=32, ff=16, layers=2, max_len=64):
        super().__init__()
        self.model = _BackboneWithModelForward(vocab, d, ff, layers, max_len)
        self.lm_head = nn.Linear(d, vocab, bias=False)

    def forward(self, input_ids, attention_mask=None):
        return SimpleNamespace(logits=self.lm_head(self.model(input_ids).last_hidden_state))


class RawLogitsModel(nn.Module):
    """Returns a raw tensor and accepts no attention_mask argument."""

    def __init__(self, base):
        super().__init__()
        self.base = base

    def forward(self, input_ids):
        return self.base.lm_head(self.base.forward_hidden(input_ids))


def make_model(seed=0, **kwargs):
    torch.manual_seed(seed)
    return TinyCausalLM(**kwargs)


def sample_records():
    return [
        make_record("p0", [5, 6], [10, 11, STOP, 40], [12, STOP]),
        make_record("p1", [7], [13, 14, 15, STOP], [16, 17, STOP, 41, 42]),
        make_record("p2", [8, 9, 10], [18, STOP], [19, 20, 21, STOP]),
    ]


def _logits_of(out):
    return out if isinstance(out, torch.Tensor) else out.logits


def unbatched_branch(model, record, which):
    ids, mask = pr.branch_ids_and_mask(record, which)
    ids_t = torch.tensor([ids], dtype=torch.long)
    mask_t = torch.tensor([mask], dtype=torch.bool)
    with torch.no_grad():
        logits = _logits_of(model(ids_t)).float()
    logp = F.log_softmax(logits, dim=-1)
    token = logp[:, :-1].gather(-1, ids_t[:, 1:].unsqueeze(-1)).squeeze(-1)
    eff = mask_t[:, 1:]
    total = token[eff].sum()
    return total, total / eff.sum(), eff.sum()


def test_batched_matches_unbatched_unequal_lengths_padding_suffix():
    model = make_model(seed=11).eval()
    records = sample_records()
    batch = po.collate_preference_batch(records, pad_id=0)
    assert batch["input_ids"].shape == (6, 7)
    assert batch["score_mask"].dtype == torch.bool
    c_sum, c_mean, c_len, r_sum, r_mean, r_len = po.batched_branch_logprobs(model, batch)
    for i, rec in enumerate(records):
        for which, got_sum, got_mean, got_len in (
            ("chosen", c_sum[i], c_mean[i], c_len[i]), ("rejected", r_sum[i], r_mean[i], r_len[i])
        ):
            want_sum, want_mean, want_len = unbatched_branch(model, rec, which)
            assert int(got_len) == int(want_len) >= 1
            assert torch.allclose(got_sum, want_sum, atol=1e-5)
            assert torch.allclose(got_mean, want_mean, atol=1e-5)

    # Padding token id must not change any scored value.
    batch_pad = po.collate_preference_batch(records, pad_id=63)
    c2, cm2, _, r2, rm2, _ = po.batched_branch_logprobs(model, batch_pad)
    assert torch.allclose(c_sum, c2, atol=1e-5) and torch.allclose(r_sum, r2, atol=1e-5)
    assert torch.allclose(c_mean, cm2, atol=1e-5) and torch.allclose(r_mean, rm2, atol=1e-5)

    # Suffix tokens sit after the stop id and are never scored targets or context
    # for scored tokens, so changing them cannot change branch log-probs.
    mutated = copy.deepcopy(records)
    mutated[0]["chosen_suffix"] = [50]
    mutated[1]["rejected_suffix"] = [51, 52]
    c3, _, _, r3, _, _ = po.batched_branch_logprobs(
        model, po.collate_preference_batch(mutated, pad_id=0)
    )
    assert torch.allclose(c_sum, c3, atol=1e-5) and torch.allclose(r_sum, r3, atol=1e-5)

    # Temperature path stays finite and lengths unchanged.
    _, ct_mean, ct_len, _, _, _ = po.batched_branch_logprobs(model, batch, temperature=2.0)
    assert torch.isfinite(ct_mean).all() and torch.equal(ct_len, c_len)


class _FixedLogits:
    """Input-independent stub: isolates mask indexing from model semantics."""

    def __call__(self, input_ids, attention_mask=None):
        return torch.zeros(*input_ids.shape, 64)


def test_prompt_suffix_and_pad_content_outside_mask_add_no_scored_terms():
    # With logits held fixed, changing prompt or suffix ids (same lengths and
    # score_mask) cannot change the sums: those tokens are never scored terms.
    # (On a real causal model the prompt still conditions scored tokens through
    # attention; that is context, not a scored term, and lengths prove it here.)
    stub = _FixedLogits()
    base = [make_record("q0", [5, 6], [10, 11, STOP, 40], [12, 13, STOP])]
    mutated = [make_record("q0", [21, 22], [10, 11, STOP, 41], [12, 13, STOP])]
    out_base = po.batched_branch_logprobs(stub, po.collate_preference_batch(base, pad_id=0))
    out_mut = po.batched_branch_logprobs(stub, po.collate_preference_batch(mutated, pad_id=63))
    assert torch.equal(out_base[0], out_mut[0]) and torch.equal(out_base[3], out_mut[3])
    assert torch.equal(out_base[2], out_mut[2]) and torch.equal(out_base[5], out_mut[5])
    assert torch.equal(out_base[0], torch.full_like(out_base[0], -3 * math.log(64)))


def test_batched_handles_raw_tensor_logits_without_attention_mask_arg():
    base = make_model(seed=12).eval()
    model = RawLogitsModel(base)
    records = sample_records()
    c_sum, c_mean, c_len, r_sum, _, _ = po.batched_branch_logprobs(
        model, po.collate_preference_batch(records)
    )
    want_sum, want_mean, want_len = unbatched_branch(model, records[0], "chosen")
    assert torch.allclose(c_sum[0], want_sum, atol=1e-5)
    assert torch.allclose(c_mean[0], want_mean, atol=1e-5)
    assert int(c_len[0]) == int(want_len)
    assert torch.isfinite(r_sum).all()


def test_collate_truncation_preserves_scored_and_mask_enforcement():
    records = sample_records()
    batch = po.collate_preference_batch(records, max_seq_len=4)
    assert batch["input_ids"].shape[1] == 4
    assert int(batch["chosen_len"].min()) >= 1 and int(batch["rejected_len"].min()) >= 1
    with pytest.raises(ValueError):
        po.collate_preference_batch(records, max_seq_len=1)
    with pytest.raises(ValueError):
        po.collate_preference_batch([records[2]], max_seq_len=3)  # prompt alone is 3 tokens

    bad_action = copy.deepcopy(records[0])
    bad_action["chosen_mask"][0] = 0
    with pytest.raises(ValueError, match="action"):
        po.collate_preference_batch([bad_action])
    bad_suffix = copy.deepcopy(records[0])
    bad_suffix["chosen_mask"][-1] = 1
    with pytest.raises(ValueError, match="suffix"):
        po.collate_preference_batch([bad_suffix])
    with pytest.raises(ValueError):
        po.collate_preference_batch([])


def test_simpo_loss_exact_value_gradient_and_nll_warning():
    c = torch.tensor([-1.0, -2.0], requires_grad=True)
    r = torch.tensor([-2.0, -1.5], requires_grad=True)
    loss, metrics = po.simpo_loss(c, r, beta=2.0, gamma=0.5)
    margin = c.detach() - r.detach()
    expected = -F.logsigmoid(2.0 * margin - 0.5).mean()
    assert float(loss.detach()) == pytest.approx(float(expected), abs=1e-7)
    assert metrics["margin_mean"] == pytest.approx(float(margin.mean()))
    assert metrics["pref_acc"] == pytest.approx(0.5)
    loss.backward()
    expected_grad = -(2.0 / 2.0) * torch.sigmoid(-(2.0 * margin - 0.5))
    assert torch.allclose(c.grad, expected_grad, atol=1e-7)
    assert torch.allclose(r.grad, -expected_grad, atol=1e-7)

    c2 = torch.tensor([-1.0, -2.0], requires_grad=True)
    r2 = torch.tensor([-2.0, -1.5], requires_grad=True)
    with pytest.warns(UserWarning, match="Study 37 falsified"):
        loss2, metrics2 = po.simpo_loss(c2, r2, beta=2.0, gamma=0.5, nll_alpha=0.5)
    expected2 = expected.detach() + 0.5 * (-c2.detach().mean())
    assert float(loss2.detach()) == pytest.approx(float(expected2), abs=1e-7)
    assert metrics2["nll"] == pytest.approx(1.5)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        po.simpo_loss(c2.detach(), r2.detach(), nll_alpha=0.0)
    assert not [w for w in seen if "Study 37" in str(w.message)]


def test_cached_ref_dpo_at_init_is_log2_with_finite_grads_and_no_live_ref():
    model = make_model(seed=13)
    records = sample_records()
    ref_model = copy.deepcopy(model)
    ref_c, ref_r = po.cache_reference_logprobs(ref_model, records, batch_size=2)
    del ref_model  # the cached sums must be usable with no live reference model
    assert not ref_c.requires_grad and not ref_r.requires_grad
    c_sum, _, _, r_sum, _, _ = po.batched_branch_logprobs(model, po.collate_preference_batch(records))
    loss, metrics = po.cached_ref_dpo_loss(c_sum, r_sum, ref_c, ref_r, beta=0.1)
    assert float(loss.detach()) == pytest.approx(math.log(2.0), abs=1e-6)
    assert metrics["dpo_margin_mean"] == pytest.approx(0.0, abs=1e-6)
    assert metrics["dpo_acc"] == pytest.approx(0.0)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert any(float(g.abs().sum()) > 0 for g in grads)


def _perturb_embedding(model):
    named = dict(model.named_parameters())
    name = next(n for n in named if n.endswith("embed.weight"))
    gen = torch.Generator().manual_seed(99)
    with torch.no_grad():
        named[name].add_(0.05 * torch.randn(named[name].shape, generator=gen))


@pytest.mark.parametrize("cls", [TinyCausalLM, TinyDotModelLM])
def test_hidden_cfa_zero_at_init_positive_after_perturb_no_lm_head_grad(cls):
    torch.manual_seed(14)
    model = cls(vocab=64, d=32, ff=16, layers=2)
    anchor_ids, h_star, w_tilde = po.build_hidden_cfa_cache(
        model, 64, n_rows=8, seq_len=16, seed=37000, batch_size=4
    )
    assert anchor_ids.shape == (8, 16) and h_star.shape == (8, 16, 32) and w_tilde.shape == (8, 16)
    assert float(w_tilde.mean()) == pytest.approx(1.0, abs=1e-5)
    loss0 = po.hidden_cfa_loss(model, anchor_ids, h_star, w_tilde)
    assert float(loss0.detach()) < 1e-12
    _perturb_embedding(model)
    loss1 = po.hidden_cfa_loss(model, anchor_ids, h_star, w_tilde)
    assert float(loss1.detach()) > 0
    model.zero_grad(set_to_none=True)
    loss1.backward()
    head_grad = model.lm_head.weight.grad
    assert head_grad is None or int(head_grad.count_nonzero()) == 0


def test_muon_pref_optimizer_warns_below_floor_and_freezes_routed():
    model = make_model(seed=15)
    with pytest.warns(po.MuonPrefLRWarning, match="stall floor"):
        _, _ = po.build_muon_pref_optimizer(model, muon_lr=1e-5)
    model = make_model(seed=15)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        opt, report = po.build_muon_pref_optimizer(model, muon_lr=1e-4)
    assert not [w for w in seen if issubclass(w.category, po.MuonPrefLRWarning)]
    assert isinstance(opt, ho.HybridOptimizer)
    assert report["optimizer_kind"] == "hybrid_muon"
    assert report["muon_matrices"] > 0 and report["frozen_routed_sha256"] is not None
    assert len(report["frozen_routed_sha256"]) == 64
    assert report["frozen_routed_names"]
    assert report["frozen_shared_names"] == []
    named = dict(model.named_parameters())
    non2d_unfrozen = [n for n, p in named.items() if p.ndim != 2 and n not in report["frozen_routed_names"]]
    assert non2d_unfrozen, "fixture should include non-2D norms/biases to verify Hybrid Muon 1D rule"
    assert report["adamw_params"] > 0
    assert sorted(non2d_unfrozen) == report["adamw_names"]
    assert all(named[n].requires_grad for n in report["adamw_names"])
    opt_ids = {id(p) for g in opt.param_groups for p in g["params"]}
    assert len(opt_ids) == report["muon_matrices"] + report["adamw_tensors"]
    assert all(named[n].ndim == 2 for n in report["muon_names"])
    assert not any(id(named[n]) in opt_ids for n in report["frozen_routed_names"])
    muon_sub = dict(opt.named)["muon"]
    assert muon_sub.param_groups[0]["skip_zero_grad"] is True

    non2d_before = {n: named[n].detach().clone() for n in report["adamw_names"]}
    batch = po.collate_preference_batch(sample_records())
    for _ in range(3):
        tele = po.run_pref_step(model, opt, batch, objective="simpo")
        assert tele["finite"] and math.isfinite(tele["grad_norm"])
        json.dumps(tele)
    assert any(not torch.equal(named[n].detach(), non2d_before[n]) for n in report["adamw_names"])
    sd = opt.state_dict()
    assert "muon" in sd["optimizers"] and "adamw" in sd["optimizers"]
    assert any("buf" in st for st in sd["optimizers"]["muon"]["state"].values())
    opt2, _ = po.build_muon_pref_optimizer(model, muon_lr=1e-4)
    opt2.load_state_dict(sd)
    assert opt2.steps == opt.steps
    assert po.verify_freeze_invariants(model, report) is True
    routed_name = report["frozen_routed_names"][0]
    with torch.no_grad():
        named[routed_name].add_(1e-6)
    with pytest.raises(AssertionError, match="frozen routed"):
        po.verify_freeze_invariants(model, report)


def test_muon_pref_optimizer_freeze_shared_option():
    model = make_model(seed=16)
    opt, report = po.build_muon_pref_optimizer(model, muon_lr=1e-4, freeze_shared=True, freeze_routed=True)
    assert report["frozen_shared_names"] and report["frozen_routed_names"]
    named = dict(model.named_parameters())
    opt_ids = {id(p) for g in opt.param_groups for p in g["params"]}
    assert not any(id(named[n]) in opt_ids for n in report["frozen_shared_names"])
    batch = po.collate_preference_batch(sample_records())
    for _ in range(3):
        po.run_pref_step(model, opt, batch, objective="simpo")
    assert po.verify_freeze_invariants(model, report) is True


def test_run_pref_step_dpo_telemetry_and_ref_requirement():
    model = make_model(seed=17)
    records = sample_records()
    ref_c, ref_r = po.cache_reference_logprobs(model, records)
    opt, _ = po.build_muon_pref_optimizer(model, muon_lr=1e-3)
    batch = po.collate_preference_batch(records)
    with pytest.raises(ValueError, match="cache_reference_logprobs"):
        po.run_pref_step(model, opt, batch, objective="dpo")
    tele = po.run_pref_step(model, opt, batch, objective="dpo", ref_c_sum=ref_c, ref_r_sum=ref_r)
    assert tele["objective"] == "dpo" and tele["finite"]
    assert tele["loss"] == pytest.approx(math.log(2.0), abs=1e-5) or tele["loss"] < math.log(2.0) + 1e-5
    json.dumps(tele)


def test_run_pref_step_simpo_decreases_on_separable_toy():
    model = make_model(seed=18)
    records = [
        make_record(f"s{i}", [5 + i], [10, 11, STOP], [20, 21, STOP]) for i in range(8)
    ]
    opt, report = po.build_muon_pref_optimizer(model, muon_lr=0.02)
    batch = po.collate_preference_batch(records)
    losses = []
    for _ in range(5):
        tele = po.run_pref_step(model, opt, batch, objective="simpo")
        losses.append(tele["loss"])
        json.dumps(tele)
    assert all(math.isfinite(x) for x in losses)
    assert losses[-1] < losses[0]
    assert po.verify_freeze_invariants(model, report) is True


def test_train_preferences_logs_optim_step_share_and_evaluates_heldout(tmp_path):
    model = make_model(seed=31)
    records = [make_record(f"p{i}", [5 + i], [10, 11, STOP], [20, 21, STOP]) for i in range(8)]
    eval_recs = records[:4]
    res = po.train_preferences(
        model,
        records,
        eval_records=eval_recs,
        steps=4,
        batch_size=4,
        objective="simpo",
        muon_lr=0.01,
        checkpoint_dir=tmp_path / "ckpts",
        save_every=2,
        seed=7,
    )
    assert res["steps_completed"] == 4 and len(res["history"]) == 4
    summary = res["optimizer_summary"]
    assert summary["optim_steps"] == 4
    assert 0.0 <= summary["optim_step_share"] <= 1.0
    assert summary["optim_seconds"] >= 0.0 and summary["train_seconds"] > 0.0
    assert res["eval_before"]["n_pairs"] == 4 and res["eval_after"]["n_pairs"] == 4
    assert res["eval_after"]["margin_mean"] > res["eval_before"]["margin_mean"]
    assert (tmp_path / "ckpts" / "step_000002.pt").is_file()
    assert (tmp_path / "ckpts" / "step_000004.pt").is_file()
    json.dumps(res)


def test_train_preferences_checkpoint_resume_matches_uninterrupted_run(tmp_path):
    records = [make_record(f"r{i}", [5 + i], [10, 11, STOP], [20, 21, STOP]) for i in range(8)]
    # 1. Uninterrupted 4-step reference run
    m_full = make_model(seed=42)
    res_full = po.train_preferences(
        m_full, records, steps=4, batch_size=4, objective="simpo", muon_lr=0.005, seed=11,
    )
    # 2. Split 2 + 2 run with atomic checkpoint save/resume (including Muon buf + AdamW 1D state)
    m_part = make_model(seed=42)
    res_p1 = po.train_preferences(
        m_part, records, steps=2, batch_size=4, objective="simpo", muon_lr=0.005,
        checkpoint_dir=tmp_path / "resume_ckpts", save_every=2, seed=11,
    )
    ckpt_2 = Path(res_p1["last_checkpoint"])
    assert ckpt_2.name == "step_000002.pt"

    m_resumed = make_model(seed=999)  # intentionally different initial weights before load
    res_p2 = po.train_preferences(
        m_resumed, records, steps=4, batch_size=4, objective="simpo", muon_lr=0.005,
        resume_from=ckpt_2, seed=11,
    )
    assert res_p2["resumed_from_step"] == 2
    assert res_p2["optimizer_summary"]["optim_steps"] == 4
    assert len(res_p2["history"]) == 2
    assert res_p2["history"][-1]["loss"] == pytest.approx(res_full["history"][-1]["loss"], abs=1e-6)
    for (n1, p1), (n2, p2) in zip(m_full.named_parameters(), m_resumed.named_parameters(), strict=True):
        assert n1 == n2
        torch.testing.assert_close(p2.detach(), p1.detach(), rtol=0.0, atol=1e-6)
    assert po.verify_freeze_invariants(m_resumed, res_p2["routing_report"]) is True


def test_end_to_end_roundtrip_and_cli(tmp_path):
    records = sample_records()[:2]
    path = tmp_path / "pairs.jsonl"
    sha = pr.write_records(path, records)
    back = pr.read_records(path, expect_sha256=sha)
    assert back == records
    model = make_model(seed=19).eval()
    c_sum, _, _, r_sum, _, _ = po.batched_branch_logprobs(
        model, po.collate_preference_batch(back)
    )
    assert torch.isfinite(c_sum).all() and torch.isfinite(r_sum).all()

    proc = subprocess.run(
        [sys.executable, str(HERE / "pref_optim.py"), "--check-records", str(path)],
        capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    stats = json.loads(proc.stdout)
    assert stats["schema"] == "preference-pair-v1"
    assert stats["pairs"] == 2
    assert stats["chosen_scored_tokens"]["total"] == sum(len(r["chosen_actions"]) for r in records)
    assert stats["rejected_scored_tokens"]["total"] == sum(len(r["rejected_actions"]) for r in records)


def _bench_records(rng: random.Random, n_pairs, vocab=256):
    out = []
    for i in range(n_pairs):
        pool = [t for t in range(4, vocab) if t != STOP]
        prompt = [rng.choice(pool) for _ in range(rng.randint(2, 4))]
        chosen = [rng.choice(pool) for _ in range(rng.randint(1, 3))] + [STOP]
        rejected = [rng.choice(pool) for _ in range(rng.randint(1, 3))] + [STOP]
        if chosen == rejected:
            rejected = [pool[0], STOP]
        suffix = [rng.choice(pool)] if rng.random() < 0.5 else []
        out.append(make_record(f"b{i}", prompt, chosen + suffix, rejected + suffix))
    return out


def test_batched_speed_benchmark_cpu():
    torch.manual_seed(37000)
    model = TinyCausalLM(vocab=256, d=128, ff=64, layers=2, max_len=64).eval()
    rng = random.Random(37000)
    batches = [_bench_records(rng, 16) for _ in range(10)]
    collated = [po.collate_preference_batch(b, pad_id=0) for b in batches]

    def naive(records):
        sums = []
        for rec in records:
            for which in ("chosen", "rejected"):
                ids, mask = pr.branch_ids_and_mask(rec, which)
                sums.append(float(unbatched_branch(model, rec, which)[0]))
        return sums

    def batched(batch):
        c_sum, _, _, r_sum, _, _ = po.batched_branch_logprobs(model, batch)
        out = []
        for i in range(c_sum.shape[0]):
            out.append(float(c_sum[i]))
            out.append(float(r_sum[i]))
        return out

    with torch.no_grad():
        _ = naive(batches[0][:2])  # warmup, untimed
        _ = batched(collated[0])
        t0 = time.perf_counter()
        before_out = [naive(b) for b in batches]
        before_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        after_out = [batched(b) for b in collated]
        after_s = time.perf_counter() - t0
    diffs = [
        abs(a - b)
        for row_a, row_b in zip(before_out, after_out)
        for a, b in zip(row_a, row_b)
    ]
    max_diff = max(diffs)
    print(
        f"BENCH pairs_per_batch=16 batches=10 before_s={before_s:.4f} "
        f"after_s={after_s:.4f} speedup={before_s / after_s:.2f}x max_abs_diff={max_diff:.3e}"
    )
    assert max_diff < 1e-5
    assert after_s < before_s
