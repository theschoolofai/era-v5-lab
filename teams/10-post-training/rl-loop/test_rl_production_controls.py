"""Opt-in Stage 3 RLVR production controls: fp32_lm_head, hidden_cfa_lambda, rescreen_every and the
rl_job_v1 flags that forward them. Default off must be exact invariance (state identity and generated
job config); each control is exercised end to end on tiny CPU fixtures only.

    python -m pytest teams/10-post-training/rl-loop/test_rl_production_controls.py -q
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest
import torch
import yaml
from torch import nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "capstone"))

import capability_gate  # noqa: E402
import policy as P  # noqa: E402
import tasks  # noqa: E402
import train  # noqa: E402

PROTOCOL = {"test_fixture": True}
NAMED = [("w", torch.zeros(2, 2))]


def cfg_for(out: Path, steps: int = 2, **train_kw) -> dict:
    cfg = yaml.safe_load((HERE / "config" / "smoke_objective_v1.yaml").read_text())
    cfg["out_dir"] = str(out)
    cfg["verbose"] = False
    base = dict(steps=steps, eval_every=steps, state_every=steps, state_dir=str(out / "state"), ppo_epochs=1)
    base.update(train_kw)
    cfg["train"].update(base)
    return cfg


class _TinySplit(nn.Module):
    """Toy trunk with a Linear head: hidden(ids, mask) then head(h), the split-head policy shape."""

    def __init__(self, vocab: int = 20, d: int = 8):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.mix = nn.Linear(d, d)
        self.head = nn.Linear(d, vocab)

    def hidden(self, ids, valid=None):
        return torch.tanh(self.mix(self.emb(ids)))

    def forward(self, ids, valid=None):
        return self.head(self.hidden(ids, valid))


# ---------------------------------------------------------------- identity and gate

def test_default_off_state_identity_is_exactly_the_legacy_one():
    cfg = cfg_for(Path("unused"), steps=2)
    base = train.state_identity(cfg, NAMED, protocol=PROTOCOL)
    for off in ({"fp32_lm_head": False}, {"hidden_cfa_lambda": 0.0}, {"rescreen_every": 0},
                {"fp32_lm_head": False, "hidden_cfa_lambda": 0.0, "rescreen_every": 0,
                 "hidden_cfa_anchors": 64, "hidden_cfa_seq_len": 32, "hidden_cfa_batch": 4,
                 "hidden_cfa_seed": 42000}):
        cfg2 = copy.deepcopy(cfg)
        cfg2["train"].update(off)
        assert train.state_identity(cfg2, NAMED, protocol=PROTOCOL) == base, off
    for key in ("fp32_lm_head", "hidden_cfa_lambda", "rescreen_every"):
        assert key not in base["train"]


def test_enabled_controls_change_the_state_identity():
    cfg = cfg_for(Path("unused"), steps=2)
    base = train.state_identity(cfg, NAMED, protocol=PROTOCOL)
    cases = [({"fp32_lm_head": True}, "fp32_lm_head", True),
             ({"hidden_cfa_lambda": 2.0}, "hidden_cfa_lambda", 2.0),
             ({"rescreen_every": 3}, "rescreen_every", 3)]
    for kw, key, value in cases:
        cfg2 = copy.deepcopy(cfg)
        cfg2["train"].update(kw)
        ident = train.state_identity(cfg2, NAMED, protocol=PROTOCOL)
        assert ident != base and ident["train"][key] == value


def test_capability_gate_allows_the_new_keys_and_refuses_bad_values():
    cfg = cfg_for(Path("unused"), steps=1)
    cfg["train"].update(fp32_lm_head=True, hidden_cfa_lambda=1.5, hidden_cfa_anchors=8,
                        hidden_cfa_seq_len=4, hidden_cfa_batch=2, hidden_cfa_seed=7, rescreen_every=2)
    assert capability_gate.check_capabilities(cfg) == "single_turn_sync"
    for bad in ({"hidden_cfa_lambda": -0.1}, {"hidden_cfa_lambda": float("nan")},
                {"hidden_cfa_anchors": 0}, {"rescreen_every": -1}, {"fp32_lm_head": "yes"}):
        cfg2 = copy.deepcopy(cfg)
        cfg2["train"].update(bad)
        with pytest.raises(capability_gate.CapabilityError):
            capability_gate.check_capabilities(cfg2)


# ---------------------------------------------------------------- fp32_lm_head

def test_fp32_lm_head_matches_direct_fp32_matmul_under_bf16_autocast():
    torch.manual_seed(11)
    m = _TinySplit()
    m.head.to(torch.bfloat16)  # stored head weights stay bf16; the fp32 path must not mutate them
    head_before = m.head.weight.detach().clone()
    pol = P.module_policy(m, split_head=True, fp32_lm_head=True)
    pol.amp_dtype = torch.bfloat16
    seq = torch.randint(0, 20, (2, 9))
    plen = 4
    with torch.no_grad():
        # trunk stays bf16: hidden computed under bf16 autocast; head then in exact fp32
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            h_bf16 = m.hidden(seq, torch.ones_like(seq, dtype=torch.bool))[:, plen - 1:-1, :]
        assert h_bf16.dtype == torch.bfloat16
        expected_logits = F.linear(h_bf16.float(), m.head.weight.float(), m.head.bias.float())
        expected_lp = P.token_logprobs(expected_logits, seq[:, plen:])
        lp = P.completion_logprobs(pol, seq, plen)
        logits = pol.completion_logits(seq, plen)
    torch.testing.assert_close(lp.float(), expected_lp, rtol=0, atol=1e-6)
    torch.testing.assert_close(logits.float(), expected_logits, rtol=0, atol=1e-6)
    assert m.head.weight.dtype == torch.bfloat16
    assert torch.equal(m.head.weight.detach(), head_before)


def test_fp32_lm_head_split_head_falls_back_to_lm_head_when_no_head_attr():
    class _SplitLmHeadOnly(nn.Module):
        def __init__(self, vocab: int = 20, d: int = 8):
            super().__init__()
            self.emb = nn.Embedding(vocab, d)
            self.mix = nn.Linear(d, d)
            self.lm_head = nn.Linear(d, vocab, bias=False)

        def hidden(self, ids, valid=None):
            return torch.tanh(self.mix(self.emb(ids)))

        def forward(self, ids, valid=None):
            return self.lm_head(self.hidden(ids, valid))

    torch.manual_seed(17)
    m = _SplitLmHeadOnly().to(torch.bfloat16)
    pol = P.Policy(
        m,
        lambda mod, ids, mask: mod(ids, mask),
        eos_id=None,
        device="cpu",
        hidden=lambda mod, ids, mask: mod.hidden(ids, mask),
        head=lambda mod, h: mod.lm_head(h),
        fp32_lm_head=True,
    )
    pol.amp_dtype = torch.bfloat16
    seq = torch.randint(0, 20, (2, 8))
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        lp = P.completion_logprobs(pol, seq, 4)
        lp.sum().backward()
    assert lp.dtype == torch.float32
    assert m.lm_head.weight.dtype == torch.bfloat16
    assert all(p.grad is not None and float(p.grad.abs().sum().item()) > 0.0 for p in m.parameters())


def test_fp32_lm_head_off_is_the_historical_bf16_head_path():
    torch.manual_seed(11)
    m = _TinySplit()
    pol = P.module_policy(m, split_head=True, fp32_lm_head=False)
    pol.amp_dtype = torch.bfloat16
    seq = torch.randint(0, 20, (2, 9))
    plen = 4
    with torch.no_grad():
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            h = m.hidden(seq, None)[:, plen - 1:-1, :]
            # completion_logprobs flattens positions before the head in its no-grad chunked path; the bf16
            # matmul rounding depends on that shape, so the expected value uses the same flattened shape
            expected = P.token_logprobs(
                m.head(h.reshape(-1, h.shape[-1])).reshape(h.shape[0], h.shape[1], -1).float(), seq[:, plen:])
        lp = P.completion_logprobs(pol, seq, plen)
    torch.testing.assert_close(lp.float(), expected, rtol=0, atol=1e-6)


def test_fp32_lm_head_hf_policy_matches_backbone_plus_fp32_head():
    from transformers import OlmoeConfig, OlmoeForCausalLM  # noqa: PLC0415
    torch.manual_seed(3)
    cfgm = OlmoeConfig(vocab_size=16, hidden_size=32, intermediate_size=32, num_hidden_layers=2,
                       num_attention_heads=4, num_key_value_heads=4, num_experts=4, num_experts_per_tok=2,
                       max_position_embeddings=64, eos_token_id=None, bos_token_id=None, pad_token_id=None)
    model = OlmoeForCausalLM(cfgm)
    pol = P.hf_policy(model, None, "cpu", fp32_lm_head=True)
    pol.amp_dtype = torch.bfloat16
    seq = torch.randint(0, 16, (2, 7))
    plen = 3
    with torch.no_grad():
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            h = model.model(input_ids=seq, attention_mask=torch.ones_like(seq)).last_hidden_state[:, plen - 1:-1, :]
        head = model.get_output_embeddings()
        expected = P.token_logprobs(
            F.linear(h.float(), head.weight.float(), head.bias.float() if head.bias is not None else None),
            seq[:, plen:])
        lp = P.completion_logprobs(pol, seq, plen)
    torch.testing.assert_close(lp.float(), expected, rtol=0, atol=1e-5)


def test_hidden_states_extraction_for_split_plain_and_hf_policies():
    torch.manual_seed(1)
    m = _TinySplit()
    seq = torch.randint(0, 20, (3, 6))
    split = P.module_policy(m, split_head=True)
    plain = P.module_policy(_TinySplit(), split_head=False)
    assert split.hidden_states(seq).shape == (3, 6, 8)   # via the hidden callable
    assert plain.hidden_states(seq).shape == (3, 6, 8)   # via model.hidden(ids, mask)
    with pytest.raises(TypeError, match="hidden-state"):
        P.module_policy(nn.Linear(2, 2), split_head=False).hidden_states(torch.tensor([[0, 1]]))


# ---------------------------------------------------------------- hidden_cfa

def test_hidden_cfa_cache_is_tensors_only_and_loss_responds_to_weight_motion():
    torch.manual_seed(5)
    m = _TinySplit()
    pol = P.module_policy(m, split_head=True)
    cache = train.build_hidden_cfa_cache(pol, anchors=8, seq_len=5, seed=99)
    anchor_ids, h_star = cache
    assert isinstance(anchor_ids, torch.Tensor) and isinstance(h_star, torch.Tensor)
    assert not any(isinstance(x, nn.Module) for x in cache)  # no second model copy is retained
    assert anchor_ids.shape == (8, 5) and h_star.shape == (8, 5, 8)
    m.zero_grad(set_to_none=True)
    loss0 = train.hidden_cfa_backward(pol, cache, lam=2.0, batch=4, seed=123)
    assert loss0 == pytest.approx(0.0, abs=1e-7)  # same weights as the cache: exact anchor match
    with torch.no_grad():
        m.mix.weight.add_(0.25)
    m.zero_grad(set_to_none=True)
    loss1 = train.hidden_cfa_backward(pol, cache, lam=2.0, batch=8, seed=123)
    assert loss1 > 0.0
    assert m.mix.weight.grad is not None and float(m.mix.weight.grad.abs().sum()) > 0.0
    with pytest.raises(ValueError, match="hidden_cfa_lambda"):
        train.hidden_cfa_backward(pol, cache, lam=-1.0, batch=2, seed=1)


def test_hidden_cfa_end_to_end_logs_loss_and_keeps_no_reference_model(tmp_path):
    cfg = cfg_for(tmp_path / "cfa", steps=3, ppo_epochs=2, hidden_cfa_lambda=2.0,
                  hidden_cfa_anchors=8, hidden_cfa_seq_len=4, hidden_cfa_batch=2, hidden_cfa_seed=42000)
    summary = train.train(cfg)
    assert summary["hidden_cfa"]["lambda"] == 2.0
    assert summary["hidden_cfa"]["extra_model_copies"] == 0
    rows = [json.loads(x) for x in (tmp_path / "cfa" / "metrics.jsonl").read_text().splitlines()]
    assert rows and all("hidden_cfa_loss" in r for r in rows)
    assert any(r["hidden_cfa_loss"] > 0.0 for r in rows)  # nonzero once the weights have moved


def test_default_off_metrics_carry_no_new_keys(tmp_path):
    cfg = cfg_for(tmp_path / "plain", steps=1)
    summary = train.train(cfg)
    assert "hidden_cfa" not in summary and "fp32_lm_head" not in summary and "rescreen_every" not in summary
    rows = [json.loads(x) for x in (tmp_path / "plain" / "metrics.jsonl").read_text().splitlines()]
    assert rows and all("hidden_cfa_loss" not in r and "rescreen_mixed" not in r for r in rows)


def test_fp32_lm_head_end_to_end_summary(tmp_path):
    cfg = cfg_for(tmp_path / "fp32", steps=1, fp32_lm_head=True)
    summary = train.train(cfg)
    assert summary["fp32_lm_head"] is True


# ---------------------------------------------------------------- rescreen_every

def test_rescreen_refreshes_train_from_full_pool_and_never_touches_heldout(tmp_path, monkeypatch):
    cfg = cfg_for(tmp_path / "rescreen", steps=2, prompts_per_step=8, ppo_epochs=1,
                  rescreen_every=1, screen={"n": 16, "k": 8, "min_mixed": 1})
    cfg["task"].update(n_train=64, n_heldout=16, seed=7)
    seen: dict = {}
    real_evaluate = train.evaluate

    def spy_evaluate(sampler, task, prompts, *args, **kw):
        seen["train"] = [list(p) for p in task.train]
        seen["heldout"] = [list(p) for p in task.heldout]
        return real_evaluate(sampler, task, prompts, *args, **kw)

    monkeypatch.setattr(train, "evaluate", spy_evaluate)
    summary = train.train(cfg)
    assert summary["rescreen_every"] == 1
    toy = tasks.ToyTask(**{k: v for k, v in cfg["task"].items() if k not in ("kind", "seed")}, seed=7)
    assert seen["heldout"] == toy.heldout  # held-out prompts are never screened or replaced
    screen = json.loads((tmp_path / "rescreen" / "screen.json").read_text())
    rows = [json.loads(x) for x in (tmp_path / "rescreen" / "metrics.jsonl").read_text().splitlines()]
    assert all("rescreen_mixed" in r for r in rows)
    # refreshed cohort comes from the full 64-prompt pool (the initial screen only saw 16 candidates)
    assert len(seen["train"]) == rows[-1]["rescreen_mixed"] > screen["mixed"]
    assert all(p in toy.train for p in seen["train"])


# ---------------------------------------------------------------- rl_job_v1 wiring

def _job_args(tmp_path, *extra):
    import rl_job_v1 as job  # noqa: PLC0415
    argv = ["--g5-root", "g", "--run-folder", "r", "--tokenizer", "t", "--byte-table", "b",
            "--rl-tasks", "cc.jsonl", "--train-pool", "tp", "--heldout-pool", "hp",
            "--device", "cpu", "--out", str(tmp_path), *extra]
    return job.parse_args(argv)


def test_rl_job_flags_omit_new_keys_when_off_and_write_them_when_on(tmp_path):
    import rl_job_v1 as job  # noqa: PLC0415
    import yaml as _yaml  # noqa: PLC0415
    new_keys = ("freeze_shared_experts", "fp32_lm_head", "hidden_cfa_lambda", "rescreen_every")
    path = job.write_train_config(_job_args(tmp_path), tmp_path, None, None, 1234.0, 64)
    default_bytes = path.read_bytes()
    t = _yaml.safe_load(default_bytes)["train"]
    assert all(k not in t for k in new_keys)
    assert all(k.encode() not in default_bytes for k in new_keys)
    t2 = _yaml.safe_load(job.write_train_config(
        _job_args(tmp_path, "--hidden-cfa-lambda", "0.0", "--rescreen-every", "0"),
        tmp_path, None, None, 1234.0, 64).read_text())["train"]
    assert all(k not in t2 for k in new_keys)  # explicitly default values stay byte-identical to omitted

    a = _job_args(tmp_path, "--freeze-shared-experts", "--fp32-lm-head",
                  "--hidden-cfa-lambda", "2.0", "--rescreen-every", "3")
    t3 = _yaml.safe_load(job.write_train_config(a, tmp_path, None, None, 1234.0, 64).read_text())["train"]
    assert t3["freeze_shared_experts"] is True and t3["fp32_lm_head"] is True
    assert t3["hidden_cfa_lambda"] == 2.0 and t3["rescreen_every"] == 3
    with pytest.raises(SystemExit):
        _job_args(tmp_path, "--hidden-cfa-lambda", "-1.0")
    with pytest.raises(SystemExit):
        _job_args(tmp_path, "--rescreen-every", "-1")
