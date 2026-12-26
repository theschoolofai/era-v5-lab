"""Tests for VLLMSampler mamba_ssm_cache_dtype forwarding and sample() unpacking parity.

Run: python -m pytest teams/10-post-training/rl-loop/test_vllm_sampler_mamba_cache.py -q -p no:cacheprovider
"""
from __future__ import annotations

import math
import sys
import types
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import rollout  # noqa: E402


def _fake_vllm(monkeypatch):
    seen: list[dict] = []

    class FakeLLM:
        def __init__(self, **kw):
            seen.append(dict(kw))

    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(LLM=FakeLLM))
    return seen


def test_default_omits_mamba_ssm_cache_dtype_for_backward_compat(monkeypatch):
    seen = _fake_vllm(monkeypatch)
    sampler = rollout.VLLMSampler("fake-model", seed=7)
    assert sampler.mamba_ssm_cache_dtype is None
    assert len(seen) == 1
    assert "mamba_ssm_cache_dtype" not in seen[0]
    assert seen[0]["model"] == "fake-model"
    assert seen[0]["seed"] == 7


@pytest.mark.parametrize("cache_dtype", ["auto", "float32", "float16", "bfloat16", "fp8", "int8"])
def test_valid_mamba_ssm_cache_dtype_forwarded_to_llm(monkeypatch, cache_dtype):
    seen = _fake_vllm(monkeypatch)
    cfg_vllm = {"gpu_memory_utilization": 0.4, "mamba_ssm_cache_dtype": cache_dtype}
    sampler = rollout.VLLMSampler("hybrid-deltanet-moe", seed=3, **cfg_vllm)
    assert sampler.mamba_ssm_cache_dtype == cache_dtype
    assert len(seen) == 1
    assert seen[0]["mamba_ssm_cache_dtype"] == cache_dtype
    assert seen[0]["gpu_memory_utilization"] == 0.4


@pytest.mark.parametrize("bad", ["", "fp32", "FLOAT32", 32, True])
def test_invalid_mamba_ssm_cache_dtype_rejected_before_llm_init(monkeypatch, bad):
    seen = _fake_vllm(monkeypatch)
    with pytest.raises(ValueError, match="mamba_ssm_cache_dtype"):
        rollout.VLLMSampler("hybrid-deltanet-moe", mamba_ssm_cache_dtype=bad)  # type: ignore[arg-type]
    assert seen == []


def test_sample_rejects_non_finite_and_missing_logprobs_and_matches_exact_tensors(monkeypatch):
    class _Lp:
        __slots__ = ("logprob",)

        def __init__(self, v):
            self.logprob = v

    class _Comp:
        def __init__(self, ids, lps, finish, stop_reason=None):
            self.token_ids = ids
            self.logprobs = lps
            self.finish_reason = finish
            self.stop_reason = stop_reason

    class _Out:
        def __init__(self, prompt, comps):
            self.prompt_token_ids = prompt
            self.outputs = comps

    class _SP:
        def __init__(self, **kw):
            self.kw = kw

    script_holder = {}

    class _LLM:
        def generate(self, reqs, sp, use_tqdm=False):
            return script_holder["fn"](reqs, sp)

    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(SamplingParams=_SP))
    s = object.__new__(rollout.VLLMSampler)
    s.llm, s.sleep_mode, s.max_model_len = _LLM(), False, 8
    s.eos_id, s.pad_id, s.device, s.sync_path = None, 0, "cpu", None
    s.bind(eos_id=99, pad_id=0, device="cpu")

    # Non-finite logprob after stop_id is still rejected (full completion checked)
    script_holder["fn"] = lambda reqs, sp: [
        _Out([1, 2], [
            _Comp([10, 99, 11], [{10: _Lp(-0.1)}, {99: _Lp(-0.2)}, {11: _Lp(math.nan)}], "stop", 99)
        ])
    ]
    with pytest.raises(rollout.RolloutIntegrityError, match="position 2: non-finite"):
        s.sample([[1, 2]], k=1, max_new=4, temperature=1.0)

    # Missing sampled token key reports exact position
    script_holder["fn"] = lambda reqs, sp: [
        _Out([1, 2], [
            _Comp([10, 11], [{10: _Lp(-0.1)}, {12: _Lp(-0.2)}], "length")
        ])
    ]
    with pytest.raises(rollout.RolloutIntegrityError, match="position 1: no log-probability"):
        s.sample([[1, 2]], k=1, max_new=2, temperature=1.0)

    # Context cut + stop + length exact tensors
    script_holder["fn"] = lambda reqs, sp: [
        _Out([1, 2, 3, 4, 5], [
            _Comp([10, 99, 11], [{10: _Lp(-0.25)}, {99: _Lp(-0.5)}, {11: _Lp(-0.75)}], "stop", 99),
            _Comp([20, 21, 22], [{20: _Lp(-0.1)}, {21: _Lp(-0.2)}, {22: _Lp(-0.3)}], "length"),
        ])
    ]
    out = s.sample([[1, 2, 3, 4, 5]], k=2, max_new=4, temperature=1.0)
    assert len(out) == 1
    r = out[0]
    assert r.reasons == ["stop", "context"]
    assert r.seq.tolist() == [[1, 2, 3, 4, 5, 10, 99, 0, 0], [1, 2, 3, 4, 5, 20, 21, 22, 0]]
    assert r.cmask.tolist() == [[True, True, False, False], [True, True, True, False]]
    assert torch.allclose(r.rollout_lp, torch.tensor([[-0.25, -0.5, 0.0, 0.0], [-0.1, -0.2, -0.3, 0.0]]))
