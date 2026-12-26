"""Regression tests for neutral HF generation kwargs, decode_context, and finite entropy in quant_rollout."""
from __future__ import annotations

import contextlib
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import quant_rollout as qr  # noqa: E402
from policy import completion_logprobs, hf_policy, neutral_generate_kwargs  # noqa: E402


def _llama_with_non_neutral_config(eos=5):
    torch.manual_seed(0)
    cfg = transformers.LlamaConfig(
        vocab_size=32,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=64,
        eos_token_id=eos,
        bos_token_id=None,
        pad_token_id=None,
        tie_word_embeddings=False,
    )
    model = transformers.LlamaForCausalLM(cfg).eval()
    model.generation_config.repetition_penalty = 1.6
    model.generation_config.top_k = 4
    model.generation_config.top_p = 0.7
    model.generation_config.min_p = 0.1
    model.generation_config.forced_eos_token_id = eos
    return model


def test_sample_hf_passes_neutral_kwargs_use_cache_and_enters_decode_context():
    captured = {}
    entered = []

    class SpyModel(torch.nn.Module):
        def generate(self, input_ids, **kw):
            captured.update(kw)
            if "logits_processor" in kw:
                kw["logits_processor"](input_ids, torch.zeros(input_ids.shape[0], 4))
            return torch.cat([input_ids, torch.ones((input_ids.shape[0], 1), dtype=torch.long)], dim=1)

    policy = hf_policy(SpyModel(), 1, "cpu")
    orig_with_model = policy.with_model

    def tracked_with_model(model):
        q = orig_with_model(model)

        @contextlib.contextmanager
        def ctx():
            entered.append(True)
            yield

        q.decode_context = ctx
        return q

    policy.with_model = tracked_with_model
    sampler = qr.QuantRolloutSampler(policy, "copy")
    sampler.sample([[0, 2]], 2, 1, 1.0, torch.Generator().manual_seed(3))

    expected = neutral_generate_kwargs(1.0)
    for k, v in expected.items():
        assert k in captured and captured[k] == v, f"mismatch for {k}: {captured.get(k)!r} != {v!r}"
    assert captured.get("use_cache") is True
    assert entered == [True]


def test_copy_matches_learner_logprobs_even_with_non_neutral_generation_config():
    prompts = [[1, 2, 3], [4, 5, 6, 7, 8]]
    policy = hf_policy(_llama_with_non_neutral_config(eos=5), 5, "cpu")
    sampler = qr.QuantRolloutSampler(policy, "copy")
    rolls = sampler.sample(prompts, 4, 8, 1.0, torch.Generator().manual_seed(7))
    for p, r in zip(prompts, rolls):
        with torch.no_grad():
            learner_lp = completion_logprobs(policy, r.seq, len(p))
        torch.testing.assert_close(r.rollout_lp[r.cmask], learner_lp[r.cmask], rtol=1e-4, atol=1e-4)
        assert (r.rollout_lp[~r.cmask] == 0).all()
    assert sampler.last["entropy"] > 0


def test_logprob_recorder_handles_neg_inf_logits_and_preserves_nonfinite_nan():
    rec = qr._LogprobRecorder()
    scores = torch.tensor(
        [
            [0.0, float("-inf"), 1.0],
            [float("-inf"), 2.0, float("-inf")],
            [0.0, float("nan"), 1.0],
            [0.0, float("inf"), 1.0],
            [float("-inf"), float("-inf"), float("-inf")],
        ]
    )
    rec(torch.zeros((5, 1), dtype=torch.long), scores)
    ent = rec.entropy[0]
    assert torch.isfinite(ent[:2]).all()
    probs = torch.softmax(scores[0], dim=-1)
    expected0 = -(probs[0] * probs[0].log() + probs[2] * probs[2].log())
    torch.testing.assert_close(ent[0], expected0)
    torch.testing.assert_close(ent[1], torch.tensor(0.0))
    assert torch.isnan(ent[2:]).all(), f"expected NaN on corrupt rows, got {ent[2:]}"
