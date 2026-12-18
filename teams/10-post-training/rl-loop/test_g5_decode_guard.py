"""g5_decode refuses the model features it does not reproduce: q/k norm, attention across earlier layers, n-gram memory.

g5_decode re-implements the attention arithmetic of week2.model.GQA and walks lm.blocks itself. check_supported
refused local-window, sink and gate attention, but not three other features of Team 5's model that the cached path
skips: `model.qk_norm` (GQA.forward normalises q and k before the scores), `model.cross_layer: dwa` (every block
reads a learned mix of earlier outputs, LanguageModel.depth_mix) and `model.ngram_memory` (an input-side table,
LanguageModel.ngram). With any of them on, Bundle.sample_many sampled every rollout from a different network than
the learner scores, with no refusal: parity against the full forward was 0.15 for qk_norm and 0.17 for dwa on a
tiny model where the supported case gives 1e-7.

Run:  python -m pytest -q teams/10-post-training/rl-loop/test_g5_decode_guard.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
_H5 = str(REPO / "teams" / "05-architecture" / "harness")
if _H5 not in sys.path:
    sys.path.append(_H5)  # after rl-loop: Team 5's harness has its own train.py

import g5_decode  # noqa: E402
from week2.model import LanguageModel  # noqa: E402


def make_model(seed: int = 801, **extra):
    torch.manual_seed(seed)
    spec = dict(
        n_embd=64, n_head=8, n_kv_head=2, n_layer=2, rope_theta=10000.0, rotary_fraction=0.5, norm_eps=1e-5,
        mtp=False, vocab_size=128, moe=dict(ffn_hidden=32, top_k=2, num_experts=4, num_shared=1, bias=False), **extra,
    )
    return LanguageModel(spec, torch.randint(256, (128, 4)), torch.full((128,), 4)).eval()


def test_the_supported_model_passes_and_matches_the_full_forward():
    lm = make_model()
    g5_decode.check_supported(lm)
    ids = torch.randint(0, 128, (2, 16))
    assert g5_decode.parity(lm, ids, split=6) < 1e-4


@pytest.mark.parametrize("feature, extra", [
    ("qk_norm", dict(qk_norm=True)),
    ("cross_layer dwa", dict(cross_layer="dwa")),
    ("ngram_memory", dict(ngram_memory=dict(n=2, buckets=256, dim=16))),
])
def test_an_unsupported_feature_is_refused_by_name(feature, extra):
    lm = make_model(**extra)
    with pytest.raises(NotImplementedError) as refused:
        g5_decode.check_supported(lm)
    assert feature.split()[0] in str(refused.value)


def test_sample_many_refuses_before_sampling():
    """Bundle.sample_many goes through g5_decode.sample_many; the refusal must come from the same check."""
    lm = make_model(qk_norm=True)
    with pytest.raises(NotImplementedError):
        g5_decode.sample_many(lm, [[1, 2, 3]], 1, 2, 1.0, torch.Generator().manual_seed(0), [0], 0, torch.device("cpu"))
