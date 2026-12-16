"""Exercise sampler correction before the trainer chunks an uneven group."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grpo
import test_rl_loop as loop

parametrize = pytest.mark.parametrize


@parametrize("algo", grpo.ALGOS)
@parametrize("side", ["trainer", "sampler"])
def test_tis_ignores_nonfinite_padding(algo, side):
    mask = torch.tensor([[True, True, False], [True, False, False]])
    old = torch.full(mask.shape, -1.)
    rollout = torch.full_like(old, -1.25)
    expected = grpo.mismatch(old, rollout, mask)
    weights = grpo.tis_weights(old, rollout, mask, algo, 2.)
    (old if side == "trainer" else rollout)[~mask] = torch.tensor([torch.nan, torch.inf, -torch.inf])
    actual = grpo.tis_weights(old, rollout, mask, algo, 2.)
    assert torch.equal(actual, weights)
    assert grpo.mismatch(old, rollout, mask) == expected


@parametrize("bad", [torch.nan, torch.inf, -torch.inf])
@parametrize("algo", grpo.ALGOS)
def test_bad_real_sampler_token_is_not_clipped_into_a_valid_weight(bad, algo):
    old = torch.full((2, 3), -1.)
    mask = torch.ones_like(old, dtype=torch.bool)
    rollout = old.clone()
    rollout[1, 1] = bad
    w = grpo.tis_weights(old, rollout, mask, algo, 2.)
    assert not torch.isfinite(w).all()
    with pytest.raises(ValueError, match="non-finite"):
        grpo.policy_loss(old, old, torch.tensor([1., -1.]), mask, algo, 0.0003, is_weight=w)


def test_gspo_tis_padding_preserves_chunked_backward():
    model, pol, seq, mask, adv, old, ref, plen = loop._uneven_group()
    rollout = old - 0.1

    def run():
        w = grpo.tis_weights(old, rollout, mask, "gspo", 2.)
        model.zero_grad(set_to_none=True)
        loss, stats = loop.train.backward_group(pol, (seq, mask, adv, old, ref, plen, w),
                                                "gspo", 0.0003, 0.1, 1, 2)
        return loss, stats, {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}

    clean = run()
    rollout[~mask] = torch.nan
    padded = run()
    assert clean[:2] == padded[:2]
    assert clean[2] and clean[2].keys() == padded[2].keys()
    for name, grad in clean[2].items():
        assert torch.isfinite(grad).all() and torch.equal(grad, padded[2][name]), name


@parametrize("bad", [torch.nan, torch.inf, -torch.inf, -1000.])
def test_invalid_sampler_gap_cannot_evade_the_mismatch_limit(bad):
    old = torch.full((2, 3), -1.)
    rollout = old.clone()
    rollout[0, 0] = bad
    with pytest.raises(ValueError, match="non-finite"):
        grpo.mismatch(old, rollout, torch.ones_like(old, dtype=torch.bool))
