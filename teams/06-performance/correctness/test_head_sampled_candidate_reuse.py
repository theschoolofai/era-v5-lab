"""Candidate IDs can be shared across sampled-loss microbatches in one step."""

import pytest
import torch
from head_v5 import head_sampled
from head_v5.embedding_head import KASCodec, KASHead
from head_v5.tst import bag_loss_sampled


def _head():
    generator = torch.Generator().manual_seed(20261211)
    rows = torch.randint(0, 256, (8, 32), dtype=torch.uint8, generator=generator)
    lengths = torch.randint(1, 33, (8,), generator=generator)
    return KASHead(rows, lengths, 4, KASCodec.onehot8192(), tok_dropout=0.0).train(), rows, lengths


def test_bag_sampled_reuses_explicit_candidates_across_microbatches(monkeypatch):
    head, rows, lengths = _head()
    q_probs = torch.full((len(rows),), 1.0 / len(rows))
    sample_calls = 0
    original_multinomial = torch.multinomial

    def counted_multinomial(*args, **kwargs):
        nonlocal sample_calls
        sample_calls += 1
        return original_multinomial(*args, **kwargs)

    monkeypatch.setattr(torch, "multinomial", counted_multinomial)
    generator = torch.Generator().manual_seed(20261212)
    cand = head_sampled.sample_candidates(q_probs, 4, generator)
    assert sample_calls == 1

    first_h = torch.randn(1, 2, head.in_features, generator=generator)
    second_h = torch.randn(1, 2, head.in_features, generator=generator)
    first_targets = torch.tensor([[[1, 2], [3, 4]]])
    second_targets = torch.tensor([[[4, 5], [6, 7]]])
    mask = torch.ones((1, 2), dtype=torch.bool)

    first = bag_loss_sampled(
        head, rows, lengths, first_h, first_targets, mask, q_probs, 4, cand=cand
    )
    second = bag_loss_sampled(
        head, rows, lengths, second_h, second_targets, mask, q_probs, 4, cand=cand
    )
    assert torch.isfinite(first) and torch.isfinite(second)
    assert sample_calls == 1, "explicit candidate reuse must not resample per microbatch"

    # A new optimizer step makes one new draw; the caller then passes it to
    # every loss call in that step.
    next_step_candidates = head_sampled.sample_candidates(q_probs, 4, generator)
    assert sample_calls == 2
    assert next_step_candidates.shape == cand.shape


def test_single_and_sparse_sampled_losses_accept_reused_candidates(monkeypatch):
    head, rows, lengths = _head()
    head_sampled.init_sparse_state(head)
    q_probs = torch.full((len(rows),), 1.0 / len(rows))
    cand = torch.tensor([0, 2, 4, 6])

    def unexpected_sample(*args, **kwargs):
        raise AssertionError("explicit candidates must bypass candidate resampling")

    monkeypatch.setattr(torch, "multinomial", unexpected_sample)
    h = torch.randn(2, head.in_features, requires_grad=True)
    targets = torch.tensor([1, 3])
    dense_loss = head_sampled.sampled_ce(
        head, rows, lengths, h, targets, q_probs, len(cand), cand=cand
    )
    sparse_loss = head_sampled.sampled_ce_sparse(
        head, rows, lengths, h, targets, q_probs, len(cand), cand=cand
    )
    assert torch.isfinite(dense_loss) and torch.isfinite(sparse_loss)


def test_reused_candidates_preserve_sampled_loss_and_gradients():
    head, rows, lengths = _head()
    q_probs = torch.full((len(rows),), 1.0 / len(rows))
    seed = 20261213
    cand = head_sampled.sample_candidates(
        q_probs, 4, torch.Generator().manual_seed(seed)
    )
    targets = torch.tensor([[[1, 2], [3, 4]]])
    mask = torch.ones((1, 2), dtype=torch.bool)
    hidden_a = torch.randn(1, 2, head.in_features, requires_grad=True)
    hidden_b = hidden_a.detach().clone().requires_grad_(True)

    loss_reused = bag_loss_sampled(
        head, rows, lengths, hidden_a, targets, mask, q_probs, 4, cand=cand
    )
    loss_default = bag_loss_sampled(
        head,
        rows,
        lengths,
        hidden_b,
        targets,
        mask,
        q_probs,
        4,
        generator=torch.Generator().manual_seed(seed),
    )
    torch.testing.assert_close(loss_reused, loss_default, rtol=0, atol=0)

    params = (head.W_out, head.beta, head.unigram, head.tok_u, head.tok_c)
    grads_reused = torch.autograd.grad(loss_reused, (hidden_a, *params))
    grads_default = torch.autograd.grad(loss_default, (hidden_b, *params))
    for actual, expected in zip(grads_reused, grads_default):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_candidate_length_must_match_importance_correction_count():
    head, rows, lengths = _head()
    q_probs = torch.full((len(rows),), 1.0 / len(rows))
    hidden = torch.randn(2, head.in_features)
    targets = torch.tensor([1, 3])
    with pytest.raises(ValueError, match="exactly m"):
        head_sampled.sampled_ce(
            head, rows, lengths, hidden, targets, q_probs, 4, cand=torch.tensor([0, 2])
        )
