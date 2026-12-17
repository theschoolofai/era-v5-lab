"""Issue #1888: one sparse update per optimizer step; save/restore sparse moments."""
from __future__ import annotations

import torch
from head_v5 import head_sampled
from head_v5.embedding_head import KASCodec, KASHead


def _head(vocab=8, width=4, seed=1888):
    g = torch.Generator().manual_seed(seed)
    rows = torch.randint(0, 256, (vocab, 32), dtype=torch.uint8, generator=g)
    lengths = torch.randint(1, 33, (vocab,), generator=g)
    head = KASHead(rows, lengths, width, KASCodec.onehot8192(), tok_dropout=0.0).train()
    head_sampled.init_sparse_state(head)
    return head, rows, lengths


def test_two_microbatches_one_sparse_apply_increments_n_row_once():
    head, rows, lengths = _head()
    q_probs = torch.full((len(rows),), 1 / len(rows))
    cand = torch.tensor([1, 2, 3])
    lr = 1e-3
    for targets in (torch.tensor([3, 4]), torch.tensor([4, 5])):
        h = torch.randn(2, head.in_features, requires_grad=True)
        loss = head_sampled.sampled_ce_multi(
            head, rows, lengths, [(h, targets, 1.0)], q_probs, m=len(cand),
            sparse=True, cand=cand,
        )
        loss.backward()
    assert len(head._pending) == 2
    head_sampled.sparse_apply(head, lr=lr)
    assert head._pending == []
    # Shared candidate/target rows must see one optimizer step, not two.
    for i in (1, 2, 3, 4, 5):
        assert int(head._n_row[i]) == 1, f"row {i} n_row={int(head._n_row[i])}"


def test_merged_apply_matches_single_pending_with_summed_grads():
    """Two pending entries with the same U: merge+one step == one pending with summed grads."""
    head_a, rows, lengths = _head()
    head_b, _, _ = _head()
    with torch.no_grad():
        head_b.tok_u.copy_(head_a.tok_u)
        head_b.unigram.copy_(head_a.unigram)
    q_probs = torch.full((len(rows),), 1 / len(rows))
    cand = torch.tensor([1, 2])
    targets = torch.tensor([3, 4], dtype=torch.long)
    h1 = torch.randn(2, head_a.in_features, requires_grad=True)
    h2 = torch.randn(2, head_a.in_features, requires_grad=True)

    for h in (h1, h2):
        loss = head_sampled.sampled_ce_multi(
            head_a, rows, lengths, [(h, targets, 1.0)], q_probs, m=len(cand),
            sparse=True, cand=cand,
        )
        loss.backward()
    # Build one pending on head_b with summed grads from head_a's two pendings.
    U0, tu0, un0, act0 = head_a._pending[0]
    U1, tu1, un1, act1 = head_a._pending[1]
    assert torch.equal(U0, U1)
    tu = head_b.tok_u.data[U0].detach().clone().requires_grad_(True)
    un = head_b.unigram.data[U0].detach().clone().requires_grad_(True)
    tu.grad = tu0.grad + tu1.grad
    un.grad = un0.grad + un1.grad
    head_b._pending = [(U0, tu, un, act0 | act1)]
    head_sampled.sparse_apply(head_a, lr=1e-3)
    head_sampled.sparse_apply(head_b, lr=1e-3)
    torch.testing.assert_close(head_a.tok_u, head_b.tok_u, rtol=0, atol=0)
    torch.testing.assert_close(head_a.unigram, head_b.unigram, rtol=0, atol=0)
    torch.testing.assert_close(head_a._n_row, head_b._n_row, rtol=0, atol=0)
    torch.testing.assert_close(head_a._v_tu, head_b._v_tu, rtol=0, atol=0)
    torch.testing.assert_close(head_a._v_un, head_b._v_un, rtol=0, atol=0)


def test_sparse_state_save_restore_next_step_bit_identical():
    head, rows, lengths = _head()
    q_probs = torch.full((len(rows),), 1 / len(rows))
    cand = torch.tensor([1, 2])
    targets = torch.tensor([3, 4], dtype=torch.long)
    h0 = torch.randn(2, head.in_features, requires_grad=True)
    loss = head_sampled.sampled_ce_multi(
        head, rows, lengths, [(h0, targets, 1.0)], q_probs, m=len(cand),
        sparse=True, cand=cand,
    )
    loss.backward()
    head_sampled.sparse_apply(head, lr=1e-3)
    weights = (head.tok_u.detach().clone(), head.unigram.detach().clone())
    sparse = head_sampled.sparse_state_dict(head)

    h1 = torch.randn(2, head.in_features, requires_grad=True)
    loss = head_sampled.sampled_ce_multi(
        head, rows, lengths, [(h1, targets, 1.0)], q_probs, m=len(cand),
        sparse=True, cand=cand,
    )
    loss.backward()
    head_sampled.sparse_apply(head, lr=1e-3)
    after_continue = (head.tok_u.detach().clone(), head.unigram.detach().clone(),
                      head._n_row.detach().clone(), head._v_tu.detach().clone(), head._v_un.detach().clone())

    with torch.no_grad():
        head.tok_u.copy_(weights[0])
        head.unigram.copy_(weights[1])
    head_sampled.load_sparse_state_dict(head, sparse)
    loss = head_sampled.sampled_ce_multi(
        head, rows, lengths, [(h1, targets, 1.0)], q_probs, m=len(cand),
        sparse=True, cand=cand,
    )
    loss.backward()
    head_sampled.sparse_apply(head, lr=1e-3)
    torch.testing.assert_close(head.tok_u, after_continue[0], rtol=0, atol=0)
    torch.testing.assert_close(head.unigram, after_continue[1], rtol=0, atol=0)
    torch.testing.assert_close(head._n_row, after_continue[2], rtol=0, atol=0)
    torch.testing.assert_close(head._v_tu, after_continue[3], rtol=0, atol=0)
    torch.testing.assert_close(head._v_un, after_continue[4], rtol=0, atol=0)
