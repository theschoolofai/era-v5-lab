"""Sparse sampled KAS updates must ignore masked target placeholders."""

import torch
from head_v5 import head_sampled
from head_v5.embedding_head import KASCodec, KASHead


def _head(vocab=6, width=4):
    generator = torch.Generator().manual_seed(20261211)
    rows = torch.randint(0, 256, (vocab, 32), dtype=torch.uint8, generator=generator)
    lengths = torch.randint(1, 33, (vocab,), generator=generator)
    head = KASHead(rows, lengths, width, KASCodec.onehot8192(), tok_dropout=0.0).train()
    head_sampled.init_sparse_state(head)
    return head, rows, lengths


def _sparse_state(head):
    return tuple(
        x.detach().clone()
        for x in (head.tok_u, head.unigram, head._n_row, head._v_tu, head._v_un)
    )


def test_all_ignored_batch_does_not_advance_any_sparse_row_state():
    head, rows, lengths = _head()
    q_probs = torch.full((len(rows),), 1 / len(rows))
    h = torch.randn(2, head.in_features, requires_grad=True)
    targets = torch.full((2,), -100, dtype=torch.long)
    candidates = torch.tensor([1, 2])  # exclude ID 0 so its dummy-target effect is observable
    with torch.no_grad():
        head._n_row.fill_(3)
        head._v_tu.fill_(0.25)
        head._v_un.fill_(0.5)
    before = _sparse_state(head)

    loss = head_sampled.sampled_ce_multi(
        head,
        rows,
        lengths,
        [(h, targets, 1.0)],
        q_probs,
        m=len(candidates),
        sparse=True,
        cand=candidates,
    )
    assert loss.item() == 0.0
    loss.backward()
    assert not head._pending[0][3].any()
    head_sampled.sparse_apply(head, lr=1e-3)

    for actual, expected in zip(_sparse_state(head), before):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert head._pending == []


def test_ignored_placeholder_does_not_touch_id_zero_in_mixed_batch():
    head, rows, lengths = _head()
    q_probs = torch.full((len(rows),), 1 / len(rows))
    h = torch.randn(2, head.in_features, requires_grad=True)
    targets = torch.tensor([-100, 3], dtype=torch.long)
    candidates = torch.tensor([1, 2])
    with torch.no_grad():
        head._n_row[0] = 3
        head._v_tu[0].fill_(0.25)
        head._v_un[0] = 0.5
    before = _sparse_state(head)

    loss = head_sampled.sampled_ce_multi(
        head,
        rows,
        lengths,
        [(h, targets, 1.0)],
        q_probs,
        m=len(candidates),
        sparse=True,
        cand=candidates,
    )
    loss.backward()
    active = head._pending[0][3]
    active_ids = head._pending[0][0][active]
    assert 0 not in active_ids.tolist()
    head_sampled.sparse_apply(head, lr=1e-3)

    for actual, expected in zip(_sparse_state(head), before):
        torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
    assert head._n_row[[1, 2, 3]].tolist() == [1, 1, 1]


def test_legacy_sparse_ce_pending_entries_still_update_all_touched_rows():
    head, rows, lengths = _head()
    q_probs = torch.full((len(rows),), 1 / len(rows))
    h = torch.randn(2, head.in_features, requires_grad=True)
    targets = torch.tensor([3, 4], dtype=torch.long)
    loss = head_sampled.sampled_ce_sparse(
        head, rows, lengths, h, targets, q_probs, m=2,
        generator=torch.Generator().manual_seed(20261212),
    )
    loss.backward()
    assert len(head._pending[0]) == 3
    head_sampled.sparse_apply(head, lr=1e-3)
    assert head._n_row.any()
