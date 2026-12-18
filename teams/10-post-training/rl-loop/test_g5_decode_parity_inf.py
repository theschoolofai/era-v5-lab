"""#2055: Team 5's KAS head gives a repeated id the logit -inf. `-inf - -inf` is nan, so the decode parity checks failed a correct decode
(`parity` read nan) or, worse, passed a broken one (`parity_many` kept `max(0.0, nan)`, which is 0.0). The tests give the tiny model the same -inf at
some ids (a hook on its head, so the full forward and the cached decode both see it) and check that a good decode reads 0 and a broken one reads a gap."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
sys.path.append(str(HERE.parents[2] / "teams" / "05-architecture" / "harness"))     # after rl-loop: Team 5's harness has its own train.py

import g5_decode  # noqa: E402
from test_g5_decode_fast import _make_model  # noqa: E402

V = 128
REPEATED = [101, 102, 120, 127]


def _with_repeated_ids(seed=801):
    lm = _make_model(seed)
    mask = torch.zeros(V, dtype=torch.bool)
    mask[REPEATED] = True
    lm.head.register_forward_hook(lambda module, args, out: out.masked_fill(mask, float("-inf")))
    return lm


def test_max_gap_treats_equal_infinities_as_no_gap_and_keeps_every_real_gap():
    inf = float("inf")
    a = torch.tensor([1.0, -inf, inf, 3.0])
    assert g5_decode.max_gap(a, a.clone()) == 0.0
    assert g5_decode.max_gap(a, torch.tensor([1.5, -inf, inf, 3.0])) == 0.5
    assert g5_decode.max_gap(torch.tensor([1.0, -inf]), torch.tensor([1.0, 2.0])) == inf         # -inf against a finite logit
    assert g5_decode.max_gap(torch.tensor([-inf]), torch.tensor([inf])) == inf                   # opposite infinities
    assert g5_decode.max_gap(torch.tensor([1.0, float("nan")]), torch.tensor([1.0, float("nan")])) != 0.0   # a nan stays a nan
    assert torch.isnan(torch.tensor(g5_decode.max_gap(torch.tensor([float("nan")]), torch.tensor([1.0]))))
    assert g5_decode.max_gap(torch.tensor([[1.0, 2.0]]), torch.tensor([[1.25, 2.0]])) == 0.25     # finite logits: as before


def test_a_correct_decode_with_repeated_ids_reads_zero_gap_in_both_checks():
    lm = _with_repeated_ids()
    ids = torch.randint(0, V, (2, 24))
    assert torch.isinf(lm(ids, torch.ones_like(ids, dtype=torch.bool))).any()             # the head does give -inf
    assert g5_decode.parity(lm, ids, split=9) < 1e-4
    rows = [ids[0, :18].tolist(), ids[1, :11].tolist(), ids[0, :24].tolist()]
    assert g5_decode.parity_many(lm, rows, steps=6) < 1e-4


def test_a_broken_decode_with_repeated_ids_reads_a_gap_and_is_not_hidden_by_the_nan():
    lm = _with_repeated_ids(803)
    ids = torch.randint(0, V, (2, 24))
    rows = [ids[0, :18].tolist(), ids[1, :11].tolist()]
    real = g5_decode.forward_cached, g5_decode.forward_rows
    try:
        g5_decode.forward_cached = lambda *a, **k: real[0](*a, **k) + 0.5      # the cached decode is wrong
        g5_decode.forward_rows = lambda *a, **k: real[1](*a, **k) + 0.5
        assert g5_decode.parity(lm, ids, split=9) > 1e-2
        assert g5_decode.parity_many(lm, rows, steps=6) > 1e-2
    finally:
        g5_decode.forward_cached, g5_decode.forward_rows = real


def test_a_nan_in_one_row_of_parity_many_stays_a_nan_and_a_break_in_the_last_row_alone_is_read():
    lm = _with_repeated_ids(807)
    ids = torch.randint(0, V, (3, 24))
    rows = [ids[0, :18].tolist(), ids[1, :11].tolist(), ids[2, :24].tolist()]
    real = g5_decode.forward_rows
    try:
        def last_row_wrong(*a, **k):
            out = real(*a, **k).clone()
            out[-1] = out[-1] + 0.5                                           # only the last row's decode is broken
            return out

        def last_row_nan(*a, **k):
            out = real(*a, **k).clone()
            out[-1] = float("nan")                                            # a nan that is not two equal infinities
            return out

        g5_decode.forward_rows = last_row_wrong
        assert g5_decode.parity_many(lm, rows, steps=6) > 1e-2
        g5_decode.forward_rows = last_row_nan
        assert torch.isnan(torch.tensor(g5_decode.parity_many(lm, rows, steps=6)))
    finally:
        g5_decode.forward_rows = real


def test_without_repeated_ids_the_gap_is_the_old_max_abs_difference():
    lm = _make_model(805)
    ids = torch.randint(0, V, (2, 24))
    full = lm(ids, torch.ones_like(ids, dtype=torch.bool)).float()
    caches = [{} for _ in lm.blocks]
    outs = [lm.head(g5_decode.forward_cached(lm, ids[:, :9], caches, 0)).float()]
    for t in range(9, 24):
        outs.append(lm.head(g5_decode.forward_cached(lm, ids[:, t:t + 1], caches, t)).float())
    assert g5_decode.parity(lm, ids, split=9) == float((torch.cat(outs, 1) - full).abs().max())


def test_both_parity_checks_run_with_autograd_off_and_keep_no_graph():
    """`parity` and `parity_many` are decorated with no_grad: every forward of a check must run with autograd off, so a full-size model does not keep
    the activations of a whole sequence. (`max_gap` was once inserted between the decorator and `def parity`, which left `parity` with autograd on.)"""
    lm = _with_repeated_ids(809)
    for p in lm.parameters():
        p.requires_grad_(True)                      # a model being trained: the checks must still not build a graph
    seen = []
    lm.head.register_forward_hook(lambda module, args, out: seen.append((torch.is_grad_enabled(), out.requires_grad)))
    ids = torch.randint(0, V, (2, 24))
    seen.clear()
    g5_decode.parity(lm, ids, split=9)
    assert seen and all(state == (False, False) for state in seen), seen
    seen.clear()
    g5_decode.parity_many(lm, [ids[0, :18].tolist(), ids[1, :11].tolist()], steps=6)
    assert seen and all(state == (False, False) for state in seen), seen
    assert hasattr(g5_decode.parity, "__wrapped__") and hasattr(g5_decode.parity_many, "__wrapped__")
    assert torch.is_grad_enabled(), "a check must give autograd back to its caller"
