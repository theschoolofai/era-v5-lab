"""The native decoder's stop rule, pinned on the tiny stand-in model (G10; follows the audit note of capstone/test_cross_stage_loss_audit.py).

`rl-loop/g5_decode.py` builds a row's completion mask inside its decode loop. With the two stop ids Team 5 declares (end of turn, `<|im_end|>`, and end of
sequence, `<|endoftext|>`), the rule is: the mask is True up to and including the FIRST token that is any of the stop ids, False after it, and the tokens
after it are padding; a row that never emits one is "length"; a stop on the last slot is still a stop. The batched sampler (`sample_many`) must give the
same rows. And for the id that fired, `rollout.completion_mask` over the same tokens gives the same mask: it is the rule the audit relies on.

What this does not pin: that RL supervises `<|endoftext|>` when it is the first stop. SFT never trains on it (its mask is 0 there), and the decoder's mask
keeps it. That is a design question for the teams, not something a test should settle. Uses the stand-in of test_sft_g5_resume.py: a real week2
`LanguageModel` of a few layers, CPU, greedy (temperature 0), so the tokens are fixed by the weights and a stop id can be chosen from them."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "rl-loop"))
try:
    import g5_decode
    import rollout
    import team5_adapter as ta
    from test_sft_g5_resume import deterministic, standin  # noqa: F401  (fixtures)
except ImportError as exc:       # Team 5's harness is not in this checkout
    pytest.skip(f"Team 5 harness not available: {exc}", allow_module_level=True)

PROMPT = [5, 6, 7, 8, 9]
MAX_NEW = 8
PAD = 0


@pytest.fixture
def model(standin):  # noqa: F811
    return ta.build({}).require_bundle().model


def greedy(model, stops, k=2):
    return g5_decode.sample(model, PROMPT, k, MAX_NEW, 0.0, None, list(stops), PAD, "cpu")


@pytest.fixture
def free(model):
    """The free-running greedy completion (no stop id): the tokens every stop rule below cuts."""
    seq, cmask, reasons = greedy(model, [])
    precondition = "fixture precondition of the stand-in model, not a stop-rule failure: "
    assert bool(cmask.all()) and reasons == ["length", "length"], precondition + "a run with no stop id must end as 'length'"
    comp = seq[0, len(PROMPT):].tolist()
    assert (seq[1, len(PROMPT):] == seq[0, len(PROMPT):]).all(), precondition + "greedy rows of one prompt must be identical"
    assert len(set(comp)) == MAX_NEW, (precondition + f"the free greedy completion must hold {MAX_NEW} different ids, so that each id has one first "
                                       "position to stop at; the stand-in's weights, seed or length changed")
    assert PAD not in comp and not set(comp) & set(PROMPT), precondition + "the pad id and the prompt ids must not occur in the completion"
    return comp


def expect(comp, first):
    """The rule, written out: True through the first stop id's position, False after, padding after."""
    n = first + 1
    return [True] * n + [False] * (MAX_NEW - n), comp[:n] + [PAD] * (MAX_NEW - n)


@pytest.mark.parametrize("first", [0, 2, 5, MAX_NEW - 1])
def test_the_mask_runs_through_the_first_stop_id_and_nothing_follows(model, free, first):
    seq, cmask, reasons = greedy(model, [free[first]])
    mask, tokens = expect(free, first)
    assert cmask[0].tolist() == mask and cmask[1].tolist() == mask
    assert seq[0, len(PROMPT):].tolist() == tokens and seq[1, len(PROMPT):].tolist() == tokens
    assert reasons == [f"stop:{free[first]}"] * 2                    # a stop on the last slot is a stop, not "length"


@pytest.mark.parametrize("order", [(5, 2), (2, 5)])
def test_with_two_stop_ids_the_earlier_one_in_the_text_wins_whatever_their_order_in_the_list(model, free, order):
    a, b = free[order[0]], free[order[1]]
    seq, cmask, reasons = greedy(model, [a, b])                      # the ids at steps 5 and 2: the stop is at step 2 either way
    mask, tokens = expect(free, 2)
    assert cmask[0].tolist() == mask and seq[0, len(PROMPT):].tolist() == tokens and reasons == [f"stop:{free[2]}"] * 2
    only_late = greedy(model, [free[5]])[1][0].tolist()
    assert only_late == expect(free, 5)[0] and only_late != mask      # the later id alone would keep three more tokens: a one-id rule is not the two-id rule


def test_a_row_that_never_emits_a_stop_id_is_length_and_fully_masked_in(model, free):
    unused = next(t for t in range(1, 300) if t not in free and t not in PROMPT)
    seq, cmask, reasons = greedy(model, [unused, unused + 1])
    assert bool(cmask.all()) and reasons == ["length", "length"] and seq[0, len(PROMPT):].tolist() == free


@pytest.mark.parametrize("first", [0, 2, MAX_NEW - 1])
def test_rollout_completion_mask_gives_the_same_mask_for_the_id_that_fired(model, free, first):
    cmask = greedy(model, [free[first]])[1]
    comp = torch.tensor([free, free])
    assert torch.equal(cmask, rollout.completion_mask(comp, free[first]))


def test_the_batched_sampler_gives_the_same_rows_masks_and_reasons_with_two_stop_ids(model, free):
    prompts = [PROMPT, PROMPT]
    for stops in ([free[5], free[2]], [free[2], free[5]], [free[MAX_NEW - 1]], [free[0], free[6]]):
        one = g5_decode.sample(model, PROMPT, 2, MAX_NEW, 0.0, None, stops, PAD, "cpu")
        many = g5_decode.sample_many(model, prompts, 2, MAX_NEW, 0.0, None, stops, PAD, "cpu")
        assert len(many) == 2
        for seq, cmask, reasons in many:
            assert torch.equal(seq, one[0]) and torch.equal(cmask, one[1]) and reasons == one[2]


def oracle(free_rows, stops):
    """The rule on each row of a free run: (mask, tokens) with the cut at the first stop id, or the whole row when it has none."""
    out = []
    for row in free_rows:
        first = next((i for i, tok in enumerate(row) if tok in stops), None)
        if first is None:
            out.append(([True] * MAX_NEW, list(row), "length"))
        else:
            mask, tokens = expect(row, first)
            out.append((mask, tokens, f"stop:{row[first]}"))
    return out


def test_rows_that_stop_at_different_steps_are_cut_each_at_its_own_first_stop_and_the_others_run_on(model):
    """Sampled rows (temperature 1, a seeded generator) differ, so one row stops while another is still decoding. A stop does not draw other random
    numbers (every row is sampled at every step), so a run with stop ids is the free run with the same seed, cut row by row."""
    k = 8

    def draw(sampler, stops):
        return sampler(model, stops, torch.Generator().manual_seed(11))
    one = lambda m, stops, g: g5_decode.sample(m, PROMPT, k, MAX_NEW, 1.0, g, list(stops), PAD, "cpu")                  # noqa: E731
    many = lambda m, stops, g: g5_decode.sample_many(m, [PROMPT, PROMPT[:3]], k, MAX_NEW, 1.0, g, list(stops), PAD, "cpu")  # noqa: E731
    for sampler in (one, many):
        free_out = draw(sampler, [])
        free_out = [free_out] if isinstance(free_out, tuple) else free_out
        for n, (seq, cmask, reasons) in enumerate(free_out):
            rows = seq[:, seq.shape[1] - MAX_NEW:].tolist()
            stops = (rows[0][2], rows[1][4])                       # two ids that other rows do not all emit at those steps
            got = draw(sampler, stops)
            got = [got] if isinstance(got, tuple) else got
            seq2, cmask2, reasons2 = got[n]
            want = oracle(rows, stops)
            assert {w[2] == "length" for w in want} == {True, False}, "the draw must mix rows that stop with rows that do not"
            assert len({sum(w[0]) for w in want}) > 2                 # and rows that stop at different steps
            assert cmask2.tolist() == [w[0] for w in want] and seq2[:, seq2.shape[1] - MAX_NEW:].tolist() == [w[1] for w in want]
            assert reasons2 == [w[2] for w in want]
