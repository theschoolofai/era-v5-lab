"""#2295: how the training rollouts of a run ended, counted by stop id.

Serving stops on either of Team 5's two stop ids (`<|im_end|>` and `<|endoftext|>`) and RL keeps both, so Team 10 reports before the first RL run how
many rollouts ended on each id and how many were cut at the length limit; if more than 1% end on `<|endoftext|>` the numbers go back to #2295. Here:

- `completion_end_counts` on hand-worked rows: each declared stop id, the length limit, the rest; a stop id on the last slot is a stop, not length;
  every declared id is a key even when no row ended on it; n is the sum of the others; several rollouts, no rollouts, no stop id, a repeated stop id;
- it agrees with `completion_length_stats.at_cap_share` (the same rule) on random rollouts;
- `total_completion_ends` adds the steps up and gives each ending's share;
- a real `train.train` run writes the counts into every step record and the totals into the summary.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import train  # noqa: E402
from rollout import Rollout, completion_end_counts, completion_length_stats, total_completion_ends  # noqa: E402

IM_END, EOT, PAD = 9, 10, 0


def _roll(plen, comps, stops=(IM_END, EOT)):
    """A Rollout whose mask runs through the first of any stop id, as the samplers write it."""
    comp = torch.tensor(comps)
    first = torch.full((comp.shape[0],), comp.shape[1] - 1, dtype=torch.long)
    for i, row in enumerate(comp.tolist()):
        for j, t in enumerate(row):
            if t in stops:
                first[i] = j
                break
        else:
            first[i] = comp.shape[1] - 1
    cmask = torch.arange(comp.shape[1])[None, :] <= first[:, None]
    return Rollout(torch.cat([torch.ones(comp.shape[0], plen, dtype=torch.long), comp], 1), cmask)


def test_each_declared_stop_id_the_length_limit_and_the_rest_are_counted_on_hand_worked_rows():
    rolls = [_roll(2, [[5, IM_END, 0, 0],       # ends on <|im_end|>
                       [5, 5, EOT, 0],          # ends on <|endoftext|>
                       [5, 5, 5, 5]]),          # all four slots, no stop id: the length limit
             _roll(3, [[EOT, 0, 0, 0],          # ends on <|endoftext|> at once
                       [5, 5, 5, IM_END]])]     # a stop id on the last slot: a stop, not length
    got = completion_end_counts(rolls, 4, (IM_END, EOT))
    assert got == {"n": 5, "stop:9": 2, "stop:10": 2, "length": 1, "other": 0}


def test_a_row_that_ended_some_other_way_is_other_and_never_length():
    comp = torch.tensor([[5, 5, 0, 0], [5, 5, 5, 5]])
    cmask = torch.tensor([[True, True, False, False], [True, True, True, True]])      # the first stopped at 2 tokens with no stop id (a backend cut)
    got = completion_end_counts([Rollout(torch.cat([torch.ones(2, 2, dtype=torch.long), comp], 1), cmask)], 4, (IM_END, EOT))
    assert got == {"n": 2, "stop:9": 0, "stop:10": 0, "length": 1, "other": 1}
    empty = Rollout(torch.ones(1, 6, dtype=torch.long), torch.zeros(1, 4, dtype=torch.bool))      # an empty completion
    assert completion_end_counts([empty], 4, (IM_END,)) == {"n": 1, "stop:9": 0, "length": 0, "other": 1}
    # an empty completion whose first slot holds a stop id is still empty: nothing was sampled, so no stop is counted
    seq = torch.cat([torch.ones(1, 2, dtype=torch.long), torch.tensor([[IM_END, 0, 0, 0]])], 1)
    assert completion_end_counts([Rollout(seq, torch.zeros(1, 4, dtype=torch.bool))], 4, (IM_END,)) == {
        "n": 1, "stop:9": 0, "length": 0, "other": 1}


def test_every_declared_stop_id_is_a_key_even_when_no_row_ended_on_it_and_n_is_the_sum():
    rolls = [_roll(2, [[5, IM_END, 0, 0], [5, 5, 5, 5]])]
    got = completion_end_counts(rolls, 4, (IM_END, EOT))
    assert list(got) == ["n", "stop:9", "stop:10", "length", "other"] and got["stop:10"] == 0
    assert got["n"] == sum(v for k, v in got.items() if k != "n")


def test_several_rollouts_of_other_prompt_lengths_are_all_counted():
    rolls = [_roll(2, [[IM_END, 0, 0, 0]] * 2), _roll(7, [[5, 5, 5, 5]] * 3), _roll(1, [[5, EOT, 0, 0]])]
    assert completion_end_counts(rolls, 4, (IM_END, EOT)) == {"n": 6, "stop:9": 2, "stop:10": 1, "length": 3, "other": 0}


def test_no_rollouts_no_stop_id_and_a_repeated_stop_id():
    assert completion_end_counts([], 4, (IM_END, EOT)) == {"n": 0, "stop:9": 0, "stop:10": 0, "length": 0, "other": 0}
    comp = torch.tensor([[5, 5, 5, 5], [5, 6, 0, 0]])
    cmask = torch.tensor([[True, True, True, True], [True, True, False, False]])                   # the second stopped at 2 tokens, no stop id declared
    rolls = [Rollout(torch.cat([torch.ones(2, 2, dtype=torch.long), comp], 1), cmask)]
    assert completion_end_counts(rolls, 4, None) == {"n": 2, "length": 1, "other": 1}              # nothing can end: a full row is length
    one = [_roll(2, [[5, IM_END, 0, 0], [5, 5, 5, 5]])]
    assert completion_end_counts(one, 4, IM_END) == {"n": 2, "stop:9": 1, "length": 1, "other": 0}  # one id, not a tuple
    assert completion_end_counts(one, 4, (IM_END, IM_END)) == {"n": 2, "stop:9": 1, "length": 1, "other": 0}


def test_the_length_count_is_the_at_cap_share_of_completion_length_stats_on_random_rollouts():
    g = torch.Generator().manual_seed(11)
    rolls = []
    for plen in (3, 5, 2, 7):
        comp = torch.randint(1, 13, (8, 12), generator=g)
        rolls.append(_roll(plen, comp.tolist()))
    got = completion_end_counts(rolls, 12, (IM_END, EOT))
    assert got["length"] / got["n"] == pytest.approx(completion_length_stats(rolls, 12, (IM_END, EOT))["at_cap_share"])
    assert 0 < got["length"] < got["n"] and got["stop:9"] > 0 and got["stop:10"] > 0     # the sample has every kind of row
    assert got["n"] == sum(v for k, v in got.items() if k != "n")


def test_the_totals_add_the_steps_up_and_give_each_endings_share():
    steps = [{"n": 4, "stop:9": 2, "stop:10": 1, "length": 1, "other": 0}, {"n": 6, "stop:9": 3, "stop:10": 0, "length": 2, "other": 1}]
    got = total_completion_ends(steps)
    assert {k: v for k, v in got.items() if k != "share"} == {"n": 10, "stop:9": 5, "stop:10": 1, "length": 3, "other": 1}
    assert got["share"] == {"stop:9": 0.5, "stop:10": 0.1, "length": 0.3, "other": 0.1}
    one = total_completion_ends([{"n": 1, "stop:9": 1, "length": 0, "other": 0}])
    assert one["share"] == {"stop:9": 1.0, "length": 0.0, "other": 0.0}                              # a single row: its share is the whole
    assert total_completion_ends([]) == {"share": {}}
    assert total_completion_ends([{"n": 0, "stop:9": 0, "length": 0, "other": 0}])["share"] == {}


def test_a_real_run_writes_the_counts_into_every_step_record_and_the_totals_into_the_summary(monkeypatch, tmp_path):
    import test_rl_loop as base

    seen = {"ends": [], "len": []}
    real_ends, real_len = train.rollout.completion_end_counts, train.rollout.completion_length_stats
    monkeypatch.setattr(train.rollout, "completion_end_counts",
                        lambda rolls, max_new, eos_id=None: (seen["ends"].append(eos_id), real_ends(rolls, max_new, eos_id))[1])
    monkeypatch.setattr(train.rollout, "completion_length_stats",
                        lambda rolls, max_new, eos_id=None: (seen["len"].append(eos_id), real_len(rolls, max_new, eos_id))[1])
    s, _, recs, _ = base._run(monkeypatch, tmp_path, "ends", {base.ALL_PASS: [1, 1, 1, 1], base.ALL_FAIL: [0, 0, 0, 0], base.MIXED: [0, 1, 0, 1]}, steps=2)
    assert len(recs) == 2
    for r in recs:
        ends = r["completion_ends"]
        assert ends["n"] == 3 * 4                                                              # prompts per step x k
        assert ends["n"] == sum(v for k, v in ends.items() if k != "n")
        assert {"length", "other"} <= set(ends)
    total = s["completion_ends"]
    assert total["n"] == sum(r["completion_ends"]["n"] for r in recs) == 24
    for key in (k for k in total if k not in ("n", "share")):
        assert total[key] == sum(r["completion_ends"][key] for r in recs), key
    assert total["share"] and abs(sum(total["share"].values()) - 1.0) < 1e-5
    assert json.loads((tmp_path / "ends" / "summary.json").read_text())["completion_ends"] == total
    # the counts use the same stop set as the length statistics of the same step (the set the sampler stopped on), and its ids are the keys
    assert seen["ends"] == seen["len"] and len(seen["ends"]) == 2 and seen["ends"][0] is not None
    for r in recs:
        assert {k for k in r["completion_ends"] if k.startswith("stop:")} == {f"stop:{i}" for i in train.rollout.stop_set(seen["ends"][0])}
