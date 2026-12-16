"""prompt_pool.py: configuration, seeded draws, exact state round trip, status transitions (retire, park, truncation-aware
parking, re-check), the per-prompt cap, oversample sizing, the identity hash and the stop rule. Pure Python, no model.

    python -m pytest teams/10-post-training/rl-loop/test_prompt_pool.py -q -p no:cacheprovider
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import prompt_pool as pp  # noqa: E402


def cfg(**kw):
    return pp.resolve_config(kw, 8)


def pool(n=20, seed=7, ids=None, **kw):
    return pp.PromptPool(ids or [f"p{i}" for i in range(n)], cfg(**kw), seed)


# ---------------------------------------------------------------- configuration
def test_defaults_are_the_design_values():
    c = cfg()
    assert c == {"mixed_groups_per_step": 16, "oversample": 2.0, "max_oversample": 4.0, "adaptive": True, "scan_n": 512, "scan_k": 8,
                 "min_mixed_share": 0.05, "max_truncated": None, "retire_pass": 0.9, "retire_min_visits": 2, "window": 3, "park_after": 2,
                 "truncated_majority": 0.5, "recheck_every": 50, "recheck_n": 16, "k_hard": 32, "max_visits_per_prompt": 4,
                 "max_refill_rounds": 0, "max_empty_steps": 3, "cohort_n": 64, "stop_rule": None,
                 "selection": "least_visited", "priors": None, "pre_filter": None, "budget": None, "hints": None}
    assert pp.resolve_config(True, 4)["scan_k"] == 4
    assert cfg(stop_rule=True)["stop_rule"] == {"patience": 3, "min_delta": 0.0}
    assert cfg(stop_rule={"patience": 5})["stop_rule"] == {"patience": 5, "min_delta": 0.0}


@pytest.mark.parametrize("block", [{"mixed_groups": 4}, {"mixed_groups_per_step": 0}, {"oversample": 0.5},
                                   {"oversample": 5.0}, {"max_oversample": float("inf")}, {"window": 1.5},
                                   {"k_hard": 1}, {"max_refill_rounds": -1}, {"retire_pass": 0.0}, {"retire_pass": 1.5},
                                   {"max_truncated": 0.0}, {"min_mixed_share": float("nan")}, {"adaptive": 1},
                                   {"stop_rule": {"patience": 0}}, {"stop_rule": {"window": 3}}, {"max_visits_per_prompt": True}])
def test_bad_blocks_are_refused(block):
    with pytest.raises(pp.PromptPoolConfigError):
        pp.resolve_config(block, 8)


def test_a_block_that_is_not_a_mapping_is_refused():
    with pytest.raises(pp.PromptPoolConfigError, match="mapping"):
        pp.resolve_config([1, 2], 8)


def test_refill_with_quant_and_route_replay_is_refused_and_the_screen_is_exclusive():
    with pytest.raises(pp.PromptPoolConfigError, match="ONE sample call per step"):
        pp.check_combination(cfg(max_refill_rounds=1), sampler_kind="quant", route_replay=True, screen=None)
    pp.check_combination(cfg(max_refill_rounds=1), sampler_kind="quant", route_replay=False, screen=None)
    pp.check_combination(cfg(max_refill_rounds=1), sampler_kind="policy", route_replay=True, screen=None)
    pp.check_combination(cfg(), sampler_kind="quant", route_replay=True, screen=None)  # one sample call per step: allowed
    with pytest.raises(pp.PromptPoolConfigError, match="set one"):
        pp.check_combination(cfg(), sampler_kind="policy", route_replay=False, screen={"n": 8})


# ---------------------------------------------------------------- draws
def test_draws_are_a_function_of_seed_step_and_round_and_touch_no_random_stream():
    a, b = pool(), pool()
    before = random.getstate()
    first = a.draw(3, 0, 5)
    assert random.getstate() == before
    assert first == b.draw(3, 0, 5) == a.draw(3, 0, 5)
    assert first != a.draw(4, 0, 5) and first != a.draw(3, 1, 5) and first != pool(seed=8).draw(3, 0, 5)
    assert len(set(first)) == 5


def test_least_visited_first_walks_the_whole_pool_before_repeating():
    p = pool(n=10)
    seen = []
    for step in range(1, 6):
        d = p.draw(step, 0, 2)
        assert not set(d) & set(seen)
        seen += d
        for i in d:
            p.record(i, step, 8, 4, 0)  # mixed: stays active
    assert sorted(seen) == list(range(10))
    assert all(p.visits[i] == 1 for i in range(10))


def test_draw_takes_at_most_what_is_eligible_and_honours_exclude():
    p = pool(n=5)
    assert sorted(p.draw(1, 0, 100)) == [0, 1, 2, 3, 4]
    assert set(p.draw(1, 1, 100, exclude=[0, 1])) == {2, 3, 4}
    assert p.draw(1, 0, 0) == []
    assert len(p.draw_scan(3)) == 3 and len(p.draw_scan(99)) == 5


# ---------------------------------------------------------------- state
def _busy(p):
    p.record(0, 0, 8, 8, 0)
    p.record(0, 1, 8, 8, 0)
    p.record(1, 0, 8, 0, 0)
    p.record(1, 1, 8, 0, 0)
    p.record(2, 1, 8, 3, 2)
    p.mark_trained(2)
    p.note_draws(12, 3)
    p.note_step(0)
    return p


def test_state_round_trip_is_exact_and_resumes_the_same_draws():
    p = _busy(pool(n=12))
    st = p.state_dict()
    q = pool(n=12)
    q.load_state_dict(json.loads(json.dumps(st)))  # integers, strings and lists only: a JSON trip changes nothing
    assert q.state_dict() == st and q.state_sha256() == p.state_sha256()
    assert q.draw(5, 0, 6) == p.draw(5, 0, 6) and q.n_to_draw() == p.n_to_draw() and q.empty_steps == 1
    assert q.status[:3] == ["retired_easy", "parked_hard", "active"] and q.first_visit_all_pass == [0]


def test_a_state_of_another_pool_is_refused():
    st = _busy(pool(n=12)).state_dict()
    for other in (pool(n=12, seed=8), pool(n=13), pool(ids=[f"p{i}" for i in reversed(range(12))]), pool(n=12, window=4)):
        with pytest.raises(ValueError, match="another pool"):
            other.load_state_dict(st)


def test_identity_hash_names_the_pool_not_its_counters():
    a = pool()
    h = a.identity_sha256()
    a.record(0, 1, 8, 4, 0)
    assert a.identity_sha256() == h == pool().identity_sha256() and len(h) == 64
    assert pool(seed=8).identity_sha256() != h
    assert pool(ids=[f"p{i}" for i in reversed(range(20))]).identity_sha256() != h
    assert pool(max_visits_per_prompt=5).identity_sha256() != h


def test_ids_must_be_unique_and_impossible_visits_are_refused():
    with pytest.raises(ValueError, match="unique"):
        pp.PromptPool(["a", "a"], cfg(), 1)
    p = pool()
    with pytest.raises(ValueError, match="impossible"):
        p.record(0, 1, 8, 9, 0)
    with pytest.raises(ValueError, match="impossible"):
        p.record(0, 1, 8, 4, 5)


# ---------------------------------------------------------------- transitions
def test_all_pass_retires_after_two_visits_and_a_first_visit_all_pass_is_logged():
    p = pool()
    assert p.record(0, 1, 8, 8, 0) == ["first_visit_all_pass"]               # one 8/8 visit does not retire
    assert p.status[0] == "active" and 0 in p.eligible() and p.first_visit_all_pass == [0]
    assert p.record(0, 2, 8, 8, 0) == ["retired_easy"]
    assert p.status[0] == "retired_easy" and 0 not in p.eligible()
    assert p.record(1, 1, 8, 7, 0) == [] and p.status[1] == "active"        # 0.875 < 0.9
    assert p.record(1, 2, 8, 8, 0) == ["retired_easy"]                       # 15/16 over two visits
    assert p.first_visit_all_pass == [0]


def test_retirement_looks_at_the_last_window_visits_only():
    p = pool(window=3)
    for step, passes in ((1, 1), (2, 8), (3, 8)):
        assert p.record(2, step, 8, passes, 0) == []                         # 17/24 < 0.9
    assert p.record(2, 4, 8, 8, 0) == ["retired_easy"] and p.recent[2] == [[8, 8, 0]] * 3


def test_no_pass_in_two_visits_parks_the_prompt():
    p = pool()
    assert p.record(3, 1, 8, 0, 0) == [] and p.status[3] == "active"
    assert p.record(3, 2, 8, 0, 0) == ["parked_hard"] and 3 not in p.eligible()


def test_mostly_truncated_fails_are_not_parked_but_half_truncated_are():
    p = pool()
    p.record(4, 1, 8, 0, 6)
    assert p.record(4, 2, 8, 0, 6) == [] and p.status[4] == "active" and 4 in p.eligible()   # 12/16 cut off
    p.record(5, 1, 8, 0, 4)
    assert p.record(5, 2, 8, 0, 4) == ["parked_hard"]                                           # 8/16 is not a majority


def test_a_recheck_pass_brings_a_parked_prompt_back_and_a_failed_one_keeps_it_parked():
    p = pool(recheck_every=50, recheck_n=2)
    for i, steps in ((0, (1, 2)), (1, (4, 5)), (2, (8, 9))):
        for s in steps:
            p.record(i, s, 8, 0, 0)
    assert [p.status[i] for i in (0, 1, 2)] == ["parked_hard"] * 3
    assert not p.recheck_due(49) and p.recheck_due(50) and p.recheck_due(100)
    assert p.draw_recheck(50) == [0, 1]                                      # the longest unseen first, at most recheck_n
    assert p.record(0, 50, 32, 1, 0) == ["reactivated"] and p.status[0] == "active" and 0 in p.eligible()
    assert p.record(1, 50, 32, 0, 0) == [] and p.status[1] == "parked_hard"
    assert p.draw_recheck(100) == [2, 1]


# ---------------------------------------------------------------- cap and counters
def test_the_visit_cap_stops_draws_and_rechecks():
    p = pool(n=3, max_visits_per_prompt=2)
    p.record(0, 1, 8, 4, 0)
    p.record(0, 2, 8, 4, 0)
    assert 0 not in p.eligible() and 0 not in p.draw(3, 0, 10)
    p.record(1, 1, 8, 0, 0)
    p.record(1, 2, 8, 0, 0)                                                  # parked at the cap
    assert p.status[1] == "parked_hard" and p.draw_recheck(50) == []
    c = p.counts()
    assert c["capped"] == 2 and c["eligible"] == 1 and c["visited"] == 2 and c["fresh"] == 1
    p.record(2, 3, 8, 4, 0)
    p.record(2, 4, 8, 4, 0)
    assert p.eligible() == []


def test_empty_steps_count_consecutive_steps_without_a_trained_group():
    p = pool()
    p.note_step(0)
    p.note_step(0)
    assert p.empty_steps == 2
    p.note_step(3)
    assert p.empty_steps == 0


# ---------------------------------------------------------------- oversample sizing
def test_oversample_starts_at_its_value_follows_the_mixed_share_and_is_capped():
    p = pool()
    assert p.oversample_factor() == 2.0 and p.n_to_draw() == 32 and p.n_to_draw(3) == 6
    p.note_draws(32, 2)                       # share (2 + 1) / (32 + 2): about 11x wanted, capped at 4
    assert p.oversample_factor() == 4.0 and p.n_to_draw() == 64
    q = pool()
    for _ in range(6):
        q.note_draws(32, 32)                  # almost every group mixed: about 1x
    assert len(q.history) == pp.HISTORY_STEPS
    assert 1.0 <= q.oversample_factor() < 1.01 and q.n_to_draw() == 17
    fixed = pool(adaptive=False, oversample=3.0)
    fixed.note_draws(10, 0)
    assert fixed.oversample_factor() == 3.0 and fixed.n_to_draw() == 48


def test_derived_seeds_are_stable_and_differ_by_step():
    assert pp.derived_seed(1, "recheck", 50) == pp.derived_seed(1, "recheck", 50) != pp.derived_seed(1, "recheck", 100)
    assert 0 <= pp.derived_seed(1, "recheck", 50) < 2 ** 56


# ---------------------------------------------------------------- stop rule
RULE = {"patience": 3, "min_delta": 0.0}


def test_no_rule_or_too_few_evaluations_never_stops():
    assert pp.stop_rule_check([(0, 0.1), (10, 0.0), (20, 0.0), (30, 0.0)], {}, None) is None
    assert pp.stop_rule_check([(0, 0.1), (10, 0.0), (20, 0.0)], {}, RULE) is None


def test_a_plateau_of_patience_evaluations_stops():
    why = pp.stop_rule_check([(0, 0.1), (10, 0.2), (20, 0.2), (30, 0.15), (40, 0.19)], {}, RULE)
    assert why.startswith("plateau") and "step 40" in why
    assert pp.stop_rule_check([(0, 0.1), (10, 0.2), (20, 0.25), (30, 0.3)], {}, RULE) is None
    small = [(0, 0.1), (10, 0.105), (20, 0.108), (30, 0.109)]
    assert pp.stop_rule_check(small, {}, RULE) is None
    assert pp.stop_rule_check(small, {}, {"patience": 3, "min_delta": 0.01}).startswith("plateau")


def test_held_out_down_while_train_reward_up_stops_as_memorisation():
    curve = [(0, 0.30), (10, 0.35), (20, 0.33), (30, 0.28)]
    rising = {s: (0.2 if s <= 10 else 0.5) for s in range(1, 31)}
    why = pp.stop_rule_check(curve, rising, RULE)
    assert why.startswith("memorisation") and "0.28" in why
    falling = {s: (0.5 if s <= 10 else 0.2) for s in range(1, 31)}
    assert pp.stop_rule_check(curve, falling, RULE) is None
    assert pp.stop_rule_check(list(reversed(curve)), rising, RULE).startswith("memorisation")   # order of the curve does not matter


def test_retire_min_visits_is_checked_against_the_window():
    with pytest.raises(pp.PromptPoolConfigError):
        cfg(retire_min_visits=4, window=3)
    with pytest.raises(pp.PromptPoolConfigError):
        cfg(retire_min_visits=0)
    p = pool(retire_min_visits=1)
    assert p.record(0, 1, 8, 8, 0) == ["first_visit_all_pass", "retired_easy"]


def test_only_training_draws_count_toward_the_cap():
    p = pool(n=2, max_visits_per_prompt=1)
    p.record(0, 0, 8, 0, 0, kind="scan")
    p.record(0, 5, 8, 4, 0, kind="recheck")
    assert p.visits[0] == 2 and p.draws[0] == 0 and 0 in p.eligible()
    p.record(0, 6, 8, 4, 0)                                                  # a training draw
    assert p.draws[0] == 1 and 0 not in p.eligible() and p.counts()["capped"] == 1
    with pytest.raises(ValueError):
        p.record(1, 1, 8, 4, 0, kind="other")


# ---------------------------------------------------------------- frontier: ThinkPrior priors and learnability
def test_learnability_matches_the_closed_form():
    p = pool(n=3)
    # Beta(1, 1): E[p^8] = E[(1-p)^8] = 1/9, so the chance a group of 8 is mixed is 1 - 2/9
    assert p.learnability(0, 8) == pytest.approx(7 / 9, abs=1e-12)
    p.alpha[1], p.beta[1] = 2.0, 3.0   # E[p^2] = a(a+1)/((a+b)(a+b+1)) = 6/30; E[(1-p)^2] = 12/30
    assert p.learnability(1, 2) == pytest.approx(1 - 6 / 30 - 12 / 30, abs=1e-12)


def test_priors_seed_the_beta_and_plain_visits_update_it():
    p = pool(n=3, priors={"file": "x.jsonl"})
    p.set_priors({0: 0.5, 1: 0.0})
    assert p.alpha[0] == pytest.approx(4 * 0.5 + 1e-3) and p.beta[1] == pytest.approx(4.0 + 1e-3) and p.alpha[2] == 1.0
    p.record(0, 1, 8, 3, 0)
    assert p.alpha[0] == pytest.approx(2.001 + 3) and p.beta[0] == pytest.approx(2.001 + 5)
    with pytest.raises(ValueError):
        p.set_priors({2: 0.5})                       # only before any visit


def test_learnability_selection_draws_the_most_learnable_first(tmp_path):
    p = pool(n=4, selection="learnability", priors={"file": "x.jsonl"})
    p.set_priors({0: 0.0, 1: 1.0, 2: 0.5, 3: 0.1})
    assert p.draw(1, 0, 4)[0] == 2 and p.draw(1, 0, 4)[-2:] in ([0, 1], [1, 0])


def test_load_priors_needs_a_source_and_a_rate(tmp_path):
    f = tmp_path / "p.jsonl"
    f.write_text('{"id": "a", "pass_rate": 0.25, "k": 16, "source": "anchor-3b run 1"}\n{"id": "zz", "pass_rate": 1, "source": "s"}\n')
    assert pp.load_priors(f, ["b", "a"]) == {1: 0.25}
    f.write_text('{"id": "a", "pass_rate": 0.25}\n')
    with pytest.raises(ValueError):
        pp.load_priors(f, ["a"])
    f.write_text('{"id": "a", "pass_rate": 1.5, "source": "s"}\n')
    with pytest.raises(ValueError):
        pp.load_priors(f, ["a"])


# ---------------------------------------------------------------- frontier: GRESO pre-rollout filtering
def test_greso_skip_probability_follows_the_zero_variance_run():
    p = pool(n=3, pre_filter=True)
    assert p.skip_probability(0) == 0.0
    p.record(0, 1, 8, 0, 0)                          # all fail: hard, z = 1
    assert (p.zrun[0], p.zkind[0]) == (1, "hard") and p.skip_probability(0) == pytest.approx(1 - 0.5)
    p.record(0, 2, 8, 0, 0)
    assert p.skip_probability(0) == pytest.approx(1 - 0.5 ** 2)
    p.record(1, 1, 8, 8, 0)
    p.record(1, 2, 8, 8, 0)
    p.record(1, 3, 8, 0, 0)                          # class changes: the run restarts at 1
    assert (p.zrun[1], p.zkind[1]) == (1, "hard")
    p.record(2, 1, 8, 0, 0)
    p.record(2, 2, 8, 4, 0)                          # mixed: the run ends
    assert p.zrun[2] == 0 and p.skip_probability(2) == 0.0
    p.record(2, 3, 32, 0, 0, kind="recheck")         # re-checks are not part of the trace
    assert p.zrun[2] == 0


def test_greso_exploration_probability_adapts_and_is_floored():
    p = pool(n=2, pre_filter={"step": 0.1, "p_min": 0.3})
    p.note_zero_variance(10, 5, 0)                   # easy share 0.5 >= 0.0833: lower; hard 0 < 0.1667: raise
    assert p.p_explore == {"easy": pytest.approx(0.4), "hard": pytest.approx(0.6)}
    for _ in range(5):
        p.note_zero_variance(10, 5, 5)
    assert p.p_explore == {"easy": pytest.approx(0.3), "hard": pytest.approx(0.3)}


def test_greso_draw_is_seeded_and_fills_with_skipped_prompts():
    a, b = (pool(n=6, park_after=5, pre_filter={"p_init": 0.05, "p_min": 0.05}) for _ in range(2))  # not parked: stays drawable
    for q in (a, b):
        for i in range(4):
            q.record(i, 1, 8, 0, 0)
            q.record(i, 2, 8, 0, 0)                  # z = 2: skip probability 1 - 0.05^2, almost always skipped
    assert a.draw(3, 0, 2) == b.draw(3, 0, 2) and set(a.draw(3, 0, 2)) == {4, 5}
    assert len(a.draw(4, 0, 6)) == 6 and a.prefilter_skipped > 0


# ---------------------------------------------------------------- frontier: Knapsack RL budget
def test_knapsack_keeps_the_total_and_follows_the_value():
    p = pool(n=6, budget={"n_low": 2, "n_up": 16})
    for i, passes in ((0, 4), (1, 7), (2, 8), (3, 0)):
        p.record(i, 1, 8, passes, 0)
    n = p.allocate([0, 1, 2, 3, 4, 5], 8)
    assert sum(n) == 48 and n[4] == n[5] == 8        # unvisited prompts keep k
    assert n[2] == 2                                 # p = 1: n_low
    assert n[1] > n[0] > 2                           # p = 0.875 needs more samples than p = 0.5 for a mixed group
    assert n[3] >= 2 and all(2 <= x <= 16 for x in n)


def test_knapsack_spare_budget_goes_to_zero_pass_prompts_first_and_respects_n_up():
    p = pool(n=3, budget={"n_low": 2, "n_up": 12})
    p.record(0, 1, 8, 8, 0)
    p.record(1, 1, 8, 0, 0)
    p.record(2, 1, 8, 0, 0)
    assert p.allocate([0, 1, 2], 8) == [2, 11, 11]
    assert p.allocate([0, 1], 8) == [4, 12]          # zero-pass first up to n_up, then the rest


def test_budget_config_and_refusals():
    with pytest.raises(pp.PromptPoolConfigError):
        cfg(budget={"n_low": 2, "n_up": 4})          # k = 8 above n_up
    with pytest.raises(pp.PromptPoolConfigError):
        cfg(budget={"n_low": 1})
    with pytest.raises(pp.PromptPoolConfigError):
        cfg(budget={"n_low": 2, "n_up": 8})          # n_up = k: nothing to move
    with pytest.raises(pp.PromptPoolConfigError):
        pp.check_combination(cfg(budget=True), sampler_kind="quant", route_replay=True, screen=None)
    pp.check_combination(cfg(budget=True), sampler_kind="quant", route_replay=False, screen=None)


# ---------------------------------------------------------------- frontier: hints
def test_hint_config_has_no_default_text():
    with pytest.raises(pp.PromptPoolConfigError):
        cfg(hints=True)                              # file and template must be given
    with pytest.raises(pp.PromptPoolConfigError):
        cfg(hints={"file": "h", "template": "t", "fractions": [0.25, 0.5]})
    assert cfg(hints={"file": "h", "template": "t"})["hints"]["fractions"] == [0.5, 0.25]


def test_cut_hint_keeps_whole_lines():
    text = "step one\nstep two\nstep three\n"
    assert pp.cut_hint(text, 0.5) == "step one\n" and pp.cut_hint(text, 1.0) == text and pp.cut_hint("abcdef", 0.5) == "abc"


class _TextTask:
    def __init__(self, texts):
        self.train_text = [(f"e{i}", t) for i, t in enumerate(texts)]
        self._items = {}
        self.train = [self.encode_variant(e, t) for e, t in self.train_text]

    def encode_variant(self, env_id, text):
        ids = [ord(c) % 16 for c in text]
        self._items[tuple(ids)] = env_id
        return ids


def test_hint_builder_checks_provenance_template_and_length(tmp_path):
    task = _TextTask(["x" * 30, "y" * 40])                 # longest train prompt: 40 ids
    hf, tf = tmp_path / "h.jsonl", tmp_path / "t.txt"
    tf.write_text("{statement}|{hint}")
    hcfg = cfg(hints={"file": str(hf), "template": str(tf)})
    hf.write_text('{"id": "e0", "hint": "abc", "provenance": {"author_type": "model", "source": "m"}}\n')
    with pytest.raises(ValueError):
        pp.hint_builder(hcfg["hints"], task, pp.PromptPool(["e0", "e1"], hcfg, 1))
    hf.write_text('{"id": "e0", "hint": "ab\\ncd", "provenance": {"author_type": "human", "source": "team"}}\n'
                  '{"id": "e1", "hint": "' + "z" * 40 + '", "provenance": {"author_type": "human", "source": "team"}}\n')
    p = pp.PromptPool(["e0", "e1"], hcfg, 1)
    build = pp.hint_builder(hcfg["hints"], task, p)
    assert p.has_hint == [True, False]               # e1: 40 + 1 + 20 (or 10) ids, over 40 at every fraction
    ids = build(0)
    assert len(ids) == 30 + 1 + 3 and task._items[tuple(ids)] == "e0"   # "x"*30 + "|" + "ab\n"
    tf.write_text("{statement} only")
    with pytest.raises(ValueError):
        pp.hint_builder(hcfg["hints"], task, pp.PromptPool(["e0", "e1"], hcfg, 1))


def test_hinted_visits_anneal_graduate_and_leave_plain_statistics_alone():
    p = pool(n=2, hints={"file": "h", "template": "t", "fractions": [0.5, 0.25], "anneal_at": 0.5, "max_hint_draws": 3})
    p.has_hint[0] = True
    p.record(0, 1, 8, 0, 0)
    p.record(0, 2, 8, 0, 0)
    assert p.status[0] == "parked_hard" and p.hint_eligible() == [0] and p.hint_fraction(0) == 0.5
    before = (p.passes[0], p.samples[0], p.alpha[0], p.beta[0], list(p.recent[0]))
    assert p.record_hint(0, 3, 8, 2) == []           # 0.25 < anneal_at
    assert p.record_hint(0, 4, 8, 6) == ["hint_annealed"] and p.hint_fraction(0) == 0.25
    assert (p.passes[0], p.samples[0], p.alpha[0], p.beta[0], list(p.recent[0])) == before
    assert p.record_hint(0, 5, 8, 4) == ["hint_annealed", "hint_graduated"]
    assert p.status[0] == "active" and 0 in p.eligible() and p.recent[0] == [] and p.hint_eligible() == []


def test_frontier_state_round_trip_is_exact():
    blk = {"selection": "learnability", "priors": {"file": "x"}, "pre_filter": True, "budget": True,
           "hints": {"file": "h", "template": "t"}}
    p = pool(n=8, **blk)
    p.set_priors({0: 0.3})
    p.has_hint[1] = True
    p.record(1, 1, 8, 0, 0)
    p.record(1, 2, 8, 0, 0)
    p.record_hint(1, 3, 8, 5)
    p.note_zero_variance(8, 1, 3)
    p.draw(4, 0, 4)
    st = json.loads(json.dumps(p.state_dict()))
    q = pool(n=8, **blk)
    q.load_state_dict(st)
    assert q.state_dict() == p.state_dict() and q.draw(5, 0, 4) == p.draw(5, 0, 4)
    assert q.allocate([0, 1, 2], 8) == p.allocate([0, 1, 2], 8)


def test_the_pool_and_the_online_rescreen_are_refused_together():
    with pytest.raises(pp.PromptPoolConfigError):
        pp.check_combination(cfg(), sampler_kind="policy", route_replay=False, screen=None, rescreen_every=5)
    pp.check_combination(cfg(), sampler_kind="policy", route_replay=False, screen=None, rescreen_every=0)
