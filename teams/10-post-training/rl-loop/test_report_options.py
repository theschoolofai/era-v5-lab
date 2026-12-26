"""Opt-in RL report and loss options from "How to Fit End-to-End Scaling Laws" (Cai, Roberts, Malladi, 16 Dec 2026).

Three options, each absent by default so a run that does not ask for them computes and logs what it did before:

- `heldout_pass_at_k`: unbiased pass@k, with a bootstrap interval over problems and -ln of the mean, on the held-out samples a run already draws
  (heldout.parse_ks / check_ks / pass_at_k / correct_counts / coverage). It needs k <= eval_k and 0/1 rewards, and says so when it cannot.
- `search_report` (+ `active_params`): per step and in total, the completion tokens the rollouts generated against the tokens of the groups that gave
  a gradient (rollout.search_learning_counts / total_search_learning), and analytic FLOPs when N is given.
- `clip_eps_high`: DAPO's clip-higher for the token-level PPO clips (grpo.policy_loss), refused for objective_v1, decoupled_objective_v1 and gspo.

Hand-worked numbers, a brute-force check of the pass@k formula, bit-for-bit agreement with the old loss when the option is absent, and real
`train.train` runs on the scripted task.
"""
from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path

import pytest
import torch
import yaml

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import grpo  # noqa: E402
import heldout  # noqa: E402
import rollout  # noqa: E402
import train  # noqa: E402

PROTOCOL = {"test_fixture": True}


# --- pass@k --------------------------------------------------------------------------------------------------------------
def test_parse_ks_takes_a_list_or_a_comma_string_sorts_and_drops_repeats():
    assert heldout.parse_ks("1,4,32") == [1, 4, 32]
    assert heldout.parse_ks([4, 1, 4]) == [1, 4]
    assert heldout.parse_ks(" 2 , 8 ") == [2, 8]
    assert heldout.parse_ks(["3"]) == [3]


@pytest.mark.parametrize("bad", ["", [], "0", [0], [-1], "1,a", [True], [1.5], [3.0], "2,,-4", None, "²", ["4²"]])
def test_parse_ks_refuses_anything_that_is_not_a_positive_integer(bad):
    with pytest.raises((ValueError, TypeError)):
        heldout.parse_ks(bad)


def test_check_ks_refuses_a_k_the_samples_cannot_give():
    heldout.check_ks([1, 4], 4)
    with pytest.raises(ValueError, match="eval_k is 4"):
        heldout.check_ks([1, 5], 4)


def test_pass_at_k_is_the_unbiased_estimator_on_hand_worked_cases():
    assert heldout.pass_at_k(4, 1, 1) == pytest.approx(0.25)
    assert heldout.pass_at_k(4, 1, 2) == pytest.approx(0.5)             # 1 - C(3,2) / C(4,2)
    assert heldout.pass_at_k(4, 2, 2) == pytest.approx(5 / 6)           # 1 - C(2,2) / C(4,2)
    assert heldout.pass_at_k(4, 1, 4) == 1.0                            # all four are drawn: the one correct sample is among them
    assert heldout.pass_at_k(4, 0, 4) == 0.0 and heldout.pass_at_k(4, 4, 1) == 1.0
    for bad in ((4, 5, 1), (4, -1, 1), (4, 1, 0), (4, 1, 5)):
        with pytest.raises(ValueError):
            heldout.pass_at_k(*bad)


def test_pass_at_k_equals_the_share_of_k_subsets_with_a_correct_sample_by_brute_force():
    for n in range(1, 8):
        for c in range(n + 1):
            samples = [1] * c + [0] * (n - c)
            for k in range(1, n + 1):
                subsets = list(itertools.combinations(range(n), k))
                hit = sum(any(samples[i] for i in s) for s in subsets)
                assert heldout.pass_at_k(n, c, k) == pytest.approx(hit / len(subsets)), (n, c, k)


def test_correct_counts_recovers_binary_rewards_and_refuses_partial_credit():
    assert heldout.correct_counts([0.0, 0.25, 1.0, 0.5], 4) == [0, 1, 4, 2]
    assert heldout.correct_counts([1 / 3, 2 / 3, 0.0], 3) == [1, 2, 0]    # means that are not exact floats still round to a whole count
    assert heldout.correct_counts([0.3, 1.0], 4) is None                  # 0.3 x 4 = 1.2: some sample earned partial credit
    assert heldout.correct_counts([0.3], 10) == [3]
    assert heldout.correct_counts([1.5], 4) is None and heldout.correct_counts([-0.25], 4) is None


def test_coverage_on_hand_worked_scores():
    got = heldout.coverage([0.0, 0.25, 1.0, 0.5], 4, [1, 2, 4])
    assert got["n"] == 4 and got["problems"] == 4 and got["binary"] is True
    pk = got["pass_at_k"]
    assert pk["1"]["mean"] == pytest.approx(0.4375)
    assert pk["2"]["mean"] == pytest.approx((0 + 0.5 + 1 + 5 / 6) / 4, abs=1e-6)
    assert pk["4"]["mean"] == pytest.approx(0.75)                          # the all-fail problem is the only one that never passes
    assert pk["1"]["neg_log"] == pytest.approx(-math.log(0.4375), abs=1e-6)
    assert pk["1"]["mean"] <= pk["2"]["mean"] <= pk["4"]["mean"]
    for v in pk.values():
        assert v["ci_low"] <= v["mean"] <= v["ci_high"]


def test_coverage_is_deterministic_for_a_seed_and_says_when_it_cannot_be_computed():
    a = heldout.coverage([0.0, 0.5, 1.0, 0.25, 0.75], 4, [1, 2], seed=3)
    assert a == heldout.coverage([0.0, 0.5, 1.0, 0.25, 0.75], 4, [1, 2], seed=3)
    zero = heldout.coverage([0.0, 0.0], 4, [1])
    assert zero["pass_at_k"]["1"]["mean"] == 0.0 and zero["pass_at_k"]["1"]["neg_log"] is None   # -ln 0 is not a number JSON can hold
    json.dumps(zero)
    partial = heldout.coverage([0.3, 1.0], 4, [1])
    assert partial == {"n": 4, "problems": 2, "binary": False}
    with pytest.raises(ValueError, match="at least one problem"):
        heldout.coverage([], 4, [1])
    with pytest.raises(ValueError, match="eval_k"):
        heldout.coverage([0.5], 4, [8])


# --- search against learning ---------------------------------------------------------------------------------------------
def test_search_learning_counts_on_hand_worked_groups():
    got = rollout.search_learning_counts([10, 20, 30], [True, False, True])
    assert got == {"groups": 3, "kept_groups": 2, "dropped_groups": 1, "rollout_tokens": 60, "kept_tokens": 40, "dropped_tokens": 20}
    assert rollout.search_learning_counts([5], [False]) == {"groups": 1, "kept_groups": 0, "dropped_groups": 1, "rollout_tokens": 5,
                                                            "kept_tokens": 0, "dropped_tokens": 5}
    assert rollout.search_learning_counts([], [])["rollout_tokens"] == 0
    with pytest.raises(ValueError):
        rollout.search_learning_counts([1, 2], [True])


def test_total_search_learning_adds_the_steps_and_gives_the_share_and_the_flops():
    steps = [rollout.search_learning_counts([10, 20, 30], [True, False, True]), rollout.search_learning_counts([40], [True])]
    got = rollout.total_search_learning(steps)
    assert (got["rollout_tokens"], got["kept_tokens"], got["dropped_tokens"], got["groups"], got["dropped_groups"]) == (100, 80, 20, 4, 1)
    assert got["kept_token_share"] == 0.8 and "flops" not in got and got["steps_counted"] == 2
    fl = rollout.total_search_learning(steps, active_params=1000, ppo_epochs=2)["flops"]
    assert fl["search"] == 2 * 1000 * 100 and fl["learning"] == 6 * 1000 * 2 * 80 and fl["active_params"] == 1000 and fl["ppo_epochs"] == 2
    assert rollout.total_search_learning([]) == {}
    assert rollout.total_search_learning([rollout.search_learning_counts([0], [False])])["kept_token_share"] is None
    for bad in ({"active_params": 0}, {"active_params": 5, "ppo_epochs": 0}):
        with pytest.raises(ValueError):
            rollout.total_search_learning(steps, **bad)


# --- clip-higher ---------------------------------------------------------------------------------------------------------
def _one_token(ratio, adv, algo="dr_grpo", **kw):
    """policy_loss on one row of one token whose ratio is `ratio` and whose advantage is `adv`; returns (loss, grad wrt new_lp, stats)."""
    old = torch.zeros(1, 1)
    new = (old + math.log(ratio)).requires_grad_(True)
    loss, st = grpo.policy_loss(new, old, torch.tensor([adv]), torch.ones(1, 1), algo, **kw)
    loss.backward()
    return float(loss), float(new.grad), st


def test_the_default_loss_is_the_symmetric_clip_bit_for_bit():
    for algo in ("grpo", "dr_grpo", "rloo", "cispo"):
        for ratio in (0.7, 0.95, 1.1, 1.25, 1.5):
            for adv in (-2.0, 2.0):
                a = _one_token(ratio, adv, algo, clip_eps=0.2)
                b = _one_token(ratio, adv, algo, clip_eps=0.2, clip_eps_high=0.2)
                assert a[0] == b[0] and a[1] == b[1] and a[2] == b[2], (algo, ratio, adv)


def test_clip_higher_lets_a_ratio_between_the_two_upper_bounds_keep_its_gradient():
    loss, grad, st = _one_token(1.25, 2.0, clip_eps=0.2)                      # above 1.2: clipped, no gradient
    assert loss == pytest.approx(-2.4) and grad == 0.0 and st["clip_frac"] == 1.0
    loss, grad, st = _one_token(1.25, 2.0, clip_eps=0.2, clip_eps_high=0.28)  # below 1.28: not clipped
    assert loss == pytest.approx(-2.5) and grad == pytest.approx(-2.5) and st["clip_frac"] == 0.0
    loss, grad, st = _one_token(1.3, 2.0, clip_eps=0.2, clip_eps_high=0.28)   # above 1.28: clipped at 1.28
    assert loss == pytest.approx(-2.56) and grad == 0.0 and st["clip_frac"] == 1.0


def test_clip_higher_leaves_the_lower_bound_alone():
    base = _one_token(0.7, -2.0, clip_eps=0.2)
    assert base[0] == pytest.approx(1.6) and base[1] == 0.0 and base[2]["clip_frac"] == 1.0
    assert _one_token(0.7, -2.0, clip_eps=0.2, clip_eps_high=0.5) == base
    assert _one_token(0.7, -2.0, clip_eps=0.2, clip_eps_high=0.0) == base
    # a larger lower clip moves the lower bound, so the two knobs are independent
    assert _one_token(0.7, -2.0, clip_eps=0.4, clip_eps_high=0.28)[2]["clip_frac"] == 0.0


def test_cispo_uses_the_upper_bound_too():
    new_lp = math.log(1.25)
    assert _one_token(1.25, 2.0, "cispo", clip_eps=0.2)[0] == pytest.approx(-1.2 * new_lp * 2.0)
    assert _one_token(1.25, 2.0, "cispo", clip_eps=0.2, clip_eps_high=0.28)[0] == pytest.approx(-1.25 * new_lp * 2.0)


def test_clip_higher_is_refused_for_gspo_and_for_a_bad_value():
    with pytest.raises(ValueError, match="gspo"):
        _one_token(1.1, 1.0, "gspo", clip_eps=0.0003, clip_eps_high=0.0004)
    for bad in (-0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="clip_eps_high"):
            _one_token(1.1, 1.0, clip_eps=0.2, clip_eps_high=bad)


# --- configuration -------------------------------------------------------------------------------------------------------
def _cfg(out: Path, steps: int = 2, **train_kw) -> dict:
    cfg = yaml.safe_load((HERE / "config" / "smoke_objective_v1.yaml").read_text())
    cfg["out_dir"] = str(out)
    cfg["verbose"] = False
    cfg["train"].update(steps=steps, eval_every=steps, state_every=steps, state_dir=str(out / "state"), **train_kw)
    return cfg


def test_only_clip_eps_high_changes_the_state_identity_the_reports_do_not():
    named = [("w", torch.zeros(2, 2))]
    cfg = _cfg(Path("/nonexistent"))
    base = train.state_identity(cfg, named, protocol=PROTOCOL)
    for key, value in (("heldout_pass_at_k", [1, 4]), ("search_report", True), ("active_params", 123)):
        cfg["train"][key] = value
        assert train.state_identity(cfg, named, protocol=PROTOCOL) == base, key        # reporting only: a resume may switch it
    cfg["train"]["clip_eps_high"] = None
    assert train.state_identity(cfg, named, protocol=PROTOCOL) == base                 # absent and null are the same run
    cfg["train"]["clip_eps_high"] = 0.28
    assert train.state_identity(cfg, named, protocol=PROTOCOL) != base                 # it changes the loss
    other = dict(cfg["train"], clip_eps_high=0.3)
    assert train.state_identity({**cfg, "train": other}, named, protocol=PROTOCOL) != train.state_identity(cfg, named, protocol=PROTOCOL)


@pytest.mark.parametrize("extra, match", [
    ({"clip_eps_high": 0.28}, "contract|symmetric"),                      # objective_v1 (the smoke config's algo)
    ({"algo": "decoupled_objective_v1", "clip_eps_high": 0.28}, "contract|symmetric"),
    ({"algo": "gspo", "clip_eps_high": 0.28}, "gspo"),
    ({"algo": "grpo", "clip_eps_high": -1}, "clip_eps_high"),
    ({"heldout_pass_at_k": [1, 8], "eval_k": 4}, "eval_k"),
    ({"heldout_pass_at_k": "1,x"}, "positive integers"),
    ({"heldout_pass_at_k": []}, "at least one k"),
    ({"active_params": 100}, "search_report"),
    ({"search_report": True, "active_params": 0}, "active_params"),
])
def test_a_bad_option_is_refused_before_any_model_loads(tmp_path, monkeypatch, extra, match):
    monkeypatch.setattr(train, "build_model", lambda *a, **kw: pytest.fail("the model must not load"), raising=False)
    with pytest.raises(ValueError, match=match):
        train.train(_cfg(tmp_path / "bad", **extra))


# --- real runs ------------------------------------------------------------------------------------------------------------
REAL_TRAIN = train.train  # taken at import, before any test patches it: a second _inject in one test must replace the first, not stack on it


def _inject(monkeypatch, **extra):
    def wrapped(cfg):
        cfg["train"].update(extra)
        return REAL_TRAIN(cfg)

    monkeypatch.setattr(train, "train", wrapped)


HELDOUT_REWARDS = [1, 0, 1, 0,      # the first held-out evaluation (step 0): two of four samples correct
                   1, 1, 1, 0]      # the second (the last step): three of four


def _scripted_heldout_reward(monkeypatch, base):
    """The scripted task scores every held-out sample 0; make it follow HELDOUT_REWARDS in call order (a reward that does not look at the completion)."""
    real = base.ScriptedTask.reward

    def reward(self, prompt, completion):
        if tuple(prompt) not in self.scripts:
            self._h = getattr(self, "_h", 0) + 1
            return float(HELDOUT_REWARDS[self._h - 1])
        return real(self, prompt, completion)

    monkeypatch.setattr(base.ScriptedTask, "reward", reward)


SCRIPTS = lambda base: {base.ALL_PASS: [1, 1, 1, 1], base.ALL_FAIL: [0, 0, 0, 0], base.MIXED: [0, 1, 0, 1]}  # noqa: E731


def test_a_default_run_writes_none_of_the_new_fields(monkeypatch, tmp_path):
    import test_rl_loop as base

    s, _, recs, _ = base._run(monkeypatch, tmp_path, "plain", SCRIPTS(base), steps=2)
    assert "heldout_coverage" not in s and "search_learning" not in s
    assert all("search_learning" not in r for r in recs)
    for line in (tmp_path / "plain" / "evals.jsonl").read_text().splitlines():
        assert "coverage" not in json.loads(line)


def test_a_real_run_records_pass_at_k_on_every_held_out_evaluation_and_in_the_summary(monkeypatch, tmp_path):
    import test_rl_loop as base

    _scripted_heldout_reward(monkeypatch, base)
    _inject(monkeypatch, eval_k=4, heldout_pass_at_k=[1, 2, 4])
    s, _, _, _ = base._run(monkeypatch, tmp_path, "cov", SCRIPTS(base), steps=2)
    held = [json.loads(x) for x in (tmp_path / "cov" / "evals.jsonl").read_text().splitlines() if json.loads(x)["name"] == "heldout"]
    assert len(held) == 2
    assert [h["scores"] for h in held] == [[0.5], [0.75]] and all(h["k"] == 4 for h in held)
    for h in held:
        assert h["coverage"]["binary"] is True and h["coverage"]["problems"] == 1 and h["coverage"]["n"] == 4
    first, last = (h["coverage"]["pass_at_k"] for h in held)
    assert first["1"]["mean"] == pytest.approx(0.5) and first["2"]["mean"] == pytest.approx(5 / 6, abs=1e-6)   # n = 4, c = 2
    assert first["4"]["mean"] == 1.0 and first["1"]["neg_log"] == pytest.approx(math.log(2), abs=1e-6)
    assert last["1"]["mean"] == pytest.approx(0.75) and last["2"]["mean"] == 1.0                          # n = 4, c = 3: no pair of two misses
    assert last["1"]["neg_log"] == pytest.approx(-math.log(0.75), abs=1e-6)
    hc = s["heldout_coverage"]
    assert hc["ks"] == [1, 2, 4] and hc["start"] == held[0]["coverage"] and hc["end"] == held[-1]["coverage"] and hc["start"] != hc["end"]
    assert json.loads((tmp_path / "cov" / "summary.json").read_text())["heldout_coverage"] == hc


def test_a_run_with_partial_credit_held_out_rewards_says_binary_false(monkeypatch, tmp_path):
    import test_rl_loop as base

    real = base.ScriptedTask.reward
    monkeypatch.setattr(base.ScriptedTask, "reward",
                        lambda self, prompt, completion: 0.3 if tuple(prompt) not in self.scripts else real(self, prompt, completion))
    _inject(monkeypatch, eval_k=4, heldout_pass_at_k="1,2")
    s, _, _, _ = base._run(monkeypatch, tmp_path, "partial", SCRIPTS(base), steps=1)
    assert s["heldout_coverage"]["start"] == {"n": 4, "problems": 1, "binary": False}


def test_a_real_run_splits_generated_tokens_from_trained_tokens_per_step_and_in_total(monkeypatch, tmp_path):
    import test_rl_loop as base

    seen = []
    real = train.rollout.search_learning_counts
    monkeypatch.setattr(train.rollout, "search_learning_counts", lambda gt, kept: (seen.append((list(gt), list(kept))), real(gt, kept))[1])
    _inject(monkeypatch, search_report=True, active_params=1000)
    s, _, recs, _ = base._run(monkeypatch, tmp_path, "search", SCRIPTS(base), steps=2, ppo_epochs=2)
    assert len(seen) == 2
    for (group_tokens, kept), r in zip(seen, recs):
        assert len(group_tokens) == 3 and sorted(kept) == [False, False, True]               # the two tied groups are dropped, the mixed one trains
        assert all(4 <= x <= 12 for x in group_tokens)                                       # k = 4 rows of 1 to 3 completion tokens
        sl = r["search_learning"]
        assert sl["rollout_tokens"] == sum(group_tokens) and sl["kept_tokens"] == sum(t for t, k in zip(group_tokens, kept) if k)
        assert sl["groups"] == 3 and sl["kept_groups"] == 1 and sl["dropped_groups"] == 2 == r["groups_dropped"]
        assert sl["rollout_tokens"] == sl["kept_tokens"] + sl["dropped_tokens"]
    total = s["search_learning"]
    assert total["steps_counted"] == 2 == s["steps"]                                         # every step of this run is in the total
    assert total["rollout_tokens"] == sum(r["search_learning"]["rollout_tokens"] for r in recs)
    assert total["kept_token_share"] == pytest.approx(total["kept_tokens"] / total["rollout_tokens"], abs=1e-6)
    assert total["flops"]["search"] == 2 * 1000 * total["rollout_tokens"]
    assert total["flops"]["learning"] == 6 * 1000 * 2 * total["kept_tokens"] and total["flops"]["ppo_epochs"] == 2
    assert json.loads((tmp_path / "search" / "summary.json").read_text())["search_learning"] == total


def test_search_report_without_active_params_gives_no_flops(monkeypatch, tmp_path):
    import test_rl_loop as base

    _inject(monkeypatch, search_report=True)
    s, _, _, _ = base._run(monkeypatch, tmp_path, "nofl", SCRIPTS(base), steps=1)
    assert "flops" not in s["search_learning"]


def test_clip_eps_high_equal_to_clip_eps_is_the_same_run_and_a_larger_one_reaches_the_loss(monkeypatch, tmp_path):
    import test_rl_loop as base

    seen = []
    real = train.grpo.policy_loss
    monkeypatch.setattr(train.grpo, "policy_loss", lambda *a, **kw: (seen.append(kw.get("clip_eps_high", "absent")), real(*a, **kw))[1])
    s0, _, r0, _ = base._run(monkeypatch, tmp_path, "sym", SCRIPTS(base), steps=2)
    assert seen and set(seen) == {None}                                                  # the default run passes no upper bound
    seen.clear()
    _inject(monkeypatch, clip_eps_high=0.2)
    s1, _, r1, _ = base._run(monkeypatch, tmp_path, "same", SCRIPTS(base), steps=2)
    assert set(seen) == {0.2}
    assert [r["loss"] for r in r0] == [r["loss"] for r in r1] and s0["trainable_weight_change"] == s1["trainable_weight_change"]
    seen.clear()
    _inject(monkeypatch, clip_eps_high=0.28)
    s2, _, r2, _ = base._run(monkeypatch, tmp_path, "high", SCRIPTS(base), steps=2)
    assert set(seen) == {0.28} and all(math.isfinite(r["loss"]) for r in r2) and s2["algo"] == "grpo"


# --- Team 12's and Team 10's reviews of #2319 at 46a69c19: a resumed run reads each held-out evaluation at its own k, and partial credit is judged per sample ---

def test_coverage_judges_partial_credit_on_the_samples_when_it_knows_them():
    assert heldout.correct_counts([0.5, 0.5], 2) == [1, 1]                       # the means alone look like whole counts ...
    assert heldout.coverage([0.5, 0.5], 2, [1])["binary"] is True                # ... so without the samples they are read as binary (documented), as before
    assert heldout.coverage([0.5, 0.5], 2, [1], rewards_binary=False) == {"n": 2, "problems": 2, "binary": False}      # with them, partial credit is named
    ok = heldout.coverage([0.5, 0.5], 2, [1], rewards_binary=True)
    assert ok["binary"] is True and ok["pass_at_k"]["1"]["mean"] == 0.5
    assert heldout.coverage([0.3, 1.0], 4, [1], rewards_binary=True) == {"n": 4, "problems": 2, "binary": False}      # a mean that is not a whole count is never binary


def test_step_coverage_reads_scores_at_the_k_they_were_measured_at():
    scores = [0.25, 0.5, 1.0, 0.0]
    right = train.step_coverage(scores, 4, True, [1], 0)
    assert right["n"] == 4 and right["pass_at_k"]["1"]["mean"] == 0.4375          # the mean of the means, which is pass@1 at any n
    full = train.step_coverage(scores, 4, True, [1, 2, 4], 0)
    assert full["pass_at_k"]["4"]["mean"] == 0.75 and "skipped_ks" not in full
    cut = train.step_coverage(scores, 4, True, [1, 4, 32], 0)                     # a k above the n of the record cannot be estimated from it
    assert cut["n"] == 4 and cut["skipped_ks"] == [32] and set(cut["pass_at_k"]) == {"1", "4"}
    only = train.step_coverage(scores, 4, True, [8, 32], 0)
    assert only == {"n": 4, "problems": 4, "skipped_ks": [8, 32]}
    wrong = heldout.coverage(scores, 32, [1, 4], seed=0)                          # the old reading: n=4 scores taken as n=32
    assert wrong["pass_at_k"]["4"]["mean"] != full["pass_at_k"]["4"]["mean"]


def _held(tmp_path, name):
    return [json.loads(x) for x in (tmp_path / name / "evals.jsonl").read_text().splitlines() if json.loads(x)["name"] == "heldout"]


def test_a_resume_with_another_eval_k_reads_the_start_scores_at_the_k_they_were_measured_at(tmp_path):
    """The case both reviews describe, run for real: step 0 measured at eval_k 2, the run stopped and resumed with eval_k 4 and the report switched on.
    The summary's `start` must say n = 2 (its own k), name the k it cannot give, and `end` is read at 4."""
    import copy
    import test_resume_state as rs

    cfg = rs.base_cfg(tmp_path / "split", 4)
    cfg["train"]["eval_k"] = 2
    cfg["train"]["max_steps_this_call"] = 2
    first = train.train(copy.deepcopy(cfg))
    assert first["status"] == "PAUSED_AT_DEADLINE"
    cfg["train"].pop("max_steps_this_call")
    cfg["train"].update(eval_k=4, heldout_pass_at_k=[1, 4])                      # neither key is in the run identity: a resume may take both
    summary = train.train(copy.deepcopy(cfg))
    held = [json.loads(x) for x in (tmp_path / "split" / "evals.jsonl").read_text().splitlines() if json.loads(x)["name"] == "heldout"]
    assert [h["k"] for h in held][0] == 2 and held[-1]["k"] == 4                 # step 0 was measured at 2, the last evaluation at 4
    hc = summary["heldout_coverage"]
    assert hc["start"]["n"] == 2 and hc["start"]["skipped_ks"] == [4] and set(hc["start"]["pass_at_k"]) == {"1"}
    assert hc["end"]["n"] == 4 and set(hc["end"]["pass_at_k"]) == {"1", "4"} and "skipped_ks" not in hc["end"]
    old = heldout.coverage(held[0]["scores"], 4, [1, 4], seed=cfg["seed"])        # what the summary said before: the n=2 scores read as n=4
    assert old["n"] == 4 != hc["start"]["n"]


def test_a_real_run_records_whether_every_sample_scored_zero_or_one_and_names_partial_credit_the_means_hide(monkeypatch, tmp_path):
    import test_rl_loop as base

    flips = iter([0.5, 0.5, 0.5, 0.5])                                            # four samples of one problem, each half a point: the mean is 0.5, a whole count of 2 over 4
    real = base.ScriptedTask.reward
    monkeypatch.setattr(base.ScriptedTask, "reward",
                        lambda self, prompt, completion: next(flips, 0.5) if tuple(prompt) not in self.scripts else real(self, prompt, completion))
    _inject(monkeypatch, eval_k=4, heldout_pass_at_k="1,2")
    s, _, _, _ = base._run(monkeypatch, tmp_path, "means", SCRIPTS(base), steps=1)
    held = _held(tmp_path, "means")
    assert held[0]["scores"] == [0.5] and held[0]["binary_rewards"] is False                  # the mean 0.5 x 4 = 2 passes the old check
    assert held[0]["coverage"] == {"n": 4, "problems": 1, "binary": False}
    assert s["heldout_coverage"]["start"] == {"n": 4, "problems": 1, "binary": False}

