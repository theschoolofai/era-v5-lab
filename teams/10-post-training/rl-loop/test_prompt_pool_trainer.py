"""train.prompt_sampler inside the real trainer: absent changes nothing; present, every step trains on min(target, mixed found)
groups, the start gate stops a run with no signal, refill rounds, the visit cap and the stop rule end runs cleanly, and a stopped and
resumed run equals the uninterrupted one. Tiny random OLMoE on CPU, toy and scripted tasks: fixtures, not training data.

    python -m pytest teams/10-post-training/rl-loop/test_prompt_pool_trainer.py -q -p no:cacheprovider
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import prompt_pool  # noqa: E402
import test_resume_state as R  # noqa: E402
import train  # noqa: E402
from test_rl_loop import _TINY, ScriptedTask  # noqa: E402

PROTOCOL = {"test_fixture": True}
SCRUB = R.TIMING | {"seconds", "write_s", "saved_unix", "rollout_s", "score_s"}


def scrub(x):
    """A row without wall-clock fields, at any depth (the pool's re-check record carries its own seconds)."""
    if isinstance(x, dict):
        return {k: scrub(v) for k, v in x.items() if k not in SCRUB}
    if isinstance(x, list):
        return [scrub(v) for v in x]
    return x


def rows(out: Path, name: str) -> list[dict]:
    return [scrub(json.loads(line)) for line in (out / name).read_text().splitlines() if line.strip()]


# 24 distinct prompts of 4 token ids below the tiny model's vocabulary of 16: 12 mixed, 6 always pass, 6 always fail
PROMPTS = [(i % 16, i // 16 + 1, (i * 5 + 2) % 16, (i * 7 + 3) % 16) for i in range(24)]
assert len(set(PROMPTS)) == 24 and [2, 4, 6, 8] not in [list(p) for p in PROMPTS]  # distinct, and none is the held-out prompt
MIXED_IDX, PASS_IDX, FAIL_IDX = set(range(0, 12)), set(range(12, 18)), set(range(18, 24))


def scripts(mixed=MIXED_IDX, passing=PASS_IDX, failing=FAIL_IDX):
    out = {}
    for i, p in enumerate(PROMPTS):
        if i in mixed:
            out[p] = [1, 0, 1, 0]
        elif i in passing:
            out[p] = [1, 1, 1, 1]
        elif i in failing:
            out[p] = [0, 0, 0, 0]
    return out


def scripted_cfg(tmp_path, name, block, steps=4, **train_extra):
    return {"seed": 1234, "device": "cpu", "out_dir": str(tmp_path / name), "verbose": False,
            "model": {"kind": "tiny_olmoe", "config": dict(_TINY)}, "task": {"kind": "scripted"},
            "train": {"algo": "objective_v1", "steps": steps, "prompts_per_step": 4, "k": 4, "max_new": 2, "temperature": 1.0,
                      "lr": 0.01, "eval_every": 2, "eval_k": 2, "sampler": "policy", "prompt_sampler": block, **train_extra}}


def run_scripted(monkeypatch, tmp_path, name, block, script=None, **kw):
    s = script or scripts()
    monkeypatch.setattr(train, "build_task", lambda tcfg, tok, seed: ScriptedTask(s))
    return train.train(scripted_cfg(tmp_path, name, block, **kw))


def toy_pool_cfg(out: Path, steps: int, **block) -> dict:
    cfg = R.base_cfg(out, steps)
    cfg["train"]["prompt_sampler"] = {"mixed_groups_per_step": 4, "scan_n": 32, "recheck_every": 3, "recheck_n": 2, "k_hard": 8,
                                      **block}
    return cfg


# ---------------------------------------------------------------- block absent: nothing changes
def test_without_the_block_no_pool_is_built_and_the_identity_has_no_new_key(tmp_path, monkeypatch):
    cfg = R.base_cfg(tmp_path / "a", 2)
    base = train.state_identity(cfg, [], protocol=PROTOCOL)
    assert "prompt_sampler" not in base["train"]
    for off in (None, {}, False):  # unset, empty and false all mean off, as for train.exposure_budget
        assert train.state_identity({**cfg, "train": {**cfg["train"], "prompt_sampler": off}}, [], protocol=PROTOCOL) == base

    class NoPool:
        def __init__(self, *a, **kw):
            raise AssertionError("a prompt pool was built without train.prompt_sampler")
    monkeypatch.setattr(train.prompt_pool, "PromptPool", NoPool)
    s = train.train(cfg)
    assert s["status"] == "COMPLETE" and "prompt_pool" not in s and not (tmp_path / "a" / "scan.json").exists()
    state = R.final_state(tmp_path / "a")
    assert "prompt_pool" not in state and "prompt_pool_gate" not in state and "prompt_pool" not in state["identity"]
    for r in rows(tmp_path / "a", "metrics.jsonl"):
        # speed gate: without the block no census, no cut-off scan and no new row fields
        assert not {"prompt_pool", "group_census", "wasted_rollout_share"} & set(r)


@pytest.mark.parametrize("algo", ["objective_v1", "grpo"])
def test_rows_without_the_block_carry_no_new_fields_for_any_algorithm(tmp_path, monkeypatch, algo):
    calls = []
    monkeypatch.setattr(train, "cut_rows", lambda *a, **kw: calls.append(1))   # never called on a default run
    cfg = R.base_cfg(tmp_path / "g", 1)
    if algo == "grpo":
        cfg["train"].update(algo="grpo", ppo_epochs=1, clip_eps=0.2, kl_coef=0.0)
    train.train(cfg)
    r = rows(tmp_path / "g", "metrics.jsonl")[0]
    assert not {"group_census", "wasted_rollout_share", "prompt_pool"} & set(r) and not calls


def test_the_census_is_logged_with_the_pool_and_agrees_with_the_group_kinds(monkeypatch, tmp_path):
    run_scripted(monkeypatch, tmp_path, "c", {"mixed_groups_per_step": 3, "scan_n": 8}, steps=2)
    for r in rows(tmp_path / "c", "metrics.jsonl"):
        k_ = r["group_kinds"]
        assert r["group_census"] == {"mixed": k_["mixed"], "all_pass": k_["all_one"], "all_fail": k_["all_zero"],
                                     "tied_other": k_["tied_other"], "singleton": k_["singleton"]}
        assert 0.0 <= r["wasted_rollout_share"] <= 1.0


def test_every_step_trains_on_min_target_and_mixed_found(monkeypatch, tmp_path):
    block = {"mixed_groups_per_step": 3, "scan_n": 24, "cohort_n": 3}   # the scan sees every prompt: 12 mixed for certain
    s = run_scripted(monkeypatch, tmp_path, "p", block, steps=4, state_dir=str(tmp_path / "p" / "state"), cohort_eval_k=2)
    recs = rows(tmp_path / "p", "metrics.jsonl")
    assert [r["step"] for r in recs] == [1, 2, 3, 4]
    for r in recs:
        pp_, c_ = r["prompt_pool"], r["group_census"]
        assert r["groups_used"] == pp_["kept"] == min(3, c_["mixed"]) <= 3
        assert r["groups_used"] + r["groups_dropped"] == pp_["drawn"] == sum(x["drawn"] for x in pp_["rounds"])
        assert pp_["extra_mixed_dropped"] == max(0, c_["mixed"] - 3) and len(pp_["rounds"]) == 1
        assert r["group_kinds"]["mixed"] == c_["mixed"]                  # the share before any group is dropped
    pool_ = s["prompt_pool"]
    assert pool_["ended_by"] == "steps" and pool_["max_trained_per_prompt"] <= 4 and pool_["config"]["mixed_groups_per_step"] == 3
    assert set(pool_["first_visit_all_pass"]) == {str(i) for i in PASS_IDX}  # first seen in the scan: exactly the always-pass prompts
    st = R.final_state(tmp_path / "p")["prompt_pool"]
    for i, (status, draws) in enumerate(zip(st["status"], st["draws"])):
        assert draws <= 4                                                     # training draws only (scan, re-checks apart)
        if status == "retired_easy":
            assert i in PASS_IDX
        if status == "parked_hard":
            assert i in FAIL_IDX
    scan = json.loads((tmp_path / "p" / "scan.json").read_text())
    assert scan["n"] == 24 and scan["k"] == 4 and sum(scan["histogram"].values()) == 24 and scan["mixed"] == 12
    assert scan["mixed"] == sum(1 for x in scan["per_task"] if int(x["id"]) in MIXED_IDX)
    cohort = [json.loads(x) for x in (tmp_path / "p" / "evals.jsonl").read_text().splitlines() if '"train_cohort"' in x]
    assert cohort and all(c["problems"] == min(3, scan["mixed"]) for c in cohort)
    ident = R.final_state(tmp_path / "p")["identity"]
    assert ident["train"]["prompt_sampler"] == pool_["config"] and len(ident["prompt_pool"]) == 64


def test_refill_rounds_draw_until_the_target_or_the_round_cap(monkeypatch, tmp_path):
    block = {"mixed_groups_per_step": 6, "oversample": 1.0, "adaptive": False, "max_refill_rounds": 2, "scan_n": 24}
    run_scripted(monkeypatch, tmp_path, "r", block, steps=3)
    for r in rows(tmp_path / "r", "metrics.jsonl"):
        pp_ = r["prompt_pool"]
        found = sum(x["mixed"] for x in pp_["rounds"])
        assert 1 <= len(pp_["rounds"]) <= 3 and pp_["drawn"] == sum(x["drawn"] for x in pp_["rounds"]) == r["groups_used"] + r["groups_dropped"]
        assert pp_["kept"] == r["groups_used"] == min(6, found)
        cum = 0
        for x in pp_["rounds"][:-1]:  # a further round is drawn only while the target is not met
            cum += x["mixed"]
            assert cum < 6
        if found < 6:  # 12 mixed prompts stay drawable for 3 steps, so only the round cap can stop short
            assert len(pp_["rounds"]) == 3


def test_a_base_with_no_signal_stops_at_the_gate_with_a_scan_report(monkeypatch, tmp_path):
    s = run_scripted(monkeypatch, tmp_path, "cold", {"scan_n": 24}, script=scripts(mixed=set(), passing=set(), failing=set(range(24))))
    assert s["status"] == "NO_GO_COLD_START" and s["scan"]["mixed"] == 0 and s["scan"]["min_mixed"] == 2  # ceil(0.05 x 24)
    assert (tmp_path / "cold" / "metrics.jsonl").read_text() == ""
    scan = json.loads((tmp_path / "cold" / "scan.json").read_text())
    assert scan["histogram"]["0"] == 24 and scan["pass_rate"] == 0.0 and len(scan["per_task"]) == 24
    assert json.loads((tmp_path / "cold" / "summary.json").read_text())["status"] == "NO_GO_COLD_START"


def test_the_gate_refuses_a_run_whose_samples_are_cut_off(monkeypatch, tmp_path):
    s = run_scripted(monkeypatch, tmp_path, "cut", {"scan_n": 8, "max_truncated": 0.9})
    assert s["status"] == "NO_GO_TRUNCATED" and s["scan"]["truncated"] == 1.0   # the tiny model has no stop id


def test_the_visit_cap_ends_the_run_when_the_pool_is_used_up(monkeypatch, tmp_path):
    block = {"mixed_groups_per_step": 2, "oversample": 1.0, "adaptive": False, "scan_n": 4, "max_visits_per_prompt": 1}
    s = run_scripted(monkeypatch, tmp_path, "cap", block, script=scripts(mixed=set(range(8)), passing=set(), failing=set()), steps=50)
    # 8 prompts, one training draw each, 2 per step: 4 steps (the scan's 4 visits do not count toward the cap)
    assert s["prompt_pool"]["ended_by"].startswith("pool_exhausted") and s["steps"] == 4 and s["steps_planned"] == 50
    assert s["prompt_pool"]["capped"] == 8 and [c[0] for c in s["heldout_curve"]] == [0, 2, 4]


def test_the_stop_rule_ends_the_run_and_a_resume_decides_the_same(tmp_path):
    cfg = toy_pool_cfg(tmp_path / "s", 8, stop_rule={"patience": 1, "min_delta": 1.0, "split_n": 8})  # no gain can exceed 1.0
    cfg["train"]["eval_every"] = 2
    s = train.train(copy.deepcopy(cfg))
    assert s["prompt_pool"]["ended_by"].startswith("plateau: stop-split") and s["steps"] == 2 and s["steps_planned"] == 8
    assert [r["step"] for r in rows(tmp_path / "s", "metrics.jsonl")] == [1, 2]
    ev = rows(tmp_path / "s", "evals.jsonl")
    stop = [r for r in ev if r["name"] == "stop_split"]
    assert [r["step"] for r in stop] == [0, 2] and all(r["problems"] == 8 for r in stop)
    assert all(r["prompt_order_sha256"] != h["prompt_order_sha256"] for r in stop for h in ev if h["name"] == "heldout")
    again = train.train(copy.deepcopy(cfg))   # the state at step 2 is still there: the resumed run stops at once
    assert again["resumed_from_step"] == 2 and again["prompt_pool"]["ended_by"] == s["prompt_pool"]["ended_by"]
    assert [r["step"] for r in rows(tmp_path / "s", "metrics.jsonl")] == [1, 2]


def small_pool_cfg(out: Path) -> dict:
    """64 toy prompts, 32 scanned: second visits and parking start by step 5, so the re-check at step 6 (after the last
    resume) has parked prompts; the one at step 3 (before the first pause) runs with none."""
    cfg = toy_pool_cfg(out, 8)
    cfg["task"]["n_train"] = 64
    return cfg


def test_stop_and_continue_with_the_pool_equals_uninterrupted(tmp_path):
    whole = train.train(small_pool_cfg(tmp_path / "whole"))
    cfg = small_pool_cfg(tmp_path / "split")
    cfg["train"]["max_steps_this_call"] = 3  # pauses after step 3 (a re-check step): not a state_every or eval_every multiple
    first = train.train(copy.deepcopy(cfg))
    assert first["status"] == "PAUSED_AT_DEADLINE" and first["steps_done"] == 3
    cfg["train"]["max_steps_this_call"] = 2
    assert train.train(copy.deepcopy(cfg))["steps_done"] == 5
    del cfg["train"]["max_steps_this_call"]
    done = train.train(copy.deepcopy(cfg))
    assert done["status"] == "COMPLETE" and done["resumed_from_step"] == 5
    assert rows(tmp_path / "whole", "metrics.jsonl") == rows(tmp_path / "split", "metrics.jsonl")
    assert rows(tmp_path / "whole", "evals.jsonl") == rows(tmp_path / "split", "evals.jsonl")
    a, b = R.final_state(tmp_path / "whole"), R.final_state(tmp_path / "split")
    R.same_state(a, b)
    assert a["prompt_pool"] == b["prompt_pool"] and a["prompt_pool_gate"] == b["prompt_pool_gate"]
    assert a["identity"] == b["identity"] and "prompt_pool" in a["identity"]
    for key in ("heldout_reward_start", "heldout_reward_end", "heldout_change", "trainable_weight_change"):
        assert whole[key] == done[key], key
    assert scrub(whole["prompt_pool"]) == scrub(done["prompt_pool"])


def test_a_state_saved_with_another_pool_block_is_refused(tmp_path):
    cfg = toy_pool_cfg(tmp_path / "run", 2)
    train.train(copy.deepcopy(cfg))
    cfg["train"]["steps"] = 4
    cfg["train"]["prompt_sampler"]["max_visits_per_prompt"] = 5
    with pytest.raises(RuntimeError, match="different run"):
        train.train(cfg)
    plain = R.base_cfg(tmp_path / "run", 4)   # the same folder without the block: another run too
    with pytest.raises(RuntimeError, match="different run"):
        train.train(plain)


# ---------------------------------------------------------------- refusals before any model
def test_refill_rounds_with_quant_and_route_replay_are_refused_before_any_model(tmp_path, monkeypatch):
    def no_model(*a, **kw):
        raise AssertionError("a model was built before the refusal")
    monkeypatch.setattr(train, "build_model", no_model)
    cfg = {"seed": 1, "device": "cpu", "out_dir": str(tmp_path / "q"), "verbose": False,
           "model": {"kind": "team5"}, "task": {"kind": "toy", "vocab": 16},
           "train": {"algo": "objective_v1", "steps": 1, "prompts_per_step": 2, "k": 2, "max_new": 2, "temperature": 1.0,
                     "lr": 0.01, "sampler": "quant", "quant": {"scheme": "copy"}, "route_replay": True,
                     "prompt_sampler": {"max_refill_rounds": 1}}}
    with pytest.raises(ValueError, match="ONE sample call per step"):
        train.train(cfg)


def test_the_screen_and_the_pool_together_are_refused(tmp_path, monkeypatch):
    def no_model(*a, **kw):
        raise AssertionError("a model was built before the refusal")
    monkeypatch.setattr(train, "build_model", no_model)
    cfg = R.base_cfg(tmp_path / "x", 1)
    cfg["train"].update(screen={"n": 8, "k": 8, "min_mixed": 1}, prompt_sampler=True)
    with pytest.raises(ValueError, match="set one"):
        train.train(cfg)
    cfg["train"].pop("screen")
    cfg["train"]["prompt_sampler"] = {"oversample": 9.0}
    with pytest.raises(prompt_pool.PromptPoolConfigError):
        train.train(cfg)


def test_the_cut_off_helper_reads_every_declared_stop_id():
    import rollout
    seq = torch.tensor([[1, 2, 7, 7, 7, 9], [1, 2, 7, 7, 7, 8], [1, 2, 7, 7, 0, 0]])
    cmask = torch.tensor([[1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 0, 0]], dtype=torch.bool)
    roll = rollout.Rollout(seq, cmask)
    assert train.cut_rows([roll], 4, None) is None
    assert train.cut_rows([roll], 4, 9) == [[False, True, False]]
    assert train.cut_rows([roll], 4, (9, 8)) == [[False, False, False]]
    assert train.visit_counts([1.0, 0.0, 0.0], [False, True, False]) == (1, 1)
    assert train.visit_counts([1.0, 0.0, 0.0], None) == (1, 0)


def test_the_stop_split_is_never_trained_and_a_resumed_run_equals_the_uninterrupted_one(tmp_path):
    def cfg_(name):
        c = small_pool_cfg(tmp_path / name)
        c["train"]["prompt_sampler"]["stop_rule"] = {"patience": 50, "split_n": 6}   # never fires in 8 steps
        return c
    whole = train.train(cfg_("whole"))
    split = set(whole["prompt_pool"]["stop_split_ids"])
    assert len(split) == 6
    st = R.final_state(tmp_path / "whole")["prompt_pool"]
    at = [j for j, s_ in enumerate(st["status"]) if s_ == "stop_split"]
    assert len(at) == 6 and all(st["visits"][j] == 0 and st["trained"][j] == 0 for j in at)   # never scanned, drawn or trained
    cfg = cfg_("split")
    cfg["train"]["max_steps_this_call"] = 3
    assert train.train(copy.deepcopy(cfg))["steps_done"] == 3
    del cfg["train"]["max_steps_this_call"]
    done = train.train(copy.deepcopy(cfg))
    assert done["status"] == "COMPLETE" and done["resumed_from_step"] == 3
    assert rows(tmp_path / "whole", "evals.jsonl") == rows(tmp_path / "split", "evals.jsonl")
    assert rows(tmp_path / "whole", "metrics.jsonl") == rows(tmp_path / "split", "metrics.jsonl")


def test_the_pool_with_the_online_rescreen_is_refused_through_train(tmp_path):
    """Today the capability gate refuses train.rescreen_every; once #2194 adds the key, train.py must pass it to
    prompt_pool.check_combination. Either way the run is refused before any model: a rebase that drops the wiring fails here."""
    cfg = toy_pool_cfg(tmp_path / "rs", 2)
    cfg["train"]["rescreen_every"] = 5
    with pytest.raises(Exception, match="rescreen_every"):
        train.train(cfg)
    assert not (tmp_path / "rs" / "metrics.jsonl").exists()
