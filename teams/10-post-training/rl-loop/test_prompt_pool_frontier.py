"""train.prompt_sampler frontier options inside the real trainer: Knapsack budget (groups of different sizes train and
resume exactly), GRESO pre-filter and ThinkPrior selection with priors.
Tiny random OLMoE on CPU, toy and scripted tasks: fixtures, not training data.

    python -m pytest teams/10-post-training/rl-loop/test_prompt_pool_frontier.py -q -p no:cacheprovider
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import test_resume_state as R  # noqa: E402
import train  # noqa: E402
from test_prompt_pool_trainer import rows, scrub, small_pool_cfg  # noqa: E402

FRONTIER = {"selection": "learnability", "pre_filter": True, "budget": {"n_low": 2, "n_up": 16}}


def priors_file(tmp_path: Path, n: int) -> str:
    f = tmp_path / "priors.jsonl"
    f.write_text("".join(json.dumps({"id": str(i), "pass_rate": (i % 5) / 4, "k": 16, "source": "fixture anchor"}) + "\n"
                         for i in range(n)))
    return str(f)


def frontier_cfg(out: Path, tmp_path: Path) -> dict:
    cfg = small_pool_cfg(out)
    cfg["train"]["prompt_sampler"].update(FRONTIER, priors={"file": priors_file(tmp_path, 64)})
    return cfg


def test_budget_groups_differ_in_size_and_keep_the_draw_total(tmp_path):
    cfg = small_pool_cfg(tmp_path / "b")
    cfg["task"]["n_train"] = 16                       # the scan visits every prompt, so the budget has pass rates to use
    cfg["train"]["prompt_sampler"].update(scan_n=16, budget={"n_low": 2, "n_up": 16})
    s = train.train(cfg)
    assert s["status"] == "COMPLETE"
    k = cfg["train"]["k"]
    sizes = set()
    for r in rows(tmp_path / "b", "metrics.jsonl"):
        rpp = {int(n): c for n, c in r["prompt_pool"]["rollouts_per_prompt"].items()}
        sizes |= set(rpp)
        assert sum(n * c for n, c in rpp.items()) == r["prompt_pool"]["drawn"] * k   # the knapsack keeps len x k
        assert all(2 <= n <= 16 for n in rpp)
    assert len(sizes) > 1   # after first visits the budget moves rollouts between prompts


def test_all_frontier_options_stop_and_continue_equal_uninterrupted(tmp_path):
    whole = train.train(frontier_cfg(tmp_path / "whole", tmp_path))
    cfg = frontier_cfg(tmp_path / "split", tmp_path)
    cfg["train"]["max_steps_this_call"] = 3
    assert train.train(copy.deepcopy(cfg))["steps_done"] == 3
    del cfg["train"]["max_steps_this_call"]
    done = train.train(copy.deepcopy(cfg))
    assert done["status"] == "COMPLETE" and done["resumed_from_step"] == 3
    assert rows(tmp_path / "whole", "metrics.jsonl") == rows(tmp_path / "split", "metrics.jsonl")
    a, b = R.final_state(tmp_path / "whole"), R.final_state(tmp_path / "split")
    R.same_state(a, b)
    assert a["prompt_pool"] == b["prompt_pool"] and a["identity"] == b["identity"]
    assert scrub(whole["prompt_pool"]) == scrub(done["prompt_pool"])
    pf = [r["prompt_pool"]["pre_filter"] for r in rows(tmp_path / "whole", "metrics.jsonl")]
    assert all(set(x["p_explore"]) == {"easy", "hard"} for x in pf)
    assert whole["prompt_pool"]["config"]["priors"]["file_sha256"]   # the priors file's content joins the identity


def test_a_changed_priors_file_is_a_different_run(tmp_path):
    def one_step(name, rate):
        f = tmp_path / f"{name}.jsonl"
        f.write_text(json.dumps({"id": "0", "pass_rate": rate, "k": 16, "source": "fixture anchor"}) + "\n")
        cfg = small_pool_cfg(tmp_path / name)
        cfg["train"]["steps"] = 1
        cfg["train"]["prompt_sampler"].update(FRONTIER, priors={"file": str(f)})
        return train.train(cfg)["prompt_pool"]["config"]["priors"]["file_sha256"]
    assert one_step("a", 0.1) != one_step("b", 0.9)   # the file's content, not its name, joins the identity
