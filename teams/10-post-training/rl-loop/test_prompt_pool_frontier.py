"""train.prompt_sampler frontier options inside the real trainer: Knapsack budget (groups of different sizes train and
resume exactly), GRESO pre-filter and ThinkPrior selection with priors, and human-written hints on parked prompts.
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
from test_prompt_pool_trainer import rows, scrub, scripted_cfg, small_pool_cfg  # noqa: E402
from test_rl_loop import HELDOUT  # noqa: E402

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


# ---------------------------------------------------------------- hints on parked prompts
STATEMENTS = [chr(65 + i) + chr(80 + i) + "qrst" for i in range(12)]   # 6 ids each, distinct under ord % 16
FILLER = "LONGPROMPT"                                                  # 10 ids: sets the hinted-length limit
MIXED, FAIL = set(range(0, 6)), set(range(6, 12))


class HintTask:
    """A text task: ids are ord(c) % 16 (the tiny model's vocabulary). Plain fail prompts never pass; their hinted
    variants pass every other sample; mixed prompts (and the filler) alternate."""

    def __init__(self):
        self.train_text = [(f"e{i}", t) for i, t in enumerate(STATEMENTS)] + [("e12", FILLER)]
        self._items, self.hinted, self.pos = {}, set(), {}
        self.train = [self._ids(e, t) for e, t in self.train_text]
        self.heldout = [list(p) for p in HELDOUT]

    def _ids(self, env_id, text):
        ids = [ord(c) % 16 for c in text]
        self._items[tuple(ids)] = env_id
        return ids

    def encode_variant(self, env_id, text):
        ids = self._ids(env_id, text)
        self.hinted.add(tuple(ids))
        return ids

    def reward(self, prompt, completion):
        key = tuple(prompt)
        env = self._items.get(key)
        if env is None:
            return 0.0
        n = self.pos.get(key, 0)
        self.pos[key] = n + 1
        if key in self.hinted or int(env[1:]) in MIXED or env == "e12":
            return float(n % 2 == 0)
        return 0.0


def test_hints_train_parked_prompts_and_leave_plain_statistics_alone(monkeypatch, tmp_path):
    hf, tf = tmp_path / "hints.jsonl", tmp_path / "template.txt"
    hf.write_text("".join(json.dumps({"id": f"e{i}", "hint": "wxyz", "provenance": {"author_type": "human", "source": "fixture"}})
                          + "\n" for i in sorted(FAIL)))
    tf.write_text("{statement}{hint}")
    task = HintTask()
    monkeypatch.setattr(train, "build_task", lambda tcfg, tok, seed: task)
    block = {"mixed_groups_per_step": 4, "scan_n": 13, "recheck_every": 100, "park_after": 1, "max_visits_per_prompt": 8,
             "hints": {"file": str(hf), "template": str(tf), "share": 0.5, "anneal_at": 0.5}}
    s = train.train(scripted_cfg(tmp_path, "h", block, steps=6, state_dir=str(tmp_path / "h" / "state"), state_every=2))
    assert s["status"] == "COMPLETE"
    pool = s["prompt_pool"]
    assert pool["hint_draws"] > 0 and pool["hint_passes"] > 0
    hinted_rows = [r for r in rows(tmp_path / "h", "metrics.jsonl") if r["prompt_pool"].get("hinted")]
    assert hinted_rows and all(set(r["prompt_pool"]["hinted"]) <= {f"e{i}" for i in FAIL} for r in hinted_rows)
    assert all(v in (0.5, 0.25) for r in hinted_rows for v in r["prompt_pool"]["hinted"].values())
    st = R.final_state(tmp_path / "h")["prompt_pool"]
    ids = [e for e, _ in task.train_text]
    for j, env in enumerate(ids):
        if env != "e12" and int(env[1:]) in FAIL:
            assert st["passes"][j] == 0          # hinted passes never count as plain passes
    assert any(st["hint_level"][j] > 0 for j in range(len(ids)))   # at least one hint annealed to the next fraction
    assert not any(tuple(p) in task.hinted for p in task.heldout)


def test_a_model_written_hint_is_refused(monkeypatch, tmp_path):
    hf, tf = tmp_path / "hints.jsonl", tmp_path / "template.txt"
    hf.write_text(json.dumps({"id": "e6", "hint": "wxyz", "provenance": {"author_type": "model", "source": "llm"}}) + "\n")
    tf.write_text("{statement}{hint}")
    monkeypatch.setattr(train, "build_task", lambda tcfg, tok, seed: HintTask())
    block = {"mixed_groups_per_step": 4, "scan_n": 13, "hints": {"file": str(hf), "template": str(tf)}}
    try:
        train.train(scripted_cfg(tmp_path, "m", block, steps=1))
    except ValueError as exc:
        assert "author_type: human" in str(exc)
    else:
        raise AssertionError("a model-written hint was accepted")
