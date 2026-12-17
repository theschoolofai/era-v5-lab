"""The guard result of a lab score is stored, not only printed (eval review E9), with the encode and truncation counts
(E13): Team5Scorer writes <result>.guard.json next to the result file. No checkpoint, tokenizer, byte table or lm-eval
run is needed: lm-eval and the model are replaced by stand-ins that move LabLM's counters.

    pytest teams/09-evaluation/harness_lab/tests/test_guard_json.py -q
"""
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

torch = pytest.importorskip("torch")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import lm_eval_lab  # noqa: E402
from lm_eval_lab import Team5Scorer  # noqa: E402

GUARD = yaml.safe_load((HERE.parent / "eval_lab_v1.yaml").read_text(encoding="utf-8"))["guard"]
MILU = ["milu_Hindi", "milu_Telugu", "milu_Tamil", "milu_Bengali"]
COUNTERS = ("encode_fallbacks", "truncated_requests", "requests_scored", "rows_scored")


def rec(task, value, n, primary=True):
    return {"task": task, "metric": "acc", "primary": primary, "value": value, "n_items": n}


def tier_a(mmlu=30.0, milu=20.0, skip=()):
    return [rec("mmlu", mmlu, 570), rec("mmlu", 99.0, 570, primary=False)] + [
        rec(t, milu, 100) for t in MILU if t not in skip]


def scorer(limit=None):
    s = object.__new__(Team5Scorer)
    s.a = SimpleNamespace(limit=limit, tier="A", max_batch_tokens=16384)
    s.guard = dict(GUARD)
    return s


# ---- the guard numbers -------------------------------------------------------------------------------------------

def test_a_complete_tier_a_run_returns_the_numbers_it_prints(capsys):
    got = scorer().print_guard(tier_a())
    # (30 x 570 + 20 x 400) / 970; the line is the one the step-0 and step-1,221 evidence quotes, unchanged
    assert capsys.readouterr().out == ("GUARD pooled freeze-set accuracy 25.88 on 970 items, complete True, "
                                       "below the 22.2 floor False\n")
    assert got == {"pooled": 25.88, "items": 970, "complete": True, "floor": 22.2, "below_floor": False,
                   "chance": 25.0, "items_per_task": {"mmlu": 570, **{t: 100 for t in MILU}},
                   "expected_items": GUARD["expected_items"]}


def test_a_score_under_the_floor_says_so(capsys):
    got = scorer().print_guard(tier_a(mmlu=20.0, milu=20.0))
    assert got["pooled"] == 20.0 and got["below_floor"] is True
    assert capsys.readouterr().out.endswith("below the 22.2 floor True\n")


@pytest.mark.parametrize("limit,skip", [(10, ()), (None, ("milu_Bengali",))])
def test_a_test_run_or_a_missing_task_is_not_complete(limit, skip):
    got = scorer(limit).print_guard(tier_a(skip=skip))
    assert got["complete"] is False and got["items"] == 970 - 100 * len(skip)


def test_tier_b_has_no_guard(capsys):
    assert scorer().print_guard([rec("arc_challenge", 40.0, 500)]) is None
    assert capsys.readouterr().out == ""


# ---- score(): counts per group and in total ----------------------------------------------------------------------

class StandInLM:
    """LabLM's counters, without a model."""

    def __init__(self, *args, **kwargs):
        for name in COUNTERS:
            setattr(self, name, 0)


# what each task adds to the counters while lm-eval scores it (Bengali has the normalizer fallbacks)
ADDS = {"mmlu": (0, 0, 2280, 570), "milu_Hindi": (0, 3, 400, 100), "milu_Telugu": (0, 4, 400, 100),
        "milu_Tamil": (0, 5, 400, 100), "milu_Bengali": (2, 6, 400, 100)}


def stand_in_evaluate_group(lm, group, spec, tm, limit=None):
    for e in group["tasks"]:
        for name, n in zip(COUNTERS, ADDS[e["task"]]):
            setattr(lm, name, getattr(lm, name) + n)
        n = 570 if e["task"] == "mmlu" else 100
        yield e, {"results": {e["task"]: {"acc,none": 0.3}}, "n": {e["task"]: {"effective": n, "original": n}}}


@pytest.fixture
def scored(monkeypatch):
    """A Tier A Team5Scorer after score(), with lm-eval and the model replaced."""
    monkeypatch.setattr(lm_eval_lab, "LabLM", StandInLM)
    monkeypatch.setattr(lm_eval_lab, "start_token", lambda *args: 1)
    monkeypatch.setattr(lm_eval_lab, "task_manager", lambda *args, **kw: SimpleNamespace(all_tasks=["mmlu", *MILU]))
    monkeypatch.setattr(lm_eval_lab, "evaluate_group", stand_in_evaluate_group)
    s = scorer()
    s.m, s.art, s.rule, s.script_sha, s.unchecked = {"block_size": 512, "vocab_size": 131072}, None, "production", "0" * 64, []
    s.spec, s.spec_sha, s.label, s.task_dirs, s.setup_s = {}, "s" * 64, {"freeze": "freeze set (guard)"}, [], 0.0
    seed = {"random": 0, "numpy": 0, "torch": 0, "fewshot": 0}
    s.groups = [{"name": "mini", "profile": "mini", "items": "limit", "seed": seed,
                 "tasks": [{"task": "mmlu", "num_fewshot": 0, "limit": 10, "role": "freeze", "primary": "acc"}]},
                {"name": "code_indic", "profile": "code_indic", "items": "spec", "seed": seed,
                 "tasks": [{"task": t, "num_fewshot": 5, "role": "freeze", "primary": "acc"} for t in MILU]}]
    records = s.score(torch.nn.Linear(1, 1), "cpu")
    return s, records


def test_score_keeps_the_guard_and_the_counts_per_group_and_in_total(capsys, scored):
    s, records = scored
    out = capsys.readouterr().out
    assert "encode fallbacks 2, truncated requests 18;" in out
    assert "GUARD pooled freeze-set accuracy 30.0 on 970 items, complete True, below the 22.2 floor False" in out
    doc = s.guard_doc
    assert doc["schema_version"] == "eval_lab_guard_v1" and doc["tier"] == "A" and doc["limit"] is None
    assert doc["guard"]["pooled"] == 30.0 and doc["guard"]["below_floor"] is False
    assert doc["groups"] == {
        "mini": {"encode_fallbacks": 0, "truncated_requests": 0, "requests_scored": 2280, "rows_scored": 570},
        "code_indic": {"encode_fallbacks": 2, "truncated_requests": 18, "requests_scored": 1600, "rows_scored": 400}}
    assert doc["counts"] == {"encode_fallbacks": 2, "truncated_requests": 18, "requests_scored": 3880,
                             "rows_scored": 970}
    # the v1 records do not change: the counts are in guard.json only (Team 8's load_jsonl.py drops unknown fields)
    assert all("truncated_requests" not in r and "encode_fallbacks" not in r for r in records)


# ---- write_result: the guard file next to the result ------------------------------------------------------------

FACTS = {"model_revision": "ab" * 32, "checkpoint": {"run": "dryrun2-1234", "branch": "main", "step": 100}}


def test_the_guard_file_is_written_next_to_the_result_and_first(scored, tmp_path, monkeypatch):
    s, _ = scored
    order = []
    real = lm_eval_lab.atomic_write
    monkeypatch.setattr(lm_eval_lab, "atomic_write", lambda path, raw: (order.append(path.name), real(path, raw)))
    out = tmp_path / "res" / "step_000100.json"
    raw = b'{"records": []}\n'
    s.write_result(out, raw, FACTS)
    # a result file on disk means its guard file is there too (the watcher reads the result as the finished mark)
    assert order == ["step_000100.guard.json", "step_000100.json"]
    assert sorted(p.name for p in out.parent.iterdir()) == order    # no temporary file left
    assert out.read_bytes() == raw
    doc = json.loads(out.with_suffix(".guard.json").read_text(encoding="utf-8"))
    assert doc["result_sha256"] == hashlib.sha256(raw).hexdigest()
    assert doc["model_revision"] == FACTS["model_revision"] and doc["checkpoint"] == FACTS["checkpoint"]
    assert doc["guard"]["items"] == 970 and doc["counts"]["truncated_requests"] == 18


def test_minibench_keeps_the_same_atomic_write():
    """minibench_gguf.py and Team 12's minibench_vllm.py import atomic_write from minibench_lab."""
    import minibench_lab

    assert minibench_lab.atomic_write is lm_eval_lab.atomic_write
