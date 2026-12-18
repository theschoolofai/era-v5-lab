"""Tests for filter.py: schema checks, kind registry, error classes, retries, UNRESOLVED exit, checkpoint reuse. A fake sampler; no model, no GPU."""
from __future__ import annotations

import json
import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import filter as pf  # noqa: E402
import pyfunc_check  # noqa: E402

NOSLEEP = dict(sleep=lambda s: None)


def stdio(i, **kw):
    return {"id": i, "kind": "stdio", "statement": f"S{i}", "tests": [{"input": "1\n", "output": "1\n"}], **kw}


def math(i):
    return {"id": i, "kind": "math", "problem": f"P{i}", "answer": "4"}


def good(task, text):
    return {"reward": int(text == "good")}


# --- (1) schema: duplicates, k, kinds, fields -----------------------------------------------

def test_duplicate_ids_are_refused_before_any_sampling():
    calls = []
    with pytest.raises(pf.SchemaError, match="duplicate task ids: a"):
        pf.run_filter([stdio("a"), stdio("a")], lambda p, s: calls.append(p) or "", 2, score=good)
    assert calls == []


@pytest.mark.parametrize("k", [0, -1, 1.5, True, None])
def test_k_must_be_a_positive_integer(k):
    with pytest.raises(pf.SchemaError, match="k must be"):
        pf.run_filter([stdio("a")], lambda p, s: "", k, score=good)


def test_unknown_kind_and_missing_fields_are_schema_errors_not_zero_rewards():
    for bad in ({"id": "a", "kind": "swe_candidate"}, {"id": "a"}, {"id": "a", "kind": "math", "problem": "P"},
                {"id": "a", "kind": "stdio", "statement": "S", "tests": []}, {"id": "a", "kind": "pyfunc_check", "statement": "S"}):
        with pytest.raises(pf.SchemaError):
            pf.run_filter([bad], lambda p, s: "", 1, score=good, allow_quarantined=True)


def test_all_problems_are_listed_together():
    with pytest.raises(pf.SchemaError) as e:
        pf.run_filter([{"id": "a"}, {"id": "b", "kind": "math"}], lambda p, s: "", 1)
    assert "'a'" in str(e.value) and "'b'" in str(e.value)


# --- (2) registry -------------------------------------------------------------------------------

def test_each_kind_builds_its_own_prompt():
    seen = {}
    t = [stdio("s"), math("m")]
    pf.run_filter(t, lambda p, s: seen.setdefault(p[:2], p) and "x", 1, score=lambda t_, c: {"reward": 0})
    prompts = [p for p in seen.values()]
    assert any("standard input" in p for p in prompts) and any("\\boxed" in p for p in prompts)


def test_math_tasks_use_the_math_scorer(monkeypatch):
    got = []
    monkeypatch.setitem(pf.KINDS, "math", pf.Kind("math", pf.KINDS["math"].fields, pf.KINDS["math"].prompt,
                                                  lambda t, c: got.append(t["answer"]) or {"reward": 1}, ("math_check.py",)))
    rows = pf.run_filter([math("m")], lambda p, s: "\\boxed{4}", 2)
    assert got == ["4", "4"] and rows[0]["decision"] == "too_easy" and rows[0]["pass_rate"] == 1.0


def test_function_kinds_are_quarantined_by_default():
    t = {"id": "f", "kind": "pyfunc_asserts", "statement": "S", "tests": ["assert f() == 1"]}
    with pytest.raises(pyfunc_check.QuarantinedKindError):
        pf.run_filter([t], lambda p, s: "", 1, score=good)
    rows = pf.run_filter([t], lambda p, s: "good", 1, score=good, allow_quarantined=True)
    assert rows[0]["decision"] == "too_easy"


# --- (3) error classes ---------------------------------------------------------------------------

def test_sampler_outage_is_unresolved_not_too_hard():
    def down(p, s):
        raise pf.ServiceError("HTTP 503")
    rows = pf.run_filter([stdio("a")], down, 3, score=good, **NOSLEEP)
    assert rows[0]["decision"] == pf.UNRESOLVED and rows[0]["pass_rate"] is None and rows[0]["error_classes"] == ["service"]


def test_service_errors_are_retried_with_a_bounded_policy():
    n = {"calls": 0}

    def flaky(p, s):
        n["calls"] += 1
        if n["calls"] < 3:
            raise pf.ServiceError("timeout")
        return "good"
    rows = pf.run_filter([stdio("a")], flaky, 1, score=good, retry=pf.RetryPolicy(max_attempts=3), **NOSLEEP)
    assert rows[0]["decision"] == "too_easy" and n["calls"] == 3
    n["calls"] = -100
    calls = []
    pf.run_filter([stdio("b")], lambda p, s: calls.append(1) or (_ for _ in ()).throw(pf.ServiceError("x")), 1, score=good,
                  retry=pf.RetryPolicy(max_attempts=4), **NOSLEEP)
    assert len(calls) == 4


def test_retry_delays_grow_and_stop_at_the_cap():
    p = pf.RetryPolicy(max_attempts=5, base_delay_s=1, factor=2, max_delay_s=5)
    assert [p.delay(a) for a in (1, 2, 3, 4)] == [1, 2, 4, 5]


def test_missing_module_in_the_scorer_is_a_dependency_error():
    def scorer(t, c):
        raise pyfunc_check.DependencyError(["numpy"])
    rows = pf.run_filter([stdio("a")], lambda p, s: "x", 2, score=scorer, **NOSLEEP)
    assert rows[0]["decision"] == pf.UNRESOLVED and rows[0]["error_classes"] == ["dependency"]


def test_scorer_crash_is_a_grader_error_and_a_scored_zero_is_a_zero():
    def crash(t, c):
        raise RuntimeError("boom")
    assert pf.run_filter([stdio("a")], lambda p, s: "x", 1, score=crash)[0]["error_classes"] == ["grader"]
    rows = pf.run_filter([stdio("a")], lambda p, s: "bad", 2, score=good)
    assert rows[0]["decision"] == "too_hard" and rows[0]["pass_rate"] == 0.0


def test_a_reward_outside_0_1_is_a_grader_error():
    rows = pf.run_filter([stdio("a")], lambda p, s: "x", 2, score=lambda t, c: {"reward": 2})
    assert rows[0]["decision"] == pf.UNRESOLVED and rows[0]["error_classes"] == ["grader"]


def test_capability_check_runs_before_sampling(monkeypatch):
    calls = []
    t = {"id": "f", "kind": "pyfunc_check", "statement": "S", "starter_code": "x", "entry_point": "f", "test": "def check(c): pass",
         "prelude": "from sortedcontainers import SortedList"}
    monkeypatch.setitem(pf.KINDS, "stdio", pf.Kind("stdio", pf.KINDS["stdio"].fields, pf.KINDS["stdio"].prompt, lambda t_, c: {"reward": 0}, ("stdio_check.py",)))
    rows = pf.run_filter([t, stdio("a")], lambda p, s: calls.append(p) or "x", 2, allow_quarantined=True, **NOSLEEP)
    assert rows[0]["decision"] == pf.UNRESOLVED and rows[0]["error_classes"] == ["dependency"]
    assert len(calls) == 2 and rows[1]["decision"] == "too_hard"  # only the stdio task was sampled


def test_pass_rate_is_always_between_0_and_1():
    rows = pf.run_filter([stdio(c) for c in "abcd"], lambda p, s: "good" if s % 2 else "bad", 5, score=good)
    assert all(0.0 <= r["pass_rate"] <= 1.0 for r in rows)


# --- exit status ---------------------------------------------------------------------------------

def run_main(tmp_path, tasks, monkeypatch, sampler, extra=()):
    tf = tmp_path / "tasks.jsonl"
    tf.write_text("".join(json.dumps(t) + "\n" for t in tasks))
    monkeypatch.setattr(pf, "chat_sampler", lambda *a: sampler)
    monkeypatch.setitem(pf.KINDS, "stdio", pf.Kind("stdio", pf.KINDS["stdio"].fields, pf.KINDS["stdio"].prompt, good, ("stdio_check.py",)))
    out = tmp_path / "m.json"
    rc = pf.main(["--tasks", str(tf), "--k", "2", "--out", str(out), *extra])
    return rc, out


def test_publication_fails_and_lists_unresolved_tasks(tmp_path, monkeypatch, capsys):
    def sampler(p, s):
        if "Sb" in p:
            raise pf.ServiceError("down")
        return "good"
    monkeypatch.setattr(pf, "RetryPolicy", lambda *a, **k: pf.RetryPolicy(1, 0, 1, 0))
    monkeypatch.setattr(pf.time, "sleep", lambda s: None)
    rc, out = run_main(tmp_path, [stdio("a"), stdio("b")], monkeypatch, sampler)
    m = json.loads(out.read_text())
    assert rc == 2 and m["published"] is False and m["unresolved_ids"] == ["b"] and m["unresolved"] == 1
    assert "NOT PUBLISHED" in capsys.readouterr().err
    assert (tmp_path / "m.json.rows.jsonl").read_text().count("\n") == 2


def test_clean_run_exits_zero_and_bad_schema_exits_nonzero(tmp_path, monkeypatch):
    rc, out = run_main(tmp_path, [stdio("a")], monkeypatch, lambda p, s: "good")
    assert rc == 0 and json.loads(out.read_text())["published"] is True
    rc, _ = run_main(tmp_path, [stdio("a"), stdio("a")], monkeypatch, lambda p, s: "good")
    assert rc == 2


# --- (4) checkpoint ------------------------------------------------------------------------------

def counting():
    n = {"calls": 0}
    lock = threading.Lock()

    def sample(p, s):
        with lock:
            n["calls"] += 1
        return "good" if s % 2 else "bad"
    return sample, n


def run(tmp_path, tasks, sample, ident=None, sampling=None, score=good):
    return pf.run_filter(tasks, sample, 4, score=score, checkpoint=tmp_path / "ck.jsonl", ident=ident or {"m": "x"}, sampling=sampling or {"t": 0.8})


def test_restart_reuses_successful_samples_under_the_same_key(tmp_path):
    sample, n = counting()
    rows1 = run(tmp_path, [stdio("a")], sample)
    assert n["calls"] == 4
    lines = (tmp_path / "ck.jsonl").read_text().splitlines()
    assert len(lines) == 4 and all(json.loads(l)["reward"] in (0, 1) for l in lines)
    rows2 = run(tmp_path, [stdio("a")], sample)
    assert n["calls"] == 4 and rows1 == rows2


@pytest.mark.parametrize("change", ["model", "sampling", "task", "grader"])
def test_any_key_part_changing_forces_resampling(tmp_path, change, monkeypatch):
    sample, n = counting()
    run(tmp_path, [stdio("a")], sample)
    kw = {}
    task = stdio("a")
    if change == "model":
        kw["ident"] = {"m": "other"}
    elif change == "sampling":
        kw["sampling"] = {"t": 0.9}
    elif change == "task":
        task = stdio("a", statement="changed")
    else:
        monkeypatch.setattr(pf, "grader_version", lambda kind: "other-grader")
    run(tmp_path, [task], sample, **kw)
    assert n["calls"] == 8


def test_errors_are_not_checkpointed_and_a_torn_last_line_is_ignored(tmp_path):
    def sampler(p, s):
        if s == 1000:
            raise pf.ServiceError("x")
        return "good"
    rows = pf.run_filter([stdio("a")], sampler, 3, score=good, checkpoint=tmp_path / "ck.jsonl", **NOSLEEP)
    assert rows[0]["decision"] == pf.UNRESOLVED
    assert len((tmp_path / "ck.jsonl").read_text().splitlines()) == 2
    with open(tmp_path / "ck.jsonl", "a") as f:
        f.write('{"key": "abc", "rew')  # torn
    sample, n = counting()
    rows = pf.run_filter([stdio("a")], lambda p, s: "good", 3, score=good, checkpoint=tmp_path / "ck.jsonl")
    assert rows[0]["decision"] == "too_easy"
    ck = pf.Checkpoint(tmp_path / "ck.jsonl")
    assert ck.torn == 1 and len(ck.done) == 3
    ck.close()


def test_jobs_are_not_all_built_in_memory():
    seen = {"max_started_ahead": 0, "started": 0, "finished": 0}
    lock = threading.Lock()

    def sample(p, s):
        with lock:
            seen["started"] += 1
            seen["max_started_ahead"] = max(seen["max_started_ahead"], seen["started"] - seen["finished"])
        return "good"

    def score(t, c):
        with lock:
            seen["finished"] += 1
        return {"reward": 1}
    pf.run_filter([stdio(str(i)) for i in range(200)], sample, 5, score=score, workers=2, max_in_flight=6)
    assert seen["max_started_ahead"] <= 8
