import json
import sys
import threading
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import filter as pf  # noqa: E402
import rollout_log as rl  # noqa: E402

STD = dict(id="s", kind="stdio", statement="Echo input", tests=[dict(input="1", output="1")])
MODEL = "a" * 64


class Sampler:
    """usage per thread; `fail_first` makes the first call time out; `served` is the model the server says it ran."""

    def __init__(self, usage=True, fail_first=False, served=MODEL):
        self.local, self.use, self.fail_first, self.served, self.calls = threading.local(), usage, fail_first, served, 0

    def __call__(self, prompt, seed):
        self.calls += 1
        self.local.u = None
        if self.fail_first and self.calls == 1:
            self.local.u = {"prompt_tokens": 50, "completion_tokens": 0, "finish_reason": "error", "latency_s": 30.0, "served_model": self.served}
            raise TimeoutError("first call timed out")
        self.local.u = {"prompt_tokens": 50, "completion_tokens": 100, "finish_reason": "stop", "truncated": False, "latency_s": 0.5, "served_model": self.served} if self.use else {"served_model": self.served}
        return str(seed % 2)

    def usage(self):
        return getattr(self.local, "u", None)


def run(log, sampler=None, score=None, k=2, retry=pf.RetryPolicy()):
    return pf.run_filter([STD], sampler or Sampler(), k, score=score or (lambda t, text: dict(reward=int(text), cpu_s=0.25)), workers=1, ident={"model_id": MODEL, "run": "r"}, sampling={"t": 0.8},
                         rollout_log=log, retry=retry, sleep=lambda s: None)


def test_every_physical_call_and_grade_is_journalled_with_usage_and_a_task_decision(tmp_path):
    log = rl.RolloutLog(tmp_path / "log.jsonl")
    rows = run(log)
    s = rl.summarize(log)
    assert rows[0]["decision"] == "keep" and s["physical_calls"] == 2 and s["generated"] == 2 and s["prompt_tokens"] == 100 and s["completion_tokens"] == 200 and s["unknown_usage_calls"] == 0
    assert s["graded"] == 2 and s["verifier_cpu_s"] == 0.5 and s["completion_tokens_by_decision"] == {"keep": 200}      # kept or not comes from the task decision, never from a reward


def test_review_a5f5dc8f_a_timed_out_call_and_its_retry_are_two_physical_calls(tmp_path):
    log = rl.RolloutLog(tmp_path / "log.jsonl")
    sampler = Sampler(fail_first=True)
    run(log, sampler, k=1, retry=pf.RetryPolicy(max_attempts=3))
    s = rl.summarize(log)
    assert sampler.calls == 2 and s["physical_calls"] == 2 and s["retries"] == 1 and s["failed_calls"] == 1 and s["generated"] == 1       # the sampler was called twice and so are the receipts
    assert s["prompt_tokens"] == 100                                                                                                      # the timed-out call's reported usage still counts


def test_a_call_that_never_got_a_result_is_an_unresolved_hold_not_zero(tmp_path):
    log = rl.RolloutLog(tmp_path / "log.jsonl")
    log.dispatch("c1", run="r", task_id="t", seed=1, model_id=MODEL, sampling_sha256="x", retry=1)               # the process died before the answer
    s = rl.summarize(log)
    assert s["physical_calls"] == 1 and s["unresolved_calls"] == 1 and s["unknown_usage_calls"] == 1


def test_a_server_that_reports_no_usage_is_unknown_not_zero_and_never_raises(tmp_path):
    log = rl.RolloutLog(tmp_path / "log.jsonl")
    run(log, Sampler(usage=False))
    s = rl.summarize(log)
    assert s["generated"] == 2 and s["unknown_usage_calls"] == 2 and s["prompt_tokens"] == 0
    log.dispatch("c9", run="r", task_id="t", seed=1, model_id=MODEL, sampling_sha256="x", retry=1)
    log.result("c9", outcome="generated", usage={"prompt_tokens": 5})                                         # half a usage block: unknown, summarize does not fail
    assert rl.summarize(log)["unknown_usage_calls"] == 3


def test_the_served_model_must_be_the_configured_checkpoint(tmp_path):
    log = rl.RolloutLog(tmp_path / "log.jsonl")
    rows = run(log, Sampler(served="b" * 64), k=1)
    s = rl.summarize(log)
    assert rows[0]["decision"] == "unresolved" and s["model_mismatch_calls"] >= 1 and s["generated"] == 0


def test_a_grader_crash_is_a_grade_failure_and_the_verifier_cpu_is_unreported_unless_the_grader_says(tmp_path):
    log = rl.RolloutLog(tmp_path / "log.jsonl")
    def boom(t, text):
        raise RuntimeError("grader crashed")
    rows = run(log, score=boom)
    s = rl.summarize(log)
    assert rows[0]["decision"] == "unresolved" and s["grade_failures"] == 2 and s["verifier_cpu_unreported"] == 2


def test_a_replay_is_a_no_op_a_changed_replay_is_refused_and_a_torn_line_is_ignored(tmp_path):
    p = tmp_path / "log.jsonl"
    log = rl.RolloutLog(p)
    run(log)
    log.close()
    again = rl.RolloutLog(p)
    n = len(p.read_text().splitlines())
    cid = next(i for (e, i) in again.events if e == "dispatch")
    row = again.events[("dispatch", cid)]
    assert again.dispatch(cid, run=row["run"], task_id=row["task_id"], seed=row["seed"], model_id=row["model_id"], sampling_sha256=row["sampling_sha256"], retry=row["retry"]) is False
    with pytest.raises(rl.RolloutRefused, match="other values"):
        again.dispatch(cid, run="other", task_id=row["task_id"], seed=row["seed"], model_id=row["model_id"], sampling_sha256=row["sampling_sha256"], retry=row["retry"])
    assert len(p.read_text().splitlines()) == n
    p.write_text(p.read_text() + '{"event": "dispatch", "id": "torn')
    assert len(rl.RolloutLog(p).events) == len(again.events)


def test_bad_identities_outcomes_and_counts_are_refused(tmp_path):
    log = rl.RolloutLog(tmp_path / "log.jsonl")
    with pytest.raises(rl.RolloutRefused, match="not 'unknown'"):
        log.dispatch("c", run="r", task_id="t", seed=1, model_id="unknown", sampling_sha256="x", retry=1)
    log.dispatch("c", run="r", task_id="t", seed=1, model_id=MODEL, sampling_sha256="x", retry=1)
    with pytest.raises(rl.RolloutRefused, match="outcome"):
        log.result("c", outcome="fine")
    with pytest.raises(rl.RolloutRefused, match="non-negative"):
        log.result("c", outcome="generated", usage={"prompt_tokens": -1, "completion_tokens": 2})
    with pytest.raises(rl.RolloutRefused, match="without a dispatch"):
        log.result("never", outcome="generated")


def test_review_0dbd759c_a_second_invocation_continues_the_physical_call_numbering(tmp_path):
    """The reviewer's restart case: the same journal, no sample checkpoint. Four sampler calls must be four durable dispatch records."""
    p = tmp_path / "log.jsonl"
    total = 0
    for _ in range(2):
        log = rl.RolloutLog(p)
        sampler = Sampler()
        run(log, sampler)
        total += sampler.calls
        log.close()
    s = rl.summarize(p)
    assert total == 4 and s["physical_calls"] == 4 and s["generated"] == 4                                       # chargeable sends == durable dispatch records


def test_review_0dbd759c_an_unanswered_call_is_a_hold_until_resolved_with_evidence_and_the_next_call_gets_a_new_ordinal(tmp_path):
    log = rl.RolloutLog(tmp_path / "log.jsonl")
    log.dispatch("k:1", run="r", task_id="t", seed=1, model_id=MODEL, sampling_sha256="x", retry=1)               # the process died after sending
    assert log.unresolved("k") == ["k:1"] and log.next_ordinal("k") == 2
    with pytest.raises(rl.RolloutRefused, match="evidence"):
        log.resolve("k:1", "ok")
    log.resolve("k:1", "the service usage export shows no completion for this request id")
    assert log.unresolved("k") == [] and rl.summarize(log)["physical_calls"] == 1


def test_review_0dbd759c_an_unlabelled_run_and_a_server_that_omits_its_model_cannot_spend(tmp_path):
    log = rl.RolloutLog(tmp_path / "a.jsonl")
    rows = pf.run_filter([STD], Sampler(), 1, score=lambda t, x: dict(reward=1), workers=1, ident={"model_id": MODEL}, sampling={}, rollout_log=log, retry=pf.RetryPolicy(max_attempts=1), sleep=lambda s: None)
    assert rows[0]["decision"] == "unresolved" and rl.summarize(log)["physical_calls"] == 0                    # refused BEFORE any send
    log2 = rl.RolloutLog(tmp_path / "b.jsonl")
    rows = pf.run_filter([STD], Sampler(served=None), 1, score=lambda t, x: dict(reward=1), workers=1, ident={"model_id": MODEL, "run": "r"}, sampling={}, rollout_log=log2, retry=pf.RetryPolicy(max_attempts=1), sleep=lambda s: None)
    assert rows[0]["decision"] == "unresolved" and rl.summarize(log2)["model_mismatch_calls"] == 1
    log3 = rl.RolloutLog(tmp_path / "c.jsonl")
    rows = pf.run_filter([STD], Sampler(served=None), 1, score=lambda t, x: dict(reward=1), workers=1, ident={"model_id": MODEL, "run": "r", "deployment_proven": True}, sampling={}, rollout_log=log3)
    assert rows[0]["decision"] != "unresolved" and rl.summarize(log3)["generated"] == 1                          # an operator-proven deployment may omit the field


def test_review_00acfbc6_a_torn_final_fragment_never_swallows_the_next_dispatch(tmp_path):
    p = tmp_path / "log"
    p.write_bytes(b'{"event":"dis')
    log = rl.RolloutLog(p)
    assert log.quarantine is not None and log.quarantine.read_bytes() == b'{"event":"dis'
    with pytest.raises(rl.RolloutRefused, match="quarantined"):
        log.dispatch("x:1", run="r", task_id="t", seed=1, model_id="a" * 64, sampling_sha256="b" * 64, retry=1)
    with pytest.raises(rl.RolloutRefused, match="evidence"):
        log.acknowledge_quarantine("ok")
    log.acknowledge_quarantine("the service usage export shows no request in that second")
    log.dispatch("x:1", run="r", task_id="t", seed=1, model_id="a" * 64, sampling_sha256="b" * 64, retry=1)
    log.close()
    again = rl.RolloutLog(p)
    assert again.unresolved() == ["x:1"] and again.next_ordinal("x") == 2 and again.quarantine is None
    again.close()
    again = rl.RolloutLog(p)                                                                                  # reopen twice: still one hold, no duplicate id
    assert again.unresolved() == ["x:1"]


def test_review_00acfbc6_a_whole_record_that_lost_only_its_newline_is_salvaged_and_interior_corruption_refuses(tmp_path):
    p = tmp_path / "a"
    rec = json.dumps({"event": "dispatch", "id": "k:1", "run": "r", "task_id": "t", "seed": 1, "model_id": "a" * 64, "sampling_sha256": "b" * 64, "retry": 1})
    p.write_bytes(rec.encode())
    log = rl.RolloutLog(p)
    assert log.unresolved() == ["k:1"] and log.quarantine is None
    log.close()
    assert p.read_bytes().endswith(b"\n")
    q = tmp_path / "b"
    q.write_bytes(b"not json\n" + rec.encode() + b"\n")
    with pytest.raises(rl.RolloutRefused, match="interior corruption"):
        rl.RolloutLog(q)


def test_review_00acfbc6_two_threads_of_one_sample_never_take_the_same_ordinal_and_lookup_is_constant_time(tmp_path):
    import threading
    import time as _t
    log = rl.RolloutLog(tmp_path / "log")
    got = []

    def work():
        for _ in range(25):
            got.append(log.dispatch_next("k", run="r", task_id="t", seed=1, model_id="a" * 64, sampling_sha256="b" * 64))
    ts = [threading.Thread(target=work) for _ in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert len(set(got)) == 100 and log.next_ordinal("k") == 101
    for i in range(20000):
        log._ord[f"s{i}"] = 1
    t0 = _t.perf_counter()
    for i in range(2000):
        log.next_ordinal("zzz")
    assert (_t.perf_counter() - t0) / 2000 < 0.0005                                                         # the reviewer measured 17.9 ms at 100k events


def test_review_5987996a_a_pending_quarantine_survives_restarts_until_acknowledged_with_evidence(tmp_path):
    p = tmp_path / "log"
    p.write_bytes(b'{"event":"dis')
    log = rl.RolloutLog(p)
    assert log.quarantine is not None
    log.close()
    again = rl.RolloutLog(p)                                                                                  # restart WITHOUT acknowledging: the fragment is still pending
    assert again.quarantine is not None
    with pytest.raises(rl.RolloutRefused, match="quarantined"):
        again.dispatch("x:1", run="r", task_id="t", seed=1, model_id="a" * 64, sampling_sha256="b" * 64, retry=1)
    again.acknowledge_quarantine("the service usage export shows no request in that second")
    again.close()
    third = rl.RolloutLog(p)                                                                                  # acknowledged: stays acknowledged across a restart
    assert third.quarantine is None
    third.dispatch("x:1", run="r", task_id="t", seed=1, model_id="a" * 64, sampling_sha256="b" * 64, retry=1)


def test_data_10_review_a_damaged_or_doubled_journal_is_refused_by_the_open_and_by_the_summary(tmp_path):
    rec = {"event": "dispatch", "id": "t:1", "task": "t", "seed": 1, "retry": 1}
    p = tmp_path / "j.jsonl"
    p.write_text(json.dumps(rec) + "\nnot json\n" + json.dumps(dict(rec, id="t:2")) + "\n")
    with pytest.raises(rl.RolloutRefused):
        rl.summarize(p)
    p.write_text(json.dumps(rec) + "\n" + json.dumps({"x": 1}) + "\n")                 # valid json without event or id: a refusal, not a KeyError
    with pytest.raises(rl.RolloutRefused):
        rl.summarize(p)
    p.write_text(json.dumps(rec) + "\n" + json.dumps(dict(rec, seed=2)) + "\n")         # the same id with another payload
    with pytest.raises(rl.RolloutRefused, match="twice"):
        rl.summarize(p)
    with pytest.raises(rl.RolloutRefused, match="twice"):
        rl.RolloutLog(p)
    p.write_text(json.dumps(rec) + "\n" + json.dumps(rec) + "\n")                      # an identical repeat is harmless
    assert rl.summarize(p)["physical_calls"] == 1


def test_data_10_review_a_rerun_may_replace_an_unresolved_decision_and_a_regrade_keeps_the_verdict(tmp_path):
    p = tmp_path / "j.jsonl"
    log = rl.RolloutLog(p)
    assert log.decision("t1", "unresolved")
    assert log.decision("t1", "keep")                       # the rerun resolved it
    with pytest.raises(rl.RolloutRefused):
        log.decision("t1", "too_hard")                      # a real decision is final
    assert not log.decision("t1", "keep")
    assert log.grade("s1", outcome="ok", reward=1, verifier_cpu_s=0.1, verifier_wall_s=0.2, task_id="t1")
    assert not log.grade("s1", outcome="ok", reward=1, verifier_cpu_s=0.3, verifier_wall_s=0.9, task_id="t1")   # same verdict, other timings
    with pytest.raises(rl.RolloutRefused):
        log.grade("s1", outcome="ok", reward=0, verifier_cpu_s=0.1, verifier_wall_s=0.2, task_id="t1")           # another verdict is refused
    log.close()
    again = rl.RolloutLog(p)                                 # the journal with both decision lines reopens
    assert again.events[("decision", "t1")]["decision"] == "keep"
    assert rl.summarize(p)["graded"] == 1
    again.close()


def test_data_10_review_run_filter_survives_a_rerun_after_an_unresolved_task_with_the_same_journal(tmp_path):
    p = tmp_path / "j.jsonl"

    class Down(Sampler):
        def __call__(self, prompt, seed):
            self.local.u = None
            raise TimeoutError("outage")

    log = rl.RolloutLog(p)
    try:
        run(log, Down(), retry=pf.RetryPolicy(attempts=1) if hasattr(pf.RetryPolicy(), "attempts") else pf.RetryPolicy())
    except Exception:  # noqa: BLE001
        pass                                              # the first run may end with an exit-2 style failure; the journal holds what it spent
    log.close()
    log = rl.RolloutLog(p)
    rows = run(log)                                       # the outage is over: the same journal, the same task
    assert rows and all(r["decision"] != "unresolved" for r in (rows.values() if isinstance(rows, dict) else rows))
    log.close()


def test_data_10_review_a_grader_error_is_replaced_by_the_retry_that_grades_the_sample(tmp_path):
    p = tmp_path / "j.jsonl"
    log = rl.RolloutLog(p)
    assert log.grade("s1", outcome="grader_error", reward=None, verifier_cpu_s=None, verifier_wall_s=0.1, task_id="t1")
    assert log.grade("s1", outcome="ok", reward=1, verifier_cpu_s=0.1, verifier_wall_s=0.2, task_id="t1")          # the retry succeeded
    with pytest.raises(rl.RolloutRefused):
        log.grade("s1", outcome="grader_error", reward=None, verifier_cpu_s=None, verifier_wall_s=0.1, task_id="t1")   # a verdict is not undone by a later error
    log.close()
    again = rl.RolloutLog(p)
    assert again.events[("grade", "s1")]["outcome"] == "ok" and rl.summarize(p)["graded"] == 1
    again.close()


def test_data_10_review_a_restart_reuses_a_journalled_verdict_whose_checkpoint_line_was_lost(tmp_path):
    """A sample graded `ok` whose checkpoint line never reached disk (a crash in between) is neither sampled nor graded again on restart: a transient grader
    error on the second grade used to meet the journalled verdict and stop the whole filter (post-merge review of #2343)."""
    p, ck = tmp_path / "j.jsonl", tmp_path / "ck.jsonl"
    kw = dict(workers=1, ident={"model_id": MODEL, "run": "r"}, sampling={"t": 0.8}, checkpoint=ck, sleep=lambda s: None)
    log = rl.RolloutLog(p)
    first = pf.run_filter([STD], Sampler(), 2, score=lambda t, text: dict(reward=int(text)), rollout_log=log, **kw)
    log.close()
    lines = ck.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    ck.write_text(lines[0] + "\n", encoding="utf-8")         # the second sample's checkpoint line was lost in the crash

    def broken(t, text):
        raise RuntimeError("grader container died")           # the restart meets a transient grader error

    again, sampler = rl.RolloutLog(p), Sampler()
    rows = pf.run_filter([STD], sampler, 2, score=broken, rollout_log=again, **kw)
    assert sampler.calls == 0                                 # nothing is paid twice
    assert rows[0]["decision"] == first[0]["decision"] and rows[0]["pass_rate"] == first[0]["pass_rate"]
    assert len(ck.read_text(encoding="utf-8").splitlines()) == 2          # the lost checkpoint line is written back from the journal
    assert rl.summarize(again)["graded"] == 2
    again.close()


def test_data_10_review_a_connect_timeout_is_journalled_as_a_timeout(tmp_path):
    """urlopen reports a connect timeout as URLError(reason=TimeoutError); the sampler wraps it in ServiceError, so the cause is the URLError, not the
    TimeoutError. It is a timeout all the same, not a service error (post-merge review of #2343)."""
    import urllib.error

    class ConnectTimeout(Sampler):
        def __call__(self, prompt, seed):
            if self.calls == 0:
                self.calls += 1
                self.local.u = None
                try:
                    raise urllib.error.URLError(TimeoutError("timed out"))
                except urllib.error.URLError as e:
                    raise pf.ServiceError(f"URLError: {e}") from e
            return super().__call__(prompt, seed)

    log = rl.RolloutLog(tmp_path / "log.jsonl")
    run(log, ConnectTimeout(), k=1, retry=pf.RetryPolicy(max_attempts=3))
    outcomes = sorted(r["outcome"] for (ev, _), r in log.events.items() if ev == "result")
    assert outcomes == ["generated", "timeout"]
