"""rollout_log.py - a durable, idempotent journal of every PHYSICAL inference call and every grading outcome (reviews 92ed8006 7B, a5f5dc8f).

Events (one JSON line each, appended and fsynced):
  dispatch   written BEFORE the external call. call_id = <sample key>:<retry ordinal>. A dispatch with no result is an UNRESOLVED call: the service may have spent GPU on it, so its usage is
             unknown and a funded hold, never zero.
  result     one per call: terminal outcome (generated | service_error | timeout | model_mismatch), the usage the server reported, finish reason, truncation, latency and the SERVED model.
  grade      one per logical sample: verifier outcome (ok | grader_error | dependency_error), reward, verifier CPU seconds when the grader reports them (never a guess) and wall seconds.
  decision   one per task: keep | too_hard | too_easy | unresolved. Whether a trajectory was kept comes from here, never from its reward.
A replay of an event with the same id and payload is a no-op; the same id with another payload is refused. Usage is KNOWN only when prompt and completion tokens are both non-negative integers.
"""
import hashlib
import json
import os
import threading
import time
from pathlib import Path

CALL_OUTCOMES = ("generated", "service_error", "timeout", "model_mismatch")
GRADE_OUTCOMES = ("ok", "grader_error", "dependency_error")
DECISIONS = ("keep", "too_hard", "too_easy", "unresolved")


class RolloutRefused(ValueError):
    pass


def attempt_id(run, task_hash, seed, model_id, sampling, grader):
    return hashlib.sha256(json.dumps([run, task_hash, seed, model_id, sampling, grader], sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _tok(v, name):
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, int) or v < 0:
        raise RolloutRefused(f"{name} must be a non-negative integer or absent, got {v!r}")
    return v


def _supersedes(old, new):
    """A task decision of `unresolved` and a grade whose outcome is an error are provisional (a sampler outage, a missing scorer module): a rerun that resolves the task writes the real decision, which replaces it. A real decision is final."""
    if new.get("event") == "decision" and old.get("event") == "decision":
        return old.get("decision") == "unresolved" and new.get("decision") != "unresolved"
    if new.get("event") == "grade" and old.get("event") == "grade":      # a grader error is not a verdict: the retry that grades the sample replaces it
        return old.get("outcome") != "ok" and new.get("outcome") == "ok"
    return False


class RolloutLog:
    """The append-only call journal. Restart rules (review 00acfbc6): a complete line that does not parse is CORRUPTION and refuses the open; an unterminated final fragment is salvaged when it is a whole
    record, else QUARANTINED to its own file and the journal refuses new dispatches until an operator acknowledges it with written evidence (it may have been a paid request). Ordinals and open calls
    are indexed, so a lookup is O(1) and allocation plus write happen under one lock."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.events = {}                       # (event, id) -> row
        self._ord = {}                         # sample key -> highest physical ordinal ever dispatched
        self._open = {}                        # call id -> True while dispatched and unanswered
        def pending():
            return next((p for p in sorted(self.path.parent.iterdir())
                         if p.name.startswith(self.path.name + ".quarantine-")
                         and not p.name.endswith(".ack") and not Path(str(p)+".ack").is_file()), None)
        self._pending = pending
        self.quarantine = pending()
        if self.path.exists():
            raw = self.path.read_bytes()
            body, nl, frag = raw.rpartition(b"\n")
            if not nl:
                body, frag = b"", raw
            for n, line in enumerate(body.decode("utf-8", errors="strict").splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                    r["event"], r["id"]
                except (ValueError, KeyError, TypeError):
                    raise RolloutRefused(f"{self.path.name} line {n} is not a valid journal record: interior corruption refuses the open (the original is untouched)")
                self._index(r)
            if frag.strip():
                try:
                    r = json.loads(frag.decode("utf-8"))
                    r["event"], r["id"]
                    self._index(r)
                    with open(self.path, "ab") as f:                       # a whole record that only lost its newline: keep it
                        f.write(b"\n")
                except (ValueError, KeyError, TypeError, UnicodeDecodeError):
                    q = self.path.with_name(self.path.name + f".quarantine-{time.time_ns()}")
                    q.write_bytes(frag)
                    with open(self.path, "r+b") as f:
                        f.truncate(len(body) + (1 if nl else 0))
                    self.quarantine = q
        self.f = open(self.path, "a", encoding="utf-8")

    def _index(self, r):
        old = self.events.get((r["event"], r["id"]))
        if old is not None and old != r and not _supersedes(old, r):
            raise RolloutRefused(f"{self.path.name}: the {r['event']} record {r['id']!r} appears twice with different content (two writers, or an edit): the journal is refused")
        self.events[(r["event"], r["id"])] = r
        if r["event"] == "dispatch":
            k, _, o = r["id"].rpartition(":")
            if o.isdigit():
                self._ord[k] = max(self._ord.get(k, 0), int(o))
            if ("result", r["id"]) not in self.events:
                self._open[r["id"]] = True
        elif r["event"] == "result":
            self._open.pop(r["id"], None)

    def acknowledge_quarantine(self, evidence):
        """The operator has checked the service for a request that the quarantined fragment may have recorded."""
        if len(str(evidence).strip()) < 20:
            raise RolloutRefused("acknowledging a quarantined fragment needs written evidence (at least 20 characters)")
        if self.quarantine is None:
            raise RolloutRefused("no pending quarantine")
        import os
        ack = Path(str(self.quarantine)+".ack")
        tmp = self.quarantine.with_name(".ack-" + str(time.time_ns()))
        with tmp.open("x") as out:
            out.write(json.dumps({"fragment": self.quarantine.name, "evidence": str(evidence), "time": time.time()}))
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp, ack)
        self.quarantine = self._pending()

    @property
    def rows(self):                            # the merged view per call, for readers that want one row per physical call
        out = {}
        for (ev, i), r in self.events.items():
            if ev in ("dispatch", "result"):
                out.setdefault(i, {}).update(r)
        return out

    def _put(self, event, ident, row):
        if not ident:
            raise RolloutRefused(f"a {event} event needs an id")
        row = dict(row, event=event, id=ident)
        with self.lock:
            old = self.events.get((event, ident))
            if old is not None and old != row:
                if event == "grade" and all(old.get(k) == row.get(k) for k in ("task_id", "outcome", "reward")):
                    return False        # a re-graded sample after a restart: the wall and cpu times of the second run never repeat, the verdict is the fact
                if not _supersedes(old, row):
                    raise RolloutRefused(f"{event} {ident[:20]} was recorded with other values")
            elif old is not None:
                return False
            if event == "dispatch" and self.quarantine is not None:
                raise RolloutRefused(f"an unreadable journal fragment was quarantined ({self.quarantine.name}); acknowledge it with evidence before any new dispatch")
            self.f.write(json.dumps(row, sort_keys=True) + "\n")
            self.f.flush()
            os.fsync(self.f.fileno())
            self._index(row)
            return True

    def next_ordinal(self, sample_key):
        """The next physical-call ordinal of a logical sample: one more than every dispatch ever journalled for it. O(1)."""
        return self._ord.get(sample_key, 0) + 1

    def unresolved(self, sample_key=None):
        """Dispatched calls with no result: the service may have spent GPU on them. Each is a funded hold until `resolve()` records what the service evidence says."""
        return [cid for cid in self._open if sample_key is None or cid.startswith(sample_key + ":")]

    def resolve(self, call_id, evidence):
        """A restart cannot know what an in-flight call returned: record it as `timeout` with the written evidence (service log, usage export) so it stops being an open hold but is still counted as a physical call."""
        if len(str(evidence).strip()) < 20:
            raise RolloutRefused("resolving an unanswered call needs written evidence (at least 20 characters)")
        return self.result(call_id, outcome="timeout", error=f"resolved after restart: {evidence}")

    def dispatch(self, call_id, *, run, task_id, seed, model_id, sampling_sha256, retry):
        if not model_id or str(model_id).lower() == "unknown":
            raise RolloutRefused("a call receipt needs the checkpoint's identity, not 'unknown'")
        return self._put("dispatch", call_id, {"run": run, "task_id": task_id, "seed": seed, "model_id": model_id, "sampling_sha256": sampling_sha256, "retry": retry})

    def dispatch_next(self, sample_key, *, run, task_id, seed, model_id, sampling_sha256):
        """Allocate the next ordinal AND write the dispatch under one lock: two threads of one sample can never take the same ordinal. Returns the call id; send nothing before this returns."""
        with self.lock:
            n = self.next_ordinal(sample_key)
            cid = f"{sample_key}:{n}"
            self.dispatch(cid, run=run, task_id=task_id, seed=seed, model_id=model_id, sampling_sha256=sampling_sha256, retry=n)
            return cid

    def result(self, call_id, *, outcome, usage=None, error=None):
        if outcome not in CALL_OUTCOMES:
            raise RolloutRefused(f"call outcome {outcome!r} is not one of {CALL_OUTCOMES}")
        if ("dispatch", call_id) not in self.events:
            raise RolloutRefused(f"a result for {call_id[:20]} without a dispatch")
        u = usage or {}
        pt, ct = _tok(u.get("prompt_tokens"), "prompt_tokens"), _tok(u.get("completion_tokens"), "completion_tokens")
        row = {"outcome": outcome, "prompt_tokens": pt, "completion_tokens": ct, "usage_known": pt is not None and ct is not None, "finish_reason": u.get("finish_reason"),
               "truncated": u.get("truncated"), "latency_s": u.get("latency_s"), "served_model": u.get("served_model"), "tool_observation_tokens": _tok(u.get("tool_observation_tokens"), "tool_observation_tokens"),
               "error": (error or "")[:200] or None}
        return self._put("result", call_id, row)

    def grade(self, sample_key, *, outcome, reward=None, verifier_cpu_s=None, verifier_wall_s=None, task_id=None):
        if outcome not in GRADE_OUTCOMES:
            raise RolloutRefused(f"grade outcome {outcome!r} is not one of {GRADE_OUTCOMES}")
        return self._put("grade", sample_key, {"task_id": task_id, "outcome": outcome, "reward": reward, "verifier_cpu_s": verifier_cpu_s, "verifier_wall_s": verifier_wall_s})

    def verdict(self, sample_key):
        """The reward of a sample whose grade is already journalled as `ok`, else None. A crash between the grade receipt and the checkpoint line leaves such a
        sample; the filter reuses this verdict on restart, so the sample is neither sampled (paid) nor graded again, and a transient error on a second grade cannot meet it."""
        with self.lock:
            r = self.events.get(("grade", sample_key))
            return r["reward"] if r is not None and r.get("outcome") == "ok" else None

    def decision(self, task_id, decision):
        if decision not in DECISIONS:
            raise RolloutRefused(f"decision {decision!r} is not one of {DECISIONS}")
        return self._put("decision", task_id, {"decision": decision})

    def close(self):
        self.f.close()


def summarize(path_or_log):
    if isinstance(path_or_log, RolloutLog):
        events = path_or_log.events
    else:
        events = {}
        for n, line in enumerate(Path(path_or_log).read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
                key = (r["event"], r["id"])
            except (ValueError, KeyError, TypeError):
                raise RolloutRefused(f"{Path(path_or_log).name} line {n} is not a valid journal record: a summary of a damaged journal would under-count the spend")
            if key in events and events[key] != r and not _supersedes(events[key], r):
                raise RolloutRefused(f"{Path(path_or_log).name}: the {key[0]} record {key[1]!r} appears twice with different content")
            events[key] = r
    disp = {i: r for (e, i), r in events.items() if e == "dispatch"}
    res = {i: r for (e, i), r in events.items() if e == "result"}
    grades = {i: r for (e, i), r in events.items() if e == "grade"}
    decisions = {i: r["decision"] for (e, i), r in events.items() if e == "decision"}
    s = {"physical_calls": len(disp), "resolved_calls": len(res), "unresolved_calls": len(disp) - len(res), "retries": sum(1 for r in disp.values() if r["retry"] > 1), "generated": 0, "failed_calls": 0,
         "prompt_tokens": 0, "completion_tokens": 0, "tool_observation_tokens": 0, "truncated": 0, "unknown_usage_calls": 0, "by_finish_reason": {}, "graded": len(grades),
         "grade_failures": sum(1 for g in grades.values() if g["outcome"] != "ok"), "verifier_cpu_s": 0.0, "verifier_wall_s": 0.0, "verifier_cpu_unreported": 0,
         "completion_tokens_by_decision": {}, "model_mismatch_calls": 0}
    for cid, d in disp.items():
        r = res.get(cid)
        if r is None:
            s["unknown_usage_calls"] += 1                         # dispatched, no answer: an outstanding hold, never zero
            continue
        s["generated" if r["outcome"] == "generated" else "failed_calls"] += 1
        s["model_mismatch_calls"] += r["outcome"] == "model_mismatch"
        s["truncated"] += 1 if r.get("truncated") else 0
        fr = r.get("finish_reason") or "unknown"
        s["by_finish_reason"][fr] = s["by_finish_reason"].get(fr, 0) + 1
        if not r["usage_known"]:
            s["unknown_usage_calls"] += 1
            continue
        s["prompt_tokens"] += r["prompt_tokens"]
        s["completion_tokens"] += r["completion_tokens"]
        s["tool_observation_tokens"] += r.get("tool_observation_tokens") or 0
        dec = decisions.get(d["task_id"], "undecided")
        s["completion_tokens_by_decision"][dec] = s["completion_tokens_by_decision"].get(dec, 0) + r["completion_tokens"]
    for g in grades.values():
        if g.get("verifier_cpu_s") is None:
            s["verifier_cpu_unreported"] += 1
        else:
            s["verifier_cpu_s"] += g["verifier_cpu_s"]
        s["verifier_wall_s"] += g.get("verifier_wall_s") or 0.0
    return s
