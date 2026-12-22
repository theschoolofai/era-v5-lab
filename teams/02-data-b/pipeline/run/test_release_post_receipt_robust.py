"""`finish_fetch.release` records a problem for any post-training receipt or frozen post plan, and never raises (G10, after the plan commands were held to this on #2384).

The global release is the last gate: it reads the post-training receipt (`POST_RECEIPT.json`, written by `post_plan.py reconcile --receipt`) and the frozen post plan it must be
for. Both are files. A receipt that is valid JSON but not what the release reads (a list, a `sets` that is a list, a set entry that is a string, a `publication` that is a
number) used to raise out of `release`, so no result file was written and the release record had no reason. The release is refused either way; a problem names why.

Each case damages one thing of a valid receipt (every key at every depth to nine wrong values and a deletion, the whole file as a list, a string, a number, null, empty, NULs
and not JSON) or of the frozen plan, and holds one property: `release` returns a result whose `complete` is false, and it writes its result file.

    python -m pytest pipeline/run/test_release_post_receipt_robust.py -q"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "10-post-training" / "sft"))
import finish_fetch as ff  # noqa: E402
import pytest  # noqa: E402
from test_release_acceptance import _post, accept_all, build  # noqa: E402

RAW = (b"", b"\x00" * 16, b"\xff\xfe{", b"{not json", b"[" * 5000)
VALUES = (None, "", 0, -1, True, [], {}, "zz", 10 ** 9, [None], {"a": None})
DELETE = object()
WHOLE = (("a list", [1, 2]), ("a string", "x"), ("a number", 7), ("null", None), ("an empty object", {}), ("an empty list", []))


def mutations(doc, depth=3, max_index=2):
    """(label, damaged copy) for every key of every object and every early element of every list in `doc`, to each wrong value and (for keys) a deletion."""
    def walk(node, path):
        if len(path) >= depth:
            return
        keys = list(node) if isinstance(node, dict) else list(range(min(len(node), max_index))) if isinstance(node, list) else []
        for key in keys:
            for value in (*VALUES, DELETE):
                if value is DELETE and isinstance(node, list):
                    continue
                yield (*path, key), value
            yield from walk(node[key], (*path, key))

    for path, value in walk(doc, ()):
        copy = json.loads(json.dumps(doc))
        parent = copy
        for step in path[:-1]:
            parent = parent[step]
        if value is DELETE:
            del parent[path[-1]]
        else:
            parent[path[-1]] = value
        yield "/".join(map(str, path)) + " = " + ("<deleted>" if value is DELETE else repr(value)), copy


class Gate:
    """One accepted pretraining result, one valid receipt and plan; `ask(receipt_text, plan_text)` runs the global release on them."""

    def __init__(self, tmp_path):
        self.m, self.mp, queues = build(tmp_path)
        _, self.results = accept_all(tmp_path, self.m, self.mp, queues)
        self.plan = tmp_path / "pp.json"
        self.plan.write_text(json.dumps({"sets": [{"id": "s1", "stage": "sft"}]}))
        self.post = _post(tmp_path, self.m["run_id"], plan_sha256=ff._sha(self.plan))
        self.tmp, self.n = tmp_path, 0
        self.doc = json.loads(self.post.read_text(encoding="utf-8"))
        self.plan_doc = json.loads(self.plan.read_text(encoding="utf-8"))

    def ask(self, receipt=None, plan=None, label="", damaged=True):
        """(problem or None, result): a problem is an exception, or a result that is complete or has no post-training finding when the receipt was damaged."""
        for path, content in ((self.post, receipt), (self.plan, plan)):
            if content is not None:
                path.write_bytes(content if isinstance(content, bytes) else (content if isinstance(content, str) else json.dumps(content)).encode("utf-8"))
        self.n += 1
        out = self.tmp / f"rel{self.n}.json"
        try:
            res = ff.release(self.mp, self.results, out, post=str(self.post), post_plan=str(self.plan), trusted_post_plan_sha256=ff._sha(self.plan), trusted_sha256=ff._sha(self.mp))
        except BaseException as exc:
            return f"{label}: {type(exc).__name__}: {str(exc)[:120]}", None
        if res.get("complete"):
            return f"{label}: the release is complete", res
        if not out.is_file():
            return f"{label}: no result file was written", res
        if damaged and (not any(p.startswith("post-training:") for p in res["problems"]) or "post" in res["stage_roots"]):
            return f"{label}: accepted at the post-training stage (no post-training finding, or a post stage root)", res          # D3 is not given, so `complete` alone proves nothing
        return None, res


@pytest.fixture
def gate(tmp_path):
    return Gate(tmp_path)


def test_the_undamaged_receipt_and_plan_give_no_post_training_finding(gate):
    problem, res = gate.ask(gate.doc, gate.plan_doc, damaged=False)
    assert problem is None and not any(p.startswith("post-training:") for p in res["problems"]), (problem, res["problems"])
    assert res["stage_roots"].get("post") == gate.doc["digest"], res["stage_roots"]                 # the positive control: an accepted receipt puts its digest in the release


def redigested(doc):
    """The damaged receipt with a digest that matches it: a writer with a bug, or a hand edit that was signed, gets past the digest check to the checks after it."""
    import post_plan
    return dict(doc, digest=post_plan.receipt_digest(doc)) if isinstance(doc, dict) else doc


def test_a_receipt_in_any_damage_gets_a_result_with_a_problem(gate):
    problems, n = [], 0
    for label, doc in [*mutations(gate.doc, depth=4, max_index=2), *WHOLE]:
        if doc == gate.doc or re.match(r"sets/[^/]+/(evidence(/| = \{'a')|publication/remote = 'zz')", label):
            continue                      # the same value written back is no damage; the content of an evidence object is read by the plan's validators, the release needs it to be a non-empty object; any other text is a remote
        gate.ask(gate.doc, gate.plan_doc)                                       # a valid plan again (its hash is trusted by the release)
        for how, damaged in (("", doc), (" (digest recomputed)", redigested(doc) if not label.startswith("digest") else doc)):
            problem, res = gate.ask("null" if damaged is None else damaged, None, f"receipt {label}{how}")          # None would mean "leave the file as it is"
            n += 1
            if problem:
                problems.append(problem)
    assert not problems, f"{len(problems)} of {n} damages: " + " | ".join(problems[:12])
    assert n >= 200


@pytest.mark.parametrize("raw", RAW)
def test_a_receipt_file_that_is_not_text_gets_a_result_with_a_problem(gate, raw):
    problem, res = gate.ask(raw, None, f"receipt bytes {raw[:5]!r}")
    assert problem is None, problem
    assert any(p.startswith("post-training:") for p in res["problems"])


def test_a_frozen_plan_in_any_damage_gets_a_result_with_a_problem(gate):
    """The receipt of this case names the damaged plan's own hash (and is re-signed), and the trusted hash is the damaged file's: the sets of the plan are then read."""
    import hashlib
    problems, n = [], 0
    for label, doc in [*mutations(gate.plan_doc, depth=3, max_index=2), *WHOLE]:
        raw = (doc if isinstance(doc, str) else json.dumps(doc)).encode("utf-8")
        receipt = redigested(dict(gate.doc, plan_sha256=hashlib.sha256(raw).hexdigest()))
        problem, res = gate.ask(receipt, raw, f"plan {label}")
        n += 1
        if problem:
            problems.append(problem)
    assert not problems, f"{len(problems)} of {n} damages: " + " | ".join(problems[:12])
    assert n >= 20


# ---- Data A's review of #2385 at 71af9e7b: a receipt that only looks verified, a plan that is not a set of distinct ids, and one read of the plan ----

LOOK_ALIKES = [("publication/verified", "false"), ("publication/verified", 1), ("publication/verified", "yes"), ("publication/verified", [1]), ("publication/verified", {"a": 1}),
               ("publication/verified", None), ("publication/remote", ""), ("publication/remote", None), ("publication/remote", 5), ("publication", {}), ("publication", []),
               ("evidence", None), ("evidence", {}), ("evidence", []), ("evidence", "x"), ("evidence", 5), ("evidence", [1]),
               ("status", None), ("stage", ""), ("stage", None)]


@pytest.mark.parametrize("field, value", LOOK_ALIKES)
def test_a_receipt_whose_set_only_looks_verified_or_evidenced_is_not_a_production_release(gate, field, value):
    """The re-digested receipt of a set whose publication or evidence is a truthy look-alike: a complete production release came out of it."""
    doc = json.loads(json.dumps(gate.doc))
    node = doc["sets"]["s1"]
    parts = field.split("/")
    for step in parts[:-1]:
        node = node[step] if isinstance(node.get(step), dict) else node.setdefault(step, {})
    node[parts[-1]] = value
    if field == "stage":
        gate.plan_doc["sets"][0]["stage"] = value                                 # the plan and the receipt agree on the damaged stage, so only the shape can refuse it
    problem, res = gate.ask(redigested(doc), gate.plan_doc if field == "stage" else None, f"{field} = {value!r}")
    assert problem is None, problem
    assert "post" not in res["stage_roots"]


@pytest.mark.parametrize("gaps", ["a gap", 1, {"s1": "x"}, None, [""], ["s1: not published and read back"], "DELETE"])
def test_a_receipt_whose_gaps_is_not_an_empty_list_is_not_a_complete_release(gate, gaps):
    doc = json.loads(json.dumps(gate.doc))
    if gaps == "DELETE":
        del doc["gaps"]
    else:
        doc["gaps"] = gaps
    problem, res = gate.ask(redigested(doc), None, f"gaps = {gaps!r}")
    assert problem is None, problem
    assert any("gaps" in p for p in res["problems"] if p.startswith("post-training:")), res["problems"]


def test_the_same_receipt_with_the_real_shapes_is_accepted_at_the_post_stage(gate):
    """The positive control of the cases above: the same set with evidence an object, verified True and a remote is accepted, so the refusals are the look-alikes' alone."""
    problem, res = gate.ask(redigested(json.loads(json.dumps(gate.doc))), None, "control", damaged=False)
    assert problem is None, problem
    assert res["stage_roots"].get("post") == gate.doc["digest"], res["problems"]


@pytest.mark.parametrize("sets", [[], [{"id": "s1", "stage": "sft"}, {"id": "s1", "stage": "sft"}], [{"id": "", "stage": "sft"}], [{"id": "s1", "stage": ""}]])
def test_a_plan_with_no_sets_a_repeated_or_empty_id_or_an_empty_stage_is_not_a_plan(gate, sets):
    import hashlib
    raw = json.dumps({"sets": sets}).encode()
    receipt = redigested(dict(gate.doc, plan_sha256=hashlib.sha256(raw).hexdigest()))
    problem, res = gate.ask(receipt, raw, f"plan sets {sets!r}")
    assert problem is None, problem
    assert any("is not a plan" in p for p in res["problems"]), res["problems"]


def test_a_missing_frozen_plan_is_a_recorded_problem_not_a_traceback(gate):
    gone = gate.tmp / "no-such-plan.json"
    res = ff.release(gate.mp, gate.results, gate.tmp / "r.json", post=str(gate.post), post_plan=str(gone), trusted_post_plan_sha256="1" * 64, trusted_sha256=ff._sha(gate.mp))
    assert not res["complete"] and any("cannot be read" in p for p in res["problems"]), res["problems"]


def test_the_plan_is_read_once_so_a_replacement_after_the_read_changes_nothing(gate, monkeypatch):
    """The plan's digest and its sets come from one read: a plan swapped in after that read (with other sets, or not a plan at all) is not looked at."""
    real, calls = ff._plan_snapshot, []

    def read_then_replace(path):
        calls.append(path)
        snapshot = real(path)
        Path(path).write_text("not a plan at all")                                    # the swap that the second read of the old code tripped over
        return snapshot
    monkeypatch.setattr(ff, "_plan_snapshot", read_then_replace)
    trusted = ff._sha(gate.plan)
    res = ff.release(gate.mp, gate.results, gate.tmp / "r.json", post=str(gate.post), post_plan=str(gate.plan), trusted_post_plan_sha256=trusted, trusted_sha256=ff._sha(gate.mp))
    assert len(calls) == 1
    assert not any(p.startswith("post-training:") for p in res["problems"]), res["problems"]
    assert res["stage_roots"].get("post") == gate.doc["digest"]


@pytest.mark.parametrize("publication", [[1], [], 5, True, "x", "verified"])
def test_a_publication_that_is_not_an_object_is_refused_for_every_set_also_in_a_rehearsal_and_for_d3(gate, publication):
    """Data A's re-review of #2385 at d1f0ed83: the publication shape was only read where verified publication is required, so a list, number, Boolean or text was accepted for a rehearsal set or a D3 set."""
    for stage, production in (("sft", False), ("d3", True)):
        doc = json.loads(json.dumps(gate.doc))
        doc["sets"]["s1"].update(stage=stage, publication=publication)
        if production:
            doc["mode"] = "production"
        else:
            doc["mode"] = "rehearsal"
        problem = ff._receipt_shape_problem(redigested(doc), production)
        assert problem and "publication that is not an object" in problem, (stage, production, problem)
    doc = json.loads(json.dumps(gate.doc))
    doc["sets"]["s1"].update(stage="d3", publication=None)
    assert ff._receipt_shape_problem(redigested(doc), True) is None                       # the control: a D3 set has no publication, null or absent
    del doc["sets"]["s1"]["publication"]
    assert ff._receipt_shape_problem(redigested(doc), True) is None


def test_a_rehearsal_receipt_with_a_publication_that_is_not_an_object_gets_a_post_training_finding(gate):
    doc = json.loads(json.dumps(gate.doc))
    doc.update(mode="rehearsal")
    doc["sets"]["s1"]["publication"] = [1]
    res = ff.release(gate.mp, gate.results, gate.tmp / "r.json", production=False, post=str(_write(gate, redigested(doc))), trusted_sha256=ff._sha(gate.mp))
    assert any(p.startswith("post-training:") and "publication" in p for p in res["problems"]), res["problems"]
    assert "post" not in res["stage_roots"]


def _write(gate, doc):
    gate.post.write_text(json.dumps(doc), encoding="utf-8")
    return gate.post
