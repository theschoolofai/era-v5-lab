"""`finish_fetch.release` records a problem for any post-training receipt or frozen post plan, and never raises (G10, after the plan commands were held to this on #2384).

The global release is the last gate: it reads the post-training receipt (`POST_RECEIPT.json`, written by `post_plan.py reconcile --receipt`) and the frozen post plan it must be
for. Both are files. A receipt that is valid JSON but not what the release reads (a list, a `sets` that is a list, a set entry that is a string, a `publication` that is a
number) used to raise out of `release`, so no result file was written and the release record had no reason. The release is refused either way; a problem names why.

Each case damages one thing of a valid receipt (every key at every depth to nine wrong values and a deletion, the whole file as a list, a string, a number, null, empty, NULs
and not JSON) or of the frozen plan, and holds one property: `release` returns a result whose `complete` is false, and it writes its result file.

    python -m pytest pipeline/run/test_release_post_receipt_robust.py -q"""
from __future__ import annotations

import json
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

    def ask(self, receipt=None, plan=None, label=""):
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
        return None, res


@pytest.fixture
def gate(tmp_path):
    return Gate(tmp_path)


def test_the_undamaged_receipt_and_plan_give_no_post_training_finding(gate):
    problem, res = gate.ask(gate.doc, gate.plan_doc)
    assert problem is None and not any(p.startswith("post-training:") for p in res["problems"]), (problem, res["problems"])


def redigested(doc):
    """The damaged receipt with a digest that matches it: a writer with a bug, or a hand edit that was signed, gets past the digest check to the checks after it."""
    import post_plan
    return dict(doc, digest=post_plan.receipt_digest(doc)) if isinstance(doc, dict) else doc


def test_a_receipt_in_any_damage_gets_a_result_with_a_problem(gate):
    problems, n = [], 0
    for label, doc in [*mutations(gate.doc, depth=4, max_index=2), *WHOLE]:
        gate.ask(gate.doc, gate.plan_doc)                                       # a valid plan again (its hash is trusted by the release)
        for how, damaged in (("", doc), (" (digest recomputed)", redigested(doc) if not label.startswith("digest") else doc)):
            problem, res = gate.ask(damaged, None, f"receipt {label}{how}")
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
        if problem and "the release is complete" not in problem:
            problems.append(problem)
    assert not problems, f"{len(problems)} of {n} damages: " + " | ".join(problems[:12])
    assert n >= 20
