"""The plan's validators for the non-SFT stages give a verdict for any file, never a traceback (G10; the shard stage was held to this on #2381).

`post_plan.py reconcile` runs one validator per set (`post_validate.validate`: preference pairs, RL tasks, graded RL rows, SWE environments). Each reads a file that
another team's program wrote, so the file may be any JSON: a key of the wrong type, a value null, a list where an object is expected. A validator that raises
instead of returning (status, why, evidence) takes down the reconcile of the WHOLE plan, and the run's receipt with it.

The test builds one valid artifact per stage, damages one thing at a time (every key at every depth, to nine wrong values and a deletion, and the whole file
to a list, a string, a number, null and not-JSON), and holds one property: `validate` returns a verdict. It does not say which verdict (a damage the validator
accepts is not reported here); the existing tests in test_post_plan.py say what each stage must refuse.

    python -m pytest sft/test_post_validate_robust.py -q"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "rl-data"))
sys.path.insert(0, str(HERE.parent / "adapters"))
import post_validate as pv  # noqa: E402

STATUSES = {"MISSING", "STALE", "INVALID", "INCOMPLETE", "COMPLETE", "CORRUPT"}
VALUES = (None, "", 0, -1, True, [], {}, "zz", 10 ** 9, [None], {"a": None})
DELETE = object()
PLAN = {"frozen_at": 0}


def mutations(doc, depth=3, max_index=2):
    """Yield (label, damaged copy) for every key of every object and every early element of every list in `doc`, to each wrong value and to a deletion."""
    def walk(node, path):
        if len(path) >= depth:
            return
        if isinstance(node, dict):
            keys = list(node)
        elif isinstance(node, list):
            keys = list(range(min(len(node), max_index)))
        else:
            return
        for key in keys:
            for value in (*VALUES, DELETE):
                if value is DELETE and isinstance(node, list):
                    continue                                                # removing an element is a change of length, covered by the whole-file cases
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


WHOLE = (("a list", [1, 2]), ("a string", "x"), ("a number", 7), ("null", None), ("an empty object", {}), ("an empty list", []))


def ask(s, path):
    try:
        out = pv.validate(s, Path(path), PLAN)
    except BaseException as exc:                                        # a traceback is not a verdict
        return None, f"{type(exc).__name__}: {str(exc)[:140]}"
    if not (isinstance(out, tuple) and len(out) == 3 and out[0] in STATUSES and isinstance(out[1], str)):
        return None, f"not a verdict: {str(out)[:140]}"
    return out, None


class Seen:
    def __init__(self):
        self.n, self.refused, self.problems = 0, 0, []

    def record(self, label, s, path):
        out, problem = ask(s, path)
        self.n += 1
        if problem:
            self.problems.append(f"{label}: {problem}")
        elif out[0] != "COMPLETE":
            self.refused += 1

    def done(self, floor, refused_share=0.25):
        assert not self.problems, f"{len(self.problems)} of {self.n} damages gave no verdict: " + " | ".join(self.problems[:12])
        assert self.n >= floor and self.refused >= self.n * refused_share, f"{self.n} damages, {self.refused} refused: the harness is not exercising the validator"


def write(path, doc, jsonl=False):
    path.write_text(("".join(json.dumps(r) + "\n" for r in doc)) if jsonl else json.dumps(doc), encoding="utf-8")


# ---- preference pairs (manifest + shard)

def pref_files(tmp_path, rows=None, manifest=None):
    import preference_record as pr
    prov = {k: "x" for k in pr.PROVENANCE_KEYS}
    rows = rows if rows is not None else [pr.build_pair(f"p{i}", [1, 2, 3], [5, 6, 9], [7, 8, 9], stop_id=9, provenance=prov) for i in range(2)]
    shard = tmp_path / "shard-00000.jsonl"
    write(shard, rows, jsonl=True)
    man = manifest if manifest is not None else {"schema": pr.SHARD_SCHEMA, "set": "pref-x", "revision": "a" * 40, "codec": {"dictionary": "d" * 64}, "pairs": len(rows),
                                                 "shards": [{"name": shard.name, "sha256": hashlib.sha256(shard.read_bytes()).hexdigest(), "pairs": len(rows)}]}
    write(tmp_path / "m.json", man)
    s = {"id": "pref-x", "stage": "preference", "revision": "a" * 40, "dictionary_sha256": "d" * 64, "expected": 1, "output": "m.json"}
    return s, tmp_path / "m.json", rows, man, shard


def test_the_valid_preference_artifact_is_complete(tmp_path):
    s, m, *_ = pref_files(tmp_path)
    assert ask(s, m)[0][0] == "COMPLETE"


def test_a_preference_manifest_in_any_damage_gets_a_verdict(tmp_path):
    seen = Seen()
    s, m, _, man, _ = pref_files(tmp_path)
    for label, doc in mutations(man):
        write(m, doc)
        seen.record(f"manifest {label}", s, m)
    for label, doc in WHOLE:
        write(m, doc)
        seen.record(f"manifest as {label}", s, m)
    m.write_text("{not json", encoding="utf-8")
    seen.record("manifest not JSON", s, m)
    seen.done(60)


def test_a_preference_shard_row_in_any_damage_gets_a_verdict(tmp_path):
    seen = Seen()
    s, m, rows, man, shard = pref_files(tmp_path)
    for label, doc in mutations(rows[0]):
        write(shard, [doc, rows[1]], jsonl=True)
        man["shards"][0]["sha256"] = hashlib.sha256(shard.read_bytes()).hexdigest()           # a consistent edit: the manifest knows the damaged shard
        write(m, man)
        seen.record(f"row {label}", s, m)
    for label, doc in WHOLE:
        write(shard, [doc, rows[1]], jsonl=True)
        man["shards"][0]["sha256"] = hashlib.sha256(shard.read_bytes()).hexdigest()
        write(m, man)
        seen.record(f"row as {label}", s, m)
    shard.write_text("{broken\n" + json.dumps(rows[1]) + "\n", encoding="utf-8")
    man["shards"][0]["sha256"] = hashlib.sha256(shard.read_bytes()).hexdigest()
    write(m, man)
    seen.record("row not JSON", s, m)
    seen.done(100)


# ---- RL graded rows

def graded_files(tmp_path):
    rows = [{"id": "a", "scored": 8, "solved": 3, "decision": "keep"}, {"id": "b", "scored": 8, "solved": 0, "decision": "too_hard"}]
    doc = {"published": True, "unresolved_ids": [], "model_id": "m1", "k": 8, "tasks": 2, "rows": rows}
    s = {"id": "rl-g", "stage": "rl", "artifact": "graded", "expected": 2, "output": "g.json", "model_id": "m1", "k": 8}
    write(tmp_path / "g.json", doc)
    return s, tmp_path / "g.json", doc


def test_the_valid_graded_artifact_is_complete(tmp_path):
    s, f, _ = graded_files(tmp_path)
    out, problem = ask(s, f)
    assert problem is None and out[0] == "COMPLETE", (out, problem)         # the positive control: the mutations below start from a file the validator accepts


def test_a_graded_rl_file_in_any_damage_gets_a_verdict(tmp_path):
    seen = Seen()
    s, f, doc = graded_files(tmp_path)
    for label, d in mutations(doc):
        write(f, d)
        seen.record(f"graded {label}", s, f)
    for label, d in WHOLE:
        write(f, d)
        seen.record(f"graded as {label}", s, f)
    f.write_text("{not json", encoding="utf-8")
    seen.record("graded not JSON", s, f)
    seen.done(60)


# ---- RL tasks (JSONL)

def tasks_files(tmp_path):
    rows = [{"id": f"t{i}", "kind": "math", "problem": f"p{i}", "answer": str(i)} for i in range(3)]
    s = {"id": "rl-x", "stage": "rl", "artifact": "tasks", "expected": 3, "output": "t.jsonl"}
    write(tmp_path / "t.jsonl", rows, jsonl=True)
    return s, tmp_path / "t.jsonl", rows


def test_the_valid_tasks_artifact_is_complete(tmp_path):
    s, f, _ = tasks_files(tmp_path)
    assert ask(s, f)[0][0] == "COMPLETE"


def test_an_rl_task_row_in_any_damage_gets_a_verdict(tmp_path):
    seen = Seen()
    s, f, rows = tasks_files(tmp_path)
    for label, d in mutations(rows[0]):
        write(f, [d, *rows[1:]], jsonl=True)
        seen.record(f"task {label}", s, f)
    for label, d in WHOLE:
        write(f, [d, *rows[1:]], jsonl=True)
        seen.record(f"task as {label}", s, f)
    f.write_text("{broken\n" + json.dumps(rows[1]) + "\n", encoding="utf-8")
    seen.record("task not JSON", s, f)
    seen.done(30)


def test_a_plan_set_in_any_damage_gets_a_verdict(tmp_path):
    """The set entry of the plan is also an input (a hand-edited plan): every key of it damaged, with a valid artifact."""
    seen = Seen()
    s, f, _ = tasks_files(tmp_path)
    for label, d in mutations(s, depth=1):
        if d.get("stage") != "rl":                                           # the dispatcher reads the stage: another stage is another test
            continue
        seen.record(f"plan {label}", d, f)
    seen.done(10, refused_share=0)                                            # most keys of a set are optional for a tasks file: here only a verdict is asked


# ---- SWE environments (JSONL)

def swe_files(tmp_path):
    rows = [{"id": "a", "status": "approved"}, {"id": "b", "status": "approved"}]
    s = {"id": "swe-1", "stage": "swe", "expected": 2, "output": "j.jsonl"}
    write(tmp_path / "j.jsonl", rows, jsonl=True)
    return s, tmp_path / "j.jsonl", rows


def test_the_valid_swe_artifact_is_complete(tmp_path):
    s, f, _ = swe_files(tmp_path)
    assert ask(s, f)[0][0] == "COMPLETE"


def test_a_swe_row_in_any_damage_gets_a_verdict(tmp_path):
    seen = Seen()
    s, f, rows = swe_files(tmp_path)
    for label, d in mutations(rows[0]):
        write(f, [d, rows[1]], jsonl=True)
        seen.record(f"swe {label}", s, f)
    for label, d in WHOLE:
        write(f, [d, rows[1]], jsonl=True)
        seen.record(f"swe as {label}", s, f)
    f.write_text("{broken\n" + json.dumps(rows[1]) + "\n", encoding="utf-8")
    seen.record("swe not JSON", s, f)
    seen.done(15)


@pytest.mark.parametrize("raw", [b"\xff\xfe\x00", b"\x00" * 10, b"\xef\xbb\xbf{}", "é".encode("latin-1"), b"[" * 5000])
@pytest.mark.parametrize("make", [pref_files, graded_files, tasks_files, swe_files])
def test_a_file_that_is_not_text_gets_a_verdict(tmp_path, make, raw):
    s, f, *_ = make(tmp_path)
    f.write_bytes(raw)
    out, problem = ask(s, f)
    assert problem is None, problem


def test_a_malformed_artifact_is_invalid_with_the_error_named_and_a_valid_one_is_untouched(tmp_path):
    s, f, rows = swe_files(tmp_path)
    write(f, [{"id": ["not", "hashable"], "status": "approved"}, rows[1]], jsonl=True)
    status, why, evidence = pv.validate(s, f, PLAN)
    assert status == "INVALID" and "the swe artifact is not what its validator reads" in why and "TypeError" in why and evidence is None, (status, why)
    write(f, rows, jsonl=True)
    status, why, evidence = pv.validate(s, f, PLAN)
    assert status == "COMPLETE", (status, why)                                  # a valid file still completes


def test_one_malformed_artifact_does_not_stop_the_reconcile_of_the_other_sets(tmp_path):
    import post_plan as pp
    from test_post_plan import write as write_plan
    out = tmp_path / "out"
    out.mkdir()
    sets = [{"id": "swe-1", "stage": "swe", "expected": 2, "output": "j.jsonl"}, {"id": "swe-2", "stage": "swe", "expected": 2, "output": "k.jsonl"}]
    plan_path, _ = write_plan(tmp_path, sets)
    write(out / "j.jsonl", [{"id": {"a": 1}, "status": "approved"}, {"id": "b", "status": "approved"}], jsonl=True)
    write(out / "k.jsonl", [{"id": "a", "status": "approved"}, {"id": "b", "status": "approved"}], jsonl=True)
    res = pp.reconcile(pp.load(plan_path), out, evidence={})
    assert res["swe-1"][0] == "INVALID" and res["swe-2"][0] == "COMPLETE", res


def test_a_shard_name_the_file_system_cannot_hold_is_a_verdict_for_that_set_and_the_other_sets_go_on(tmp_path):
    """Data A's review of #2382: a 4,096-character shard name in a preference manifest raised OSError and stopped the reconcile of every other set."""
    import post_plan as pp
    from test_post_plan import write as write_plan
    out = tmp_path / "out"
    out.mkdir()
    bad = out / "bad"
    good = out / "good"
    bad.mkdir()
    good.mkdir()
    s_bad, m_bad, _, man, _ = pref_files(bad)
    man.update(set="pref-bad")
    man["shards"][0]["name"] = "a" * 4096
    write(m_bad, man)
    s_good, m_good, _, man_good, _ = pref_files(good)
    man_good.update(set="pref-good")
    write(m_good, man_good)
    s_bad.update(id="pref-bad", output="bad/m.json")
    s_good.update(id="pref-good", output="good/m.json")
    status, why, _ = ask(s_bad, m_bad)[0]
    assert status in ("CORRUPT", "INVALID") and "shard" in why, (status, why)
    plan_path, _ = write_plan(tmp_path, [s_bad, s_good])
    res = pp.reconcile(pp.load(plan_path), out, evidence={})
    assert res["pref-bad"][0] in ("CORRUPT", "INVALID") and res["pref-good"][0] == "COMPLETE", res


def test_a_file_that_cannot_be_read_is_invalid_for_that_set_and_names_the_error(tmp_path, monkeypatch):
    s, m, *_ = pref_files(tmp_path)
    def denied(path):
        raise PermissionError(13, "Permission denied")
    monkeypatch.setattr(pv, "sha256_file", denied)
    status, why, evidence = pv.validate(s, m, PLAN)
    assert status in ("CORRUPT", "INVALID") and evidence is None and why, (status, why)


# ---- Data A's re-review of #2382 at 3a630b1d: the artifact's own existence, size and age checks are inside the handler too ----

def _swe_set(tmp_path, name):
    s, f, rows = swe_files(tmp_path)
    s = dict(s, output=name)
    return s, f, rows


def test_an_output_name_the_file_system_cannot_hold_is_a_verdict_not_an_exception(tmp_path):
    s, f, _ = swe_files(tmp_path)
    s = dict(s, output="a" * 4096)
    out, problem = ask(s, tmp_path / ("a" * 4096))
    assert problem is None and out[0] in ("INVALID", "MISSING"), (out, problem)


def test_an_artifact_in_a_folder_that_cannot_be_searched_is_a_verdict_not_an_exception(tmp_path):
    import os
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("file modes do not stop root: a folder cannot be made unsearchable here")      # a CI container often runs as root (Team 10's note on #2382)
    s, f, _ = swe_files(tmp_path)
    locked = tmp_path / "locked"
    locked.mkdir()
    (locked / f.name).write_bytes(f.read_bytes())
    os.chmod(locked, 0)
    try:
        out, problem = ask(s, locked / f.name)
    finally:
        os.chmod(locked, 0o755)
    assert problem is None and out[0] in ("INVALID", "MISSING"), (out, problem)


@pytest.mark.parametrize("error, status", [(FileNotFoundError(2, "gone"), "MISSING"), (PermissionError(13, "denied"), "INVALID"), (OSError(5, "I/O error"), "INVALID")])
def test_a_failure_of_the_age_check_is_a_verdict_for_that_set(tmp_path, monkeypatch, error, status):
    s, f, _ = swe_files(tmp_path)
    def broken(path, plan):
        raise error
    monkeypatch.setattr(pv, "_fresh", broken)
    out, problem = ask(s, f)
    assert problem is None and out[0] == status, (out, problem)


def test_a_file_that_vanishes_between_the_existence_and_the_size_check_is_missing(tmp_path, monkeypatch):
    s, f, _ = swe_files(tmp_path)
    real = Path.stat
    def vanishing(self, *a, **k):
        if self == f:
            raise FileNotFoundError(2, "gone")
        return real(self, *a, **k)
    monkeypatch.setattr(Path, "stat", vanishing)
    out, problem = ask(s, f)
    assert problem is None and out[0] == "MISSING", (out, problem)


def test_a_file_the_artifact_names_that_is_missing_stays_invalid_not_missing(tmp_path):
    s, m, rows, man, shard = pref_files(tmp_path)
    shard.unlink()
    out, problem = ask(s, m)
    assert problem is None and out[0] in ("CORRUPT", "INVALID"), (out, problem)


def test_a_set_whose_check_raises_is_invalid_and_the_other_sets_still_get_their_verdict(tmp_path, monkeypatch):
    import post_plan as pp
    from test_post_plan import write as write_plan
    out = tmp_path / "out"
    out.mkdir()
    sets = [{"id": "swe-1", "stage": "swe", "expected": 2, "output": "j.jsonl"}, {"id": "swe-2", "stage": "swe", "expected": 2, "output": "k.jsonl"}]
    plan_path, _ = write_plan(tmp_path, sets)
    for name in ("j.jsonl", "k.jsonl"):
        write(out / name, [{"id": "a", "status": "approved"}, {"id": "b", "status": "approved"}], jsonl=True)
    real = pv.validate
    def flaky(s, path, plan, *a, **k):
        if s["id"] == "swe-1":
            raise PermissionError(13, "Permission denied")
        return real(s, path, plan, *a, **k)
    monkeypatch.setattr(pv, "validate", flaky)
    res = pp.reconcile(pp.load(plan_path), out, evidence={})
    assert res["swe-1"][0] == "INVALID" and "PermissionError" in res["swe-1"][1] and res["swe-2"][0] == "COMPLETE", res


def test_an_sft_set_whose_pointer_is_damaged_is_invalid_and_the_other_sets_still_get_their_verdict(tmp_path, monkeypatch):
    import post_plan as pp
    from test_post_plan import SET, write as write_plan
    out = tmp_path / "out"
    out.mkdir()
    write(out / "k.jsonl", [{"id": "a", "status": "approved"}, {"id": "b", "status": "approved"}], jsonl=True)
    plan_path, _ = write_plan(tmp_path, [{"id": SET, "stage": "sft"}, {"id": "swe-2", "stage": "swe", "expected": 2, "output": "k.jsonl"}])
    def damaged(*a, **k):
        raise KeyError("folder")
    monkeypatch.setattr(pp, "sft_result", damaged)
    res = pp.reconcile(pp.load(plan_path), out, evidence={})
    assert res[SET][0] == "INVALID" and "KeyError" in res[SET][1] and res["swe-2"][0] == "COMPLETE", res
