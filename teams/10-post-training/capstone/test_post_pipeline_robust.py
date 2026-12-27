"""`post_pipeline.py run` gives an exit code and a manifest for any converter record, never a traceback (G10; the plan's validators were held to this on #2382).

The pipeline converts each set with `sft_v1_records.py full`, which writes a record (`<set>.full.record.json`) and the gzipped parts, and then checks the record
before it cuts anything. The record is another program's file. A record whose value has the wrong type (a `parts` that is a number, a `rows_out` that is a list, a
part without its sha256) must stop the run at that set with a reason, like the bad records of test_post_pipeline.py; it must not raise out of `run`, which would
leave no manifest and no reason in the work folder.

Each case damages one thing of the record the fake converter writes (every key to eight wrong values and a deletion, every key of the first part, the file as a list,
a string, null and not-JSON) and holds one property: `run` returns an exit code, writes the manifest, and a damaged record never produces a release.

    python -m pytest capstone/test_post_pipeline_robust.py -q

Needs Team 5's stand-in harness (as test_post_pipeline.py does) and pyarrow."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("safetensors")
pytest.importorskip("pyarrow")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
try:
    from test_post_pipeline import FakeConverter, _args, _dictionary, _licence_table, native_standin  # noqa: F401  (fixtures and helpers)
    from test_sft_g5_resume import deterministic, standin  # noqa: F401  (fixtures)
except ImportError as exc:
    pytest.skip(f"Team 5 harness not available: {exc}", allow_module_level=True)
import post_pipeline as pp  # noqa: E402

VALUES = (None, "", 0, -1, True, [], {}, "zz", 10 ** 9)
DELETE = object()
WHOLE = ("[1, 2]", '"x"', "null", "7", "{not json", "", "\x00" * 8)


class Damaging(FakeConverter):
    """The fake converter, then `damage(record_dict) -> text` applied to the record file it wrote for set-a."""

    def __init__(self, codec, damage):
        super().__init__(codec)
        self.damage = damage

    def __call__(self, cmd, **kwargs):
        out = super().__call__(cmd, **kwargs)
        set_id = cmd[cmd.index("--set") + 1]
        path = Path(cmd[cmd.index("--record-dir") + 1]) / f"{set_id}.full.record.json"
        if set_id == "set-a" and path.is_file():
            path.write_text(self.damage(json.loads(path.read_text(encoding="utf-8"))), encoding="utf-8")
        return out


def attempt(tmp_path, codec, monkeypatch, n, damage):
    """One run in its own work folder: (exit code or None, manifest dict or None, problem or None)."""
    conv = Damaging(codec, damage)
    monkeypatch.setattr(pp.subprocess, "run", conv)
    a = _args(tmp_path, work=str(tmp_path / f"w{n}"))
    _dictionary(Path(a.dictionary_dir), codec)
    try:
        code = pp.run(a)
    except BaseException as exc:
        return None, None, f"{type(exc).__name__}: {str(exc)[:140]}"
    mpath = Path(a.work) / pp.MANIFEST_FILE
    if not mpath.is_file():
        return code, None, "no manifest was written"
    return code, json.loads(mpath.read_text(encoding="utf-8")), None


def keys_of(record):
    """(label, damage function) for every key of the record, to each wrong value and a deletion, and the same for every key of the first part."""
    for key in sorted(record):
        for value in (*VALUES, DELETE):
            def damage(rec, key=key, value=value):
                if value is DELETE:
                    rec.pop(key, None)
                else:
                    rec[key] = value
                return json.dumps(rec)
            yield f"{key} = {'<deleted>' if value is DELETE else repr(value)}", damage
    for key in sorted(record["parts"][0]):
        for value in (*VALUES, DELETE):
            def damage_part(rec, key=key, value=value):
                if value is DELETE:
                    rec["parts"][0].pop(key, None)
                else:
                    rec["parts"][0][key] = value
                return json.dumps(rec)
            yield f"parts[0].{key} = {'<deleted>' if value is DELETE else repr(value)}", damage_part


def test_a_record_in_any_damage_gives_an_exit_code_and_a_manifest_and_never_a_release(tmp_path, native_standin, monkeypatch):
    codec = native_standin[1]
    code, man, problem = attempt(tmp_path, codec, monkeypatch, "ok", lambda rec: json.dumps(rec))
    assert problem is None and code == 0 and man["result"] == "cut", (code, man, problem)
    first = json.loads(next((tmp_path / "wok" / "records").glob("set-a.full.record.json")).read_text(encoding="utf-8"))
    problems, refused, n = [], 0, 0
    for label, damage in keys_of(first):
        n += 1
        code, man, problem = attempt(tmp_path, codec, monkeypatch, n, damage)
        if problem:
            problems.append(f"{label}: {problem}")
        elif man["result"] == "cut" and code == 0:
            continue                                                         # a damage the pipeline accepts (an unused key): not reported here
        else:
            refused += 1
            assert code != 0 and man.get("release") in (None, {}) or man["result"] != "cut", (label, code, man["result"])
    assert not problems, f"{len(problems)} of {n} damages gave no clean refusal: " + " | ".join(problems[:10])
    assert n >= 100 and refused > n // 4, f"{n} damages, {refused} refused: the harness is not exercising the checks"


@pytest.mark.parametrize("raw", WHOLE)
def test_a_record_file_that_is_not_an_object_gives_an_exit_code_and_a_manifest(tmp_path, native_standin, monkeypatch, raw):
    code, man, problem = attempt(tmp_path, native_standin[1], monkeypatch, 0, lambda rec: raw)
    assert problem is None, problem
    assert code != 0 and man["result"] != "cut", (code, man["result"])


@pytest.mark.parametrize("where", ["record_part", "second_part"])
def test_a_part_file_name_the_file_system_cannot_hold_is_a_refusal_with_a_manifest(tmp_path, native_standin, monkeypatch, where):
    """Data A's review of #2382: a 4,096-character part name made `is_file` raise OSError out of `run`, with no manifest."""
    def damage(rec):
        rec["parts"][0 if where == "record_part" else -1]["name"] = "a" * 4096
        return json.dumps(rec)
    code, man, problem = attempt(tmp_path, native_standin[1], monkeypatch, 0, damage)
    assert problem is None, problem
    assert code != 0 and man["result"] != "cut", (code, man["result"])


# ---- Data A's re-review of #2382 at 3a630b1d: nested and unreadable records and notes, and a failure while hashing the new record, on a fresh conversion and on a resume ----

NESTED = "[" * 100000 + "]" * 100000                     # past what the JSON reader holds: RecursionError, not ValueError


def _after_converter(tmp_path, codec, monkeypatch, work, after):
    """`run` with the fake converter, whose record file for set-a is then handled by `after(path)`; returns (exit code, manifest) or fails the test on an exception."""
    class After(FakeConverter):
        def __call__(self, cmd, **kwargs):
            out = super().__call__(cmd, **kwargs)
            path = Path(cmd[cmd.index("--record-dir") + 1]) / f"{cmd[cmd.index('--set') + 1]}.full.record.json"
            if after is not None and cmd[cmd.index("--set") + 1] == "set-a" and path.is_file():
                after(path)
            return out
    monkeypatch.setattr(pp.subprocess, "run", After(codec))
    a = _args(tmp_path, work=str(work))
    _dictionary(Path(a.dictionary_dir), codec)
    code = pp.run(a)                                         # an exception here is the failure this file holds against
    return a, code, json.loads((Path(a.work) / pp.MANIFEST_FILE).read_text(encoding="utf-8"))


def _failed_set_a(code, man):
    entry = next(e for e in man["sets"] if e["set"] == "set-a")
    assert code != 0 and man["release"] is None and man["result"].startswith("not cut") and "set-a" in man["result"], (code, man["result"])
    assert entry["status"] == "failed" and entry["failed_at"] in ("record_check", "convert") and entry["detail"], entry


def _unreadable(path):
    import os
    os.chmod(path, 0)


@pytest.fixture
def restore_modes(tmp_path):
    import os
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("file modes do not stop root: an unreadable file cannot be made here")          # a CI container often runs as root (Team 10's note on #2382)
    yield
    import os
    for f in tmp_path.rglob("*"):
        try:
            os.chmod(f, 0o755 if f.is_dir() else 0o644)
        except OSError:
            pass


@pytest.mark.parametrize("how", ["nested", "unreadable"])
def test_a_fresh_conversion_whose_record_is_nested_or_unreadable_is_a_failed_set_with_a_manifest(tmp_path, native_standin, monkeypatch, restore_modes, how):
    after = (lambda path: path.write_text(NESTED, encoding="utf-8")) if how == "nested" else _unreadable
    _, code, man = _after_converter(tmp_path, native_standin[1], monkeypatch, tmp_path / "w", after)
    _failed_set_a(code, man)


def test_a_failure_while_hashing_the_new_record_is_a_failed_set_with_a_manifest(tmp_path, native_standin, monkeypatch):
    real = pp.ps.sha256_file
    def failing(path, *a, **k):
        if str(path).endswith("set-a.full.record.json"):
            raise OSError(5, "Input/output error")
        return real(path, *a, **k)
    monkeypatch.setattr(pp.ps, "sha256_file", failing)
    _, code, man = _after_converter(tmp_path, native_standin[1], monkeypatch, tmp_path / "w", None)
    _failed_set_a(code, man)
    assert "OSError" in next(e for e in man["sets"] if e["set"] == "set-a")["detail"]


@pytest.mark.parametrize("what", ["record nested", "record unreadable", "note nested", "note unreadable", "note not an object"])
def test_a_resume_over_a_record_or_note_that_is_nested_or_unreadable_gives_a_manifest_that_names_the_set(tmp_path, native_standin, monkeypatch, restore_modes, what):
    a, code, man = _after_converter(tmp_path, native_standin[1], monkeypatch, tmp_path / "w", None)
    assert code == 0 and man["result"] == "cut"                                    # the control: the same run, undamaged, is cut
    work = Path(a.work)
    record, note = pp.record_path(work, "set-a"), pp.limit_path(work, "set-a")
    {"record nested": lambda: record.write_text(NESTED, encoding="utf-8"), "record unreadable": lambda: _unreadable(record),
     "note nested": lambda: note.write_text(NESTED, encoding="utf-8"), "note unreadable": lambda: _unreadable(note),
     "note not an object": lambda: note.write_text("[1]", encoding="utf-8")}[what]()
    monkeypatch.setattr(pp.subprocess, "run", FakeConverter(native_standin[1]))
    code = pp.run(a)                                                              # a traceback here is the failure
    man = json.loads((work / pp.MANIFEST_FILE).read_text(encoding="utf-8"))
    entry = next(e for e in man["sets"] if e["set"] == "set-a")
    assert man["result"] in ("cut",) or man["result"].startswith("not cut"), man["result"]
    assert entry["status"] in ("converted", "failed"), entry                       # it is converted again or it is a named failure; it is never reused as it was, and never a traceback


# ---- Data A's re-review of #2382 at 8a8ce32d: a release manifest that is not a release, on a reuse of the cut ----

def _damage_release(rel):
    return {"non-object release": lambda r: [r], "null release": lambda r: None, "string release": lambda r: "x", "null shard list": lambda r: {**r, "shards": None},
            "shard list is an object": lambda r: {**r, "shards": {"a": 1}}, "non-object shard entry": lambda r: {**r, "shards": [7, *r["shards"]]},
            "shard entry without a text id": lambda r: {**r, "shards": [{**r["shards"][0], "shard_id": 3}]}, "null inputs": lambda r: {**r, "inputs": None},
            "non-object input": lambda r: {**r, "inputs": [None, *r["inputs"]]}, "missing shards": lambda r: {k: v for k, v in r.items() if k != "shards"}}[rel]


@pytest.mark.parametrize("what", ["non-object release", "null release", "string release", "null shard list", "shard list is an object", "non-object shard entry",
                                  "shard entry without a text id", "null inputs", "non-object input", "missing shards"])
def test_a_reused_cut_whose_release_manifest_is_not_a_release_is_a_refusal_with_a_manifest(tmp_path, native_standin, monkeypatch, what):
    """Data A's re-review of #2382: a non-object release, a null shard list and a non-object shard entry raised AttributeError or TypeError and no failure manifest was written."""
    a, code, man = _after_converter(tmp_path, native_standin[1], monkeypatch, tmp_path / "w", None)
    assert code == 0 and man["result"] == "cut"                                            # the control: the cut as the pipeline wrote it
    work = Path(a.work)
    release = work / "shards" / a.name / "release.manifest"
    damaged = json.dumps(_damage_release(what)(json.loads(release.read_text(encoding="utf-8"))))
    release.write_text(damaged, encoding="utf-8")
    monkeypatch.setattr(pp.subprocess, "run", FakeConverter(native_standin[1]))
    code = pp.run(a)                                                                      # a traceback here is the failure
    man = json.loads((work / pp.MANIFEST_FILE).read_text(encoding="utf-8"))
    assert code == 1 and man["release"] is None and man["result"].startswith("not cut"), (code, man["result"])
    assert release.read_text(encoding="utf-8") == damaged                                   # nothing was deleted or rewritten

