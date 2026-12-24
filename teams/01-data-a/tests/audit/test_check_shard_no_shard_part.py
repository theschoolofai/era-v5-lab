"""The shard auditors pass a part folder with no shard, the case #2263 fixed in verify_shards.py.

run_shards.py writes no shard for a part with no rows (`empty`) or whose rows the writer all left out (`all_left_out`),
and counts it done. The finish checks one sampled part per pack, fixed before the stream (the first part by id), so a
sampled part that the cleaner or F2 emptied has a complete folder with no shard in it. verify_shards.py passes it (#2263);
check_shard.py and check_dictionary_shard.py stopped on it with "no shard manifest". The folder here is made by the real
run_shards.py on a streamed part (test_streaming_provenance.py's helpers), as in #2263's tests: F2 empties it (`empty`), or
its documents encode to no tokens, so the writer leaves every one out (`all_left_out`).

The summary must be the one run_shards.py writes for such parts (no_shard_entry: no shard, 0 docs and tokens, not truncated,
rows_read = rows_in_part, 0 rows for `empty` and some for `all_left_out`; counts with 0 shards and 0 truncated). A summary that
contradicts that, or is not well formed, is refused with the reason, never an exception. The decision and the map checks read
the summary once (Data A lead on #2413). Its left_out_docs and left_out are no_shard_entry's too: the doc_ids per reason and
their counts, which with not_in_slice (a sliced part's docs outside the slice) make up every row. A count in the summary is a
whole number: true and 1.0 fail the map's counts check (Data A lead, second review).

  python -I -m pytest teams/01-data-a/tests/audit/test_check_shard_no_shard_part.py
"""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

TEAM = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TEAM / "shards/tests"))
from test_streaming_provenance import cfg, dictionary, rows, run, shards, stream_part, table  # noqa: E402,F401  (fixtures)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cds = _load("check_dictionary_shard", TEAM / "audit/check_dictionary_shard.py")
cs = cds.cs
AUDITORS = {"check_shard": cs.main, "check_dictionary_shard": cds.main}
PART = "train/pk-a/part-00000.parquet"
SHARD_FILES = (".bin", ".idx.npy", ".docs.parquet", ".quality_report.json")  # what shard_writer.py writes beside each manifest


@pytest.fixture
def emptied(tmp_path, cfg, table, dictionary):
    """run_shards.py's folder for one streamed part that F2 empties: the summary lists it as empty, and no shard is written."""
    work = tmp_path / "work"
    docs = rows("pk-a", "a")
    stream_part(work, cfg, "train", "pk-a/part-00000.parquet", docs, f2_drop=tuple(d["doc_id"] for d in docs))
    out = tmp_path / "02-shards"
    assert shards(work, cfg, table, out, dictionary) == 0
    summary = json.loads((out / cs.SUMMARY).read_text(encoding="utf-8"))
    assert summary["parts"][PART]["status"] == "empty" and summary["counts"]["shards"] == 0
    assert not any(p.name.endswith(SHARD_FILES) for p in out.iterdir())
    return out


@pytest.fixture
def left_out(tmp_path, cfg, table, dictionary):
    """run_shards.py's folder for one streamed part whose documents all encode to no tokens: the writer leaves each one out
    (`empty`), so the summary lists the part as all_left_out, with its rows read, and no shard is written."""
    work = tmp_path / "work"
    docs = [dict(d, text="") for d in rows("pk-a", "a")]
    stream_part(work, cfg, "train", "pk-a/part-00000.parquet", docs)
    out = tmp_path / "02-shards"
    assert shards(work, cfg, table, out, dictionary) == 0
    e = json.loads((out / cs.SUMMARY).read_text(encoding="utf-8"))["parts"][PART]
    assert e["status"] == "all_left_out" and e["rows_read"] == e["rows_in_part"] == len(docs) and e["shards"] == []
    assert not any(p.name.endswith(SHARD_FILES) for p in out.iterdir())
    return out


KEEP = object()


def edit(folder, entry=None, counts=KEEP, replace=None):
    """Change the part's entry, the counts (None too), or (replace) the whole summary file's text."""
    p = folder / cs.SUMMARY
    if replace is not None:
        p.write_text(replace, encoding="utf-8")
        return
    s = json.loads(p.read_text(encoding="utf-8"))
    s["parts"][PART].update(entry or {})
    if counts is not KEEP:
        s["counts"] = counts if not isinstance(counts, dict) else dict(s["counts"], **counts)
    p.write_text(json.dumps(s), encoding="utf-8")


def edit_summary(folder, status):
    p = folder / cs.SUMMARY
    s = json.loads(p.read_text(encoding="utf-8"))
    old = s["parts"][PART]["status"]
    s["parts"][PART]["status"] = status
    s["counts"][old] -= 1
    s["counts"][status] = s["counts"].get(status, 0) + 1
    p.write_text(json.dumps(s), encoding="utf-8")


@pytest.mark.parametrize("auditor", AUDITORS)
@pytest.mark.parametrize("made", ["emptied", "left_out"])
def test_a_folder_whose_parts_have_no_shard_passes(request, made, auditor, capsys):
    folder = request.getfixturevalue(made)
    assert AUDITORS[auditor]([str(folder)]) == 0
    out = capsys.readouterr().out
    assert "no shard manifest" not in out and "no shard in" in out
    assert "0 FAIL" in out and "0 shard(s)" in out   # the map checks still run on the summary


@pytest.mark.parametrize("auditor", AUDITORS)
def test_the_json_names_no_shard_and_the_map_checks(emptied, auditor, tmp_path):
    j = tmp_path / "audit.json"
    assert AUDITORS[auditor]([str(emptied), "--json", str(j)]) == 0
    result = json.loads(j.read_text(encoding="utf-8"))
    assert result["shards"] == {} and result["map"]["counts"]["FAIL"] == 0 and result["counts"]["FAIL"] == 0


def no_summary(folder):
    (folder / cs.SUMMARY).unlink()


def no_parts(folder):
    p = folder / cs.SUMMARY
    s = json.loads(p.read_text(encoding="utf-8"))
    s["parts"] = {}
    p.write_text(json.dumps(s), encoding="utf-8")


def another_json(folder):
    (folder / "notes.json").write_text("{}", encoding="utf-8")


@pytest.mark.parametrize("auditor", AUDITORS)
@pytest.mark.parametrize("change", [no_summary, no_parts, another_json,
                                    lambda f: edit_summary(f, "written"), lambda f: edit_summary(f, "failed"),
                                    *[(lambda s: lambda f: (f / f"pk-a-train-000000{s}").write_bytes(b"x"))(s) for s in SHARD_FILES]],
                         ids=["no summary", "no parts", "another json", "a part written", "a part failed",
                              *[f"a stray {s}" for s in SHARD_FILES]])
def test_a_folder_with_no_shard_manifest_is_still_refused_otherwise(emptied, auditor, change, capsys):
    change(emptied)
    assert AUDITORS[auditor]([str(emptied)]) == 1
    assert "no shard manifest" in capsys.readouterr().out


@pytest.mark.parametrize("auditor", AUDITORS)
def test_a_folder_that_does_not_exist_is_refused(tmp_path, auditor, capsys):
    assert AUDITORS[auditor]([str(tmp_path / "missing")]) == 1
    assert "no shard manifest" in capsys.readouterr().out


def test_the_auditor_lists_the_same_statuses_and_files_as_verify_shards():
    """check_shard.py imports nothing from shards/, so its two lists are its own: they must be verify_shards.py's (#2263)."""
    import ast
    tree = ast.parse((TEAM / "shards/verify_shards.py").read_text(encoding="utf-8"))
    lits = {t.id: ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) for t in n.targets
            if isinstance(t, ast.Name) and t.id in ("NO_SHARD", "SHARD_FILES")}
    assert lits == {"NO_SHARD": cs.NO_SHARD, "SHARD_FILES": cs.SHARD_FILES} and cs.SHARD_FILES == SHARD_FILES


# --- a no-shard summary that contradicts run_shards.py's no_shard_entry is refused, with the reason (Data A lead on #2413)

CONTRADICTIONS = {
    "a shard in the part's list": dict(entry={"shards": [{"shard_id": "pk-a-train-000000", "docs": 1, "tokens": 5,
                                                          "first_row": 0, "rows_read": 1}]}),
    "docs above 0": dict(entry={"docs": 1}),
    "tokens above 0": dict(entry={"tokens": 5}),
    "a truncated part": dict(entry={"truncated": True}),
    "rows_read is not rows_in_part": dict(entry={"rows_read": 1}),
    "empty with rows": dict(entry={"rows_read": 3, "rows_in_part": 3}),
    "written, with rows and no shard": dict(entry={"status": "written", "rows_read": 3, "rows_in_part": 3}),
    "a shard count above 0": dict(counts={"shards": 1}),
    "a truncated count above 0": dict(counts={"truncated": 1}),
}


@pytest.mark.parametrize("auditor", AUDITORS)
@pytest.mark.parametrize("case", CONTRADICTIONS)
def test_a_no_shard_summary_that_contradicts_no_shard_entry_is_refused(emptied, auditor, case, capsys):
    edit(emptied, **CONTRADICTIONS[case])
    assert AUDITORS[auditor]([str(emptied)]) == 1
    out = capsys.readouterr().out
    assert "no shard manifest" in out and "0 shard(s)" not in out


@pytest.mark.parametrize("auditor", AUDITORS)
def test_all_left_out_with_no_rows_is_refused(left_out, auditor, capsys):
    edit(left_out, entry={"rows_read": 0, "rows_in_part": 0})
    assert AUDITORS[auditor]([str(left_out)]) == 1
    assert "no shard manifest" in capsys.readouterr().out


MALFORMED = {
    "counts null": dict(counts=None),
    "counts a list": dict(counts=[0]),
    "the part's entry null": dict(replace=None),   # set below: parts[PART] = null
    "shards null": dict(entry={"shards": None}),
    "docs a string": dict(entry={"docs": "0"}),
    "docs false, a bool": dict(entry={"docs": False}),
    "the summary a list": dict(replace="[]"),
    "the summary not JSON": dict(replace="{"),
}


@pytest.mark.parametrize("auditor", AUDITORS)
@pytest.mark.parametrize("case", MALFORMED)
def test_a_malformed_no_shard_summary_is_a_refusal_not_an_exception(emptied, auditor, case, capsys):
    if case == "the part's entry null":
        s = json.loads((emptied / cs.SUMMARY).read_text(encoding="utf-8"))
        s["parts"][PART] = None
        edit(emptied, replace=json.dumps(s))
    else:
        edit(emptied, **MALFORMED[case])
    assert AUDITORS[auditor]([str(emptied)]) == 1      # no AttributeError, TypeError or ValueError escapes
    assert "no shard manifest" in capsys.readouterr().out


@pytest.mark.parametrize("auditor", AUDITORS)
def test_the_decision_and_the_map_checks_read_the_summary_once(emptied, auditor, monkeypatch):
    """One snapshot: a summary changed between the no-shard decision and the map checks cannot pass on the old one."""
    reads, real = [], Path.read_text

    def counted(self, *a, **k):
        if self.name == cs.SUMMARY:
            reads.append(self)
        return real(self, *a, **k)
    monkeypatch.setattr(Path, "read_text", counted)
    assert AUDITORS[auditor]([str(emptied)]) == 0
    assert len(reads) == 1


def test_the_auditor_lists_the_same_left_out_reasons_as_shard_writer():
    """check_shard.py's LEFT_OUT is its own copy (it imports nothing from shards/): it must be shard_writer.py's."""
    import ast
    tree = ast.parse((TEAM / "shards/shard_writer.py").read_text(encoding="utf-8"))
    lits = [ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) for t in n.targets
            if isinstance(t, ast.Name) and t.id == "LEFT_OUT"]
    assert lits == [cs.LEFT_OUT] and sorted(cs.LISTED_AS) == sorted(cs.LEFT_OUT)


# --- counts are whole numbers, and left_out and left_out_docs are no_shard_entry's (Data A lead, second review of #2413)

@pytest.mark.parametrize("auditor", AUDITORS)
@pytest.mark.parametrize("made,counts", [("emptied", {"empty": True}), ("emptied", {"empty": 1.0}), ("emptied", {"written": False}),
                                         ("emptied", {"failed": 0.0}), ("left_out", {"all_left_out": True}),
                                         ("left_out", {"all_left_out": 1.0})],
                         ids=["empty true", "empty 1.0", "written false", "failed 0.0", "all_left_out true", "all_left_out 1.0"])
def test_a_count_that_is_true_or_a_float_fails_the_counts_check(request, made, counts, auditor, capsys):
    folder = request.getfixturevalue(made)
    edit(folder, counts=counts)
    assert AUDITORS[auditor]([str(folder)]) == 1
    fails = [line for line in capsys.readouterr().out.splitlines() if line.startswith("FAIL")]
    assert len(fails) == 1 and "run: summary counts = its parts" in fails[0]


@pytest.mark.parametrize("value,status", [(1, "PASS"), (True, "FAIL"), (1.0, "FAIL"), (-1, "FAIL")])
def test_the_counts_check_of_a_written_run_takes_only_whole_numbers(tmp_path, value, status):
    """The same check in the map checks of a run with shards (run_map_checks), not only of a folder with none."""
    shard = {"shard_id": "pk-a-train-000000", "docs": 1, "tokens": 2, "first_row": 0, "rows_read": 1}   # listed, not in the folder
    parts = {PART: {"status": "written", "shards": [shard], "docs": 1, "tokens": 2, "rows_read": 1, "rows_in_part": 1, "truncated": False}}
    counts = {"written": value, "empty": 0, "all_left_out": 0, "failed": 0, "skipped": 0, "not_sharded": 0}
    rows = cs.run_map_checks(tmp_path, {"parts": parts, "counts": counts})
    assert [r["status"] for r in rows if r["check"] == "run: summary counts = its parts"] == [status]


def change_entry(folder, fn):
    p = folder / cs.SUMMARY
    s = json.loads(p.read_text(encoding="utf-8"))
    fn(s["parts"][PART])
    p.write_text(json.dumps(s), encoding="utf-8")


def move(e, reason, item=None):
    """Move one doc the writer left out as empty to another reason (as item, made from its doc_id), counts kept in step."""
    doc_id = e["left_out_docs"]["empty"].pop()
    e["left_out"]["empty"] -= 1
    if reason == "not_in_slice":
        e["left_out"]["not_in_slice"] = e["left_out"].get("not_in_slice", 0) + 1
        return
    e["left_out_docs"][reason].append(item(doc_id) if item else doc_id)
    e["left_out"][reason] += 1


LEFT_OUT_REFUSED = {   # on the all_left_out folder: the change, and the words of the reason
    "no left_out_docs": (lambda e: e.pop("left_out_docs"), "left_out_docs None"),
    "left_out_docs a list": (lambda e: e.update(left_out_docs=[]), "left_out_docs []"),
    "left_out_docs without a reason": (lambda e: e["left_out_docs"].pop("secret"), "not a list for each of"),
    "left_out_docs with another reason": (lambda e: e["left_out_docs"].update(other=[]), "not a list for each of"),
    "a reason that is not a list": (lambda e: e["left_out_docs"].update(secret="x"), "left_out_docs.secret 'x', not a list"),
    "an empty doc_id": (lambda e: e["left_out_docs"]["empty"].__setitem__(0, ""), "left_out_docs.empty holds a doc_id that is empty"),
    "a doc_id that is a number": (lambda e: e["left_out_docs"]["empty"].__setitem__(0, 7), "left_out_docs.empty holds a value of type int, not a doc_id"),
    "an empty doc as an object": (lambda e: e["left_out_docs"]["empty"].__setitem__(0, {"doc_id": "a0"}), "holds a value of type dict, not a doc_id"),
    "an oversize doc as a bare doc_id": (lambda e: move(e, "oversize"), "left_out_docs.oversize holds a value of type str, not an object with its doc_id"),
    "a special doc with no doc_id": (lambda e: move(e, "special", lambda d: {"ids": [3]}), "left_out_docs.special holds a doc_id of type NoneType"),
    "no left_out": (lambda e: e.pop("left_out"), "left_out None"),
    "left_out a list": (lambda e: e.update(left_out=[]), "left_out [], not a count"),
    "left_out without a reason": (lambda e: e["left_out"].pop("secret"), "not a count for each of"),
    "left_out with another reason": (lambda e: e["left_out"].update(other=0), "not a count for each of"),
    "a count above its list": (lambda e: e["left_out"].__setitem__("empty", e["left_out"]["empty"] + 1), "left_out.empty"),
    "a count that is a float": (lambda e: e["left_out"].__setitem__("empty", float(e["left_out"]["empty"])), "left_out.empty"),
    "a count that is true": (lambda e: (move(e, "secret"), e["left_out"].__setitem__("secret", True)), "left_out.secret True"),
    "not_in_slice below 0": (lambda e: e["left_out"].update(not_in_slice=-1), "left_out.not_in_slice -1"),
    "not_in_slice a float": (lambda e: e["left_out"].update(not_in_slice=0.0), "left_out.not_in_slice 0.0"),
    "a row not accounted for": (lambda e: (e["left_out_docs"]["empty"].pop(), e["left_out"].__setitem__("empty", e["left_out"]["empty"] - 1)),
                                "not the part's"),
    "a row too many, not in the slice": (lambda e: e["left_out"].update(not_in_slice=1), "1 not in the slice, not the part's"),
}


@pytest.mark.parametrize("auditor", AUDITORS)
@pytest.mark.parametrize("case", LEFT_OUT_REFUSED)
def test_left_out_lists_and_counts_that_are_not_no_shard_entrys_are_refused(left_out, auditor, case, capsys):
    change, words = LEFT_OUT_REFUSED[case]
    change_entry(left_out, change)
    assert AUDITORS[auditor]([str(left_out)]) == 1
    out = capsys.readouterr().out
    assert "no shard manifest" in out and words in out and "0 shard(s)" not in out


LEFT_OUT_PASSES = {   # what the writer can write for an all_left_out part, other than the test's own
    "a sliced part": lambda e: move(e, "not_in_slice"),
    "not_in_slice 0": lambda e: e["left_out"].update(not_in_slice=0),
    "a secret doc": lambda e: move(e, "secret"),
    "a roundtrip doc": lambda e: move(e, "roundtrip"),
    "an oversize doc, by tokens": lambda e: move(e, "oversize", lambda d: {"doc_id": d, "n_tokens": 9}),
    "an oversize doc, by bytes": lambda e: move(e, "oversize", lambda d: {"doc_id": d, "n_bytes": 99}),
    "a special doc": lambda e: move(e, "special", lambda d: {"doc_id": d, "ids": [3]}),
}


@pytest.mark.parametrize("auditor", AUDITORS)
@pytest.mark.parametrize("case", LEFT_OUT_PASSES)
def test_left_out_lists_and_counts_the_writer_can_write_pass(left_out, auditor, case, capsys):
    change_entry(left_out, LEFT_OUT_PASSES[case])
    assert AUDITORS[auditor]([str(left_out)]) == 0
    assert "0 FAIL" in capsys.readouterr().out


@pytest.mark.parametrize("auditor", AUDITORS)
@pytest.mark.parametrize("change,words", [
    (lambda e: (e["left_out_docs"]["empty"].append("a0"), e["left_out"].__setitem__("empty", 1)), "1 doc(s) left out and 0 not in the slice"),
    (lambda e: e["left_out"].update(not_in_slice=2), "2 not in the slice, not the part's 0 row(s)")],
    ids=["an empty part that lists a doc", "an empty part with docs outside the slice"])
def test_an_empty_part_that_left_docs_out_is_refused(emptied, auditor, change, words, capsys):
    change_entry(emptied, change)
    assert AUDITORS[auditor]([str(emptied)]) == 1
    out = capsys.readouterr().out
    assert "no shard manifest" in out and words in out
