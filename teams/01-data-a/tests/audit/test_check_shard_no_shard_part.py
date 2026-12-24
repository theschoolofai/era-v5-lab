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
the summary once (Data A lead on #2413).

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

