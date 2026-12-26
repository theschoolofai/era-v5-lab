"""verify_shards.py checks the summary entry of a part it passes with no shard, and a summary that is not well formed.

#2263 made verify_shards.py pass a folder with no shard when its summary lists every part as "empty" or "all_left_out". The
decision read only the statuses, so an "empty" entry that listed a shard missing on disk, or counted docs, passed; a parts
list or null counts stopped verify() with an AttributeError (Team 12's review of #2413). Every entry listed "empty" or
"all_left_out" must now be run_shards.py's no_shard_entry, a folder with no shard must count 0 shards and each status as
its parts have it, and a summary that is not well formed is a problem, not an exception. The auditors (#2413) check the
same contract.

The folders are made by the real run_shards.py (test_verify_shards.py's run): its one part is emptied by F2 (`empty`), or
its documents have no text, so the writer leaves each one out (`all_left_out`).

  python -I -m pytest teams/01-data-a/shards/tests/test_verify_shards_no_shard_summary.py
"""
import ast
import copy
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from test_verify_shards import BASE, SPEC, TABLE, rows, vs  # noqa: E402
from synthetic_run import baseline_spec_argv, make_run  # noqa: E402
import run_shards as rs  # noqa: E402

PART = "train/pk-a/part-00000.parquet"


def build(folder, part):
    """run_shards.py's folder for one part, through test_verify_shards.py's run: (run, out, table, summary)."""
    with pytest.MonkeyPatch.context() as mp:
        run = make_run(folder / "pipeline", mp, {("train", "pk-a/part-00000.parquet"): part},
                       f2_drop=[d["doc_id"] for d in part] if part[0]["text"] else ())
    table, out = folder / "pack_table.json", folder / "shards"
    table.write_text(json.dumps(TABLE), encoding="utf-8")
    assert rs.main(["--input", str(run / "final"), "--manifest", str(run / "pipeline_manifest.json"), "--tokenizer", str(BASE),
                    *baseline_spec_argv(BASE), "--any-tokenizer", "--pack-table", str(table), "--out", str(out)]) == 0
    assert not list(out.glob("pk-*.json"))
    return SimpleNamespace(run=run, out=out, table=table, summary=json.loads((out / "shards_summary.json").read_text(encoding="utf-8")))


@pytest.fixture(scope="module")
def emptied(tmp_path_factory):
    """One part that F2 empties: no shard, listed "empty". Built once; the tests change only copies of its summary."""
    m = build(tmp_path_factory.mktemp("emptied"), rows("pk-a", "e_"))
    assert m.summary["parts"][PART]["status"] == "empty"
    return m


@pytest.fixture(scope="module")
def left_out(tmp_path_factory):
    """One part whose documents have no text: the writer leaves each one out as empty, writes no shard and lists the part as
    "all_left_out", with its rows read and the doc_ids in left_out_docs. Built once, as emptied."""
    part = [dict(d, text="") for d in rows("pk-a", "l_")]
    m = build(tmp_path_factory.mktemp("left_out"), part)
    e = m.summary["parts"][PART]
    assert e["status"] == "all_left_out" and e["rows_in_part"] == len(part)
    return m


def check(made, summary):
    return vs.verify(made.out, made.run / "pipeline_manifest.json", BASE, made.table, summary, spec=SPEC)[0]


def test_the_lists_are_the_writers():
    """verify_shards.py does not import the writer: its LEFT_OUT must be shard_writer.py's, and its STATUSES run_shards.count()'s."""
    lit = lambda path, name: [ast.literal_eval(n.value) for n in ast.parse(path.read_text(encoding="utf-8")).body  # noqa: E731
                              if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name) and t.id == name]
    assert lit(HERE.parent / "shard_writer.py", "LEFT_OUT") == [vs.LEFT_OUT] and sorted(vs.LISTED_AS) == sorted(vs.LEFT_OUT)
    assert set(rs.count({"parts": {}})) == set(vs.STATUSES) | {"truncated", "shards"}


@pytest.mark.parametrize("made", ["emptied", "left_out"])
def test_the_writers_own_folders_still_pass(request, made):
    m = request.getfixturevalue(made)
    assert check(m, m.summary) == []


def entry(m, change):
    s = copy.deepcopy(m.summary)
    change(s["parts"][PART])
    return s


def counts(m, **kw):
    s = copy.deepcopy(m.summary)
    s["counts"].update(kw)
    return s


SHARD = {"shard_id": "pk-a-train-000000", "docs": 2, "tokens": 9, "first_row": 0, "rows_read": 2}
EMPTY_REFUSED = {   # on the emptied folder: the change, and the words of the problem
    "a shard listed that is not on disk": (lambda m: entry(m, lambda e: e.update(shards=[SHARD])), "shards [{"),
    "docs above 0": (lambda m: entry(m, lambda e: e.update(docs=3)), "docs 3, not 0"),
    "tokens above 0": (lambda m: entry(m, lambda e: e.update(tokens=9)), "tokens 9, not 0"),
    "docs false, a bool": (lambda m: entry(m, lambda e: e.update(docs=False)), "docs False, not 0"),
    "a truncated part": (lambda m: entry(m, lambda e: e.update(truncated=True)), "truncated True, not false"),
    "rows_read is not rows_in_part": (lambda m: entry(m, lambda e: e.update(rows_read=1)), "not one whole number"),
    "empty with rows": (lambda m: entry(m, lambda e: e.update(rows_read=3, rows_in_part=3)), "empty with 3 row(s)"),
    "a doc listed in an empty part": (lambda m: entry(m, lambda e: (e["left_out_docs"]["empty"].append("e_0"),
                                                                    e["left_out"].__setitem__("empty", 1))), "1 doc(s) left out"),
    "no left_out_docs": (lambda m: entry(m, lambda e: e.pop("left_out_docs")), "left_out_docs None"),
    "a shard counted": (lambda m: counts(m, shards=1), "counts shards 1, not 0"),
    "a truncated part counted": (lambda m: counts(m, truncated=1), "counts truncated 1, not 0"),
    "empty counted as true": (lambda m: counts(m, empty=True), "counts empty True"),
    "empty counted as 1.0": (lambda m: counts(m, empty=1.0), "counts empty 1.0"),
    "a written part counted": (lambda m: counts(m, written=1), "counts written 1"),
}


@pytest.mark.parametrize("case", EMPTY_REFUSED)
def test_an_empty_part_that_is_not_no_shard_entrys_is_a_problem(emptied, case):
    change, words = EMPTY_REFUSED[case]
    problems = check(emptied, change(emptied))
    assert any(words in p for p in problems), problems


def move(e, reason, item=None):
    """One doc the writer left out as empty moved to another reason (as item, made from its doc_id), counts kept in step."""
    doc_id = e["left_out_docs"]["empty"].pop()
    e["left_out"]["empty"] -= 1
    if reason == "not_in_slice":
        e["left_out"]["not_in_slice"] = e["left_out"].get("not_in_slice", 0) + 1
        return
    e["left_out_docs"][reason].append(item(doc_id) if item else doc_id)
    e["left_out"][reason] += 1


LEFT_OUT_REFUSED = {   # on the all_left_out folder
    "all_left_out with no rows": (lambda e: e.update(rows_read=0, rows_in_part=0), "all_left_out with 0 row(s)"),
    "left_out_docs a list": (lambda e: e.update(left_out_docs=[]), "left_out_docs []"),
    "left_out_docs without a reason": (lambda e: e["left_out_docs"].pop("secret"), "not a list for each of"),
    "an empty doc_id": (lambda e: e["left_out_docs"]["empty"].__setitem__(0, ""), "holds a doc_id that is empty"),
    "a doc_id that is a number": (lambda e: e["left_out_docs"]["empty"].__setitem__(0, 7), "holds a value of type int"),
    "an oversize doc as a bare doc_id": (lambda e: move(e, "oversize"), "left_out_docs.oversize holds a value of type str"),
    "left_out without a reason": (lambda e: e["left_out"].pop("secret"), "not a count for each of"),
    "a count above its list": (lambda e: e["left_out"].__setitem__("empty", e["left_out"]["empty"] + 1), "left_out.empty"),
    "a count that is true": (lambda e: (move(e, "secret"), e["left_out"].__setitem__("secret", True)), "left_out.secret True"),
    "not_in_slice a float": (lambda e: e["left_out"].update(not_in_slice=0.0), "left_out.not_in_slice 0.0"),
    "a row not accounted for": (lambda e: (e["left_out_docs"]["empty"].pop(), e["left_out"].__setitem__("empty", e["left_out"]["empty"] - 1)),
                                "not the part's"),
}


@pytest.mark.parametrize("case", LEFT_OUT_REFUSED)
def test_an_all_left_out_part_that_is_not_no_shard_entrys_is_a_problem(left_out, case):
    change, words = LEFT_OUT_REFUSED[case]
    problems = check(left_out, entry(left_out, change))
    assert any(words in p for p in problems), problems


LEFT_OUT_PASSES = {   # what the writer can write for an all_left_out part
    "a sliced part": lambda e: move(e, "not_in_slice"),
    "a secret doc": lambda e: move(e, "secret"),
    "an oversize doc, by tokens": lambda e: move(e, "oversize", lambda d: {"doc_id": d, "n_tokens": 9}),
    "a special doc": lambda e: move(e, "special", lambda d: {"doc_id": d, "ids": [3]}),
}


@pytest.mark.parametrize("case", LEFT_OUT_PASSES)
def test_an_all_left_out_part_the_writer_can_write_passes(left_out, case):
    assert check(left_out, entry(left_out, LEFT_OUT_PASSES[case])) == []


MALFORMED = {   # each is a problem, never an exception
    "parts a list": lambda s: s.update(parts=[]),
    "counts null": lambda s: s.update(counts=None),
    "settings a list": lambda s: s.update(settings=[]),
    "an entry null": lambda s: s["parts"].__setitem__(PART, None),
    "shards null": lambda s: s["parts"][PART].update(shards=None),
    "a shard entry with no shard_id": lambda s: s["parts"][PART].update(shards=[{}]),
}


@pytest.mark.parametrize("case", MALFORMED)
def test_a_malformed_summary_is_a_problem_not_an_exception(emptied, case):
    s = copy.deepcopy(emptied.summary)
    MALFORMED[case](s)
    problems = check(emptied, s)
    assert problems and "no shard manifest" in " ".join(problems)   # checked as a folder with no summary


@pytest.mark.parametrize("summary", ["[]", '"x"'], ids=["a list", "a string"])
def test_the_command_line_names_a_summary_that_is_not_an_object(emptied, summary, tmp_path, monkeypatch, capsys):
    out = tmp_path / "shards"
    shutil.copytree(emptied.out, out)   # the module's folder stays as the writer left it
    (out / "shards_summary.json").write_text(summary, encoding="utf-8")
    argv = ["verify_shards.py", "--out", str(out), "--manifest", str(emptied.run / "pipeline_manifest.json"),
            "--tokenizer", str(BASE), *baseline_spec_argv(BASE), "--pack-table", str(emptied.table)]
    monkeypatch.setattr(sys, "argv", argv)
    assert vs.main() == 1
    assert "the summary is" in capsys.readouterr().err
