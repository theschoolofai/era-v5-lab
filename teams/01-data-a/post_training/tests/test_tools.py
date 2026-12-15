"""Tests for the #914 tools' pure parts: sft_overlap_ids.overlap, oasst2_profile's paths, f2_evidence's parsers,
xlam_profile's row parsing, projection text and stats."""
import importlib.util
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"


def load(name):
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


OV, OA, FE, V3 = load("sft_overlap_ids"), load("oasst2_profile"), load("f2_evidence"), load("v3_check")
XL = load("xlam_profile")


def test_overlap_matches_pool_rows_through_their_source_key_sorted():
    pool = [{"doc_id": "omr_rl:9", "answer_type": "number"}, {"doc_id": "omr_rl:2", "answer_type": "symbolic"},
            {"doc_id": "omr_rl:5", "answer_type": "number"}]
    keys = {"omr_rl:9": "k9", "omr_rl:2": "k2", "omr_rl:5": "k5"}
    assert OV.overlap(pool, keys, {"k2", "k9", "other"}) == [("omr_rl:2", "symbolic"), ("omr_rl:9", "number")]


def msg(mid, parent, role, rank=None, tree="t", deleted=False, review=True, date="2023-01-01"):
    return {"message_id": mid, "parent_id": parent, "message_tree_id": tree, "role": role, "lang": "en",
            "text": mid, "deleted": deleted, "review_result": review, "rank": rank, "synthetic": False,
            "model_name": None, "created_date": date}


def test_top_path_takes_the_lowest_rank_unranked_last():
    msgs = [msg("r", None, "prompter"), msg("a1", "r", "assistant", rank=1), msg("a0", "r", "assistant", rank=0),
            msg("ax", "r", "assistant", rank=None), msg("p", "a0", "prompter")]
    convs, c = OA.conversations(msgs)
    assert [m["message_id"] for m in convs[0][1]] == ["r", "a0"]  # cut after the last assistant turn
    assert c["top_paths_ending_on_assistant"] == 0 and c["root_to_leaf_paths"] == 3


def test_paths_without_an_assistant_turn_after_the_root_are_not_usable():
    convs, c = OA.conversations([msg("r", None, "prompter"), msg("r2", None, "prompter", tree="u")])
    assert convs == [] and c["top_paths_not_usable"] == 2


def test_deleted_and_unreviewed_messages_are_dropped_and_counted():
    msgs = [msg("r", None, "prompter"), msg("a", "r", "assistant", rank=0, deleted=True),
            msg("b", "r", "assistant", rank=1, review=None), msg("c", "r", "assistant", rank=2)]
    convs, c = OA.conversations(msgs)
    assert [m["message_id"] for m in convs[0][1]] == ["r", "c"]
    assert c["dropped_deleted"] == 1 and c["dropped_review_none"] == 1 and c["messages_kept"] == 2


def test_trim_to_last_assistant():
    p = [msg("r", None, "prompter"), msg("a", "r", "assistant"), msg("q", "a", "prompter")]
    assert [m["message_id"] for m in OA.trim_to_last_assistant(p)] == ["r", "a"]
    assert OA.trim_to_last_assistant(p[:1]) == []


F2_ERR = ("fingerprints v2 set_sha256 " + "2826a3b883210c653979103c09ce1c79e40fc4f7034b54027f2836482370d22a"
          + " (full set)\ndocs 10 flagged 1 (10.00%) by benchmark {'milu': 1}\n")


def test_parse_f2_keeps_doc_ids_and_item_ids_only():
    out = '{"doc_id": "d1", "flagged": true, "n_items": 1, "hits": [{"item": "milu:test:1", "grams": 3}]}\n'
    r = FE.parse_f2(F2_ERR, out)
    assert (r["docs"], r["flagged"], r["scope"], r["by_benchmark"]) == (10, 1, "full set", {"milu": 1})
    assert r["flagged_docs"] == [{"doc_id": "d1", "item_ids": ["milu:test:1"]}]


def test_parse_canary_and_a_missing_summary_line_stops():
    r = FE.parse_canary("canaries 4 from a, b\ndocs 10 with_canary 0 hits 0\n", "")
    assert (r["canaries"], r["docs"], r["hits"], r["canary_sources"]) == (4, 10, 0, ["a", "b"])
    with pytest.raises(SystemExit):
        FE.parse_f2("no summary here", "")


def test_run_refuses_an_unexpected_exit_code():
    import sys
    with pytest.raises(SystemExit) as e:
        FE.run([sys.executable, "-c", "import sys; sys.exit(1)"])
    assert e.value.code == 2
    assert FE.run([sys.executable, "-c", "import sys; sys.exit(1)"], ok=(0, 1)).returncode == 1


@pytest.mark.parametrize("module", [OA, XL], ids=["oasst2", "xlam"])
def test_profiles_pass_the_historical_v2_set_to_both_checkers(module):
    f2_cmd, canary_cmd = module.checker_commands(Path("projection.parquet"))
    expected = str(module.REPO / "teams" / "09-evaluation" / "fingerprints" / "v2")
    assert "--fingerprints" in f2_cmd and f2_cmd[f2_cmd.index("--fingerprints") + 1] == expected
    assert "--fingerprints" in canary_cmd and canary_cmd[canary_cmd.index("--fingerprints") + 1] == expected


V3_ERR = "fingerprints v3 set_sha256 " + "db85c9a070ced3efe6ef9d798ca32be3133671de516083c2adef0d6106b89150" + \
    " (full set)\ndocs 3 flagged 1 (33.33%) by benchmark {'math': 1}\n"


def test_v3_parse_keeps_ids_only_and_counts_docs_per_benchmark():
    out = '{"doc_id": "d2", "flagged": true, "n_items": 2, "hits": [{"item": "math:test:7"}, {"item": "math:test:9"}]}\n'
    r = V3.parse(V3_ERR, out)
    assert (r["version"], r["scope"], r["docs"], r["flagged"]) == ("v3", "full set", 3, 1)
    assert r["flagged_docs"] == [{"doc_id": "d2", "item_ids": ["math:test:7", "math:test:9"]}]
    assert r["docs_per_benchmark"] == {"math": 1}


def test_v3_parse_refuses_a_count_mismatch_or_a_missing_summary():
    with pytest.raises(SystemExit, match="flagged lines"):
        V3.parse(V3_ERR, "")
    with pytest.raises(SystemExit, match="summary"):
        V3.parse("nothing", "")


def v3res(**kw):
    return {"version": "v3", "set_sha256": V3.V3_SET_SHA256, "scope": "full set", "docs": 3, **kw}


def test_v3_check_result_accepts_the_pinned_full_set_on_every_doc():
    assert V3.check_result(v3res(), 3) is None


def test_v3_check_result_refuses_another_fingerprint_set():
    old = "3f14c40a1505b1337a49bf4b4abe1e68ea4054bc43896f920931b6ce57e8da4b"  # v3 before #909 merged
    with pytest.raises(SystemExit, match=f"set_sha256 {old} is not the pinned"):
        V3.check_result(v3res(set_sha256=old), 3)


def test_v3_check_result_refuses_a_partial_set():
    with pytest.raises(SystemExit, match="scope is 'benchmarks: math', not the full set"):
        V3.check_result(v3res(scope="benchmarks: math"), 3)


def test_v3_check_result_refuses_incomplete_document_coverage():
    with pytest.raises(SystemExit, match="checked 2 of 3 docs"):
        V3.check_result(v3res(docs=2), 3)


def test_v3_main_resolves_relative_paths_before_running_the_checker_in_export(tmp_path, monkeypatch):
    import subprocess
    import pyarrow as pa
    import pyarrow.parquet as pq
    export = tmp_path / "export"
    tool = export / "teams" / "09-evaluation" / "decontam" / "decontam_check.py"
    tool.parent.mkdir(parents=True)
    tool.write_text("# stand-in\n")
    pq.write_table(pa.table({"doc_id": ["d1", "d2", "d3"], "text": ["a", "b", "c"]}), tmp_path / "proj.parquet")
    seen = {}

    def fake_run(cmd, cwd, **kw):
        seen["cmd"], seen["cwd"] = cmd, cwd
        out = '{"doc_id": "d2", "flagged": true, "n_items": 1, "hits": [{"item": "math:test:7"}]}\n'
        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr=V3_ERR)  # V3_ERR: the pinned set, 3 docs

    monkeypatch.setattr(V3.subprocess, "run", fake_run)
    monkeypatch.chdir(tmp_path)
    assert V3.main(["export", "abc123", "proj.parquet", "out.json"]) == 0
    tool_arg, proj_arg, fps_arg = seen["cmd"][2], seen["cmd"][3], seen["cmd"][5]
    assert Path(seen["cwd"]) == export.resolve()
    assert Path(tool_arg) == tool.resolve() and Path(proj_arg) == (tmp_path / "proj.parquet").resolve()
    assert Path(fps_arg) == (export / "teams" / "09-evaluation" / "fingerprints" / "v3").resolve()
    assert all(Path(a).is_absolute() for a in (tool_arg, proj_arg, fps_arg))
    import json
    rec = json.loads((tmp_path / "out.json").read_text())
    assert (rec["docs"], rec["flagged"], rec["projection"]["rows"]) == (3, 1, 3)
    assert rec["projection"]["file"] == "proj.parquet" and rec["fingerprints"]["commit"] == "abc123"


def xrow(**kw):
    return {"id": 7, "query": "q", "answers": '[{"name": "a", "arguments": {}}, {"name": "b", "arguments": {}}]',
            "tools": '[{"name": "a", "parameters": {}}]', **kw}


def test_xlam_parse_row_counts_tools_and_calls_and_reports_extra_fields():
    assert XL.parse_row(xrow()) == (1, 2, [])
    assert XL.parse_row(xrow(model="m", tools="[]")) == (0, 2, ["model"])


def test_xlam_parse_row_marks_bad_json_and_non_list_of_objects_as_none():
    assert XL.parse_row(xrow(tools="{not json", answers='{"name": "a"}'))[:2] == (None, None)
    assert XL.parse_row(xrow(answers='["a", "b"]'))[1] is None
    assert XL.parse_row(xrow(tools=None))[0] is None


def test_xlam_projection_text_is_tools_query_answers():
    r = xrow(tools="T", query="Q", answers="A")
    assert XL.projection_text(r) == "T\n\nQ\n\nA"


def test_xlam_stats_and_empty_stats():
    s = XL.stats([1, 2, 3, 4])
    assert (s["n"], s["total"], s["mean"], s["min"], s["max"], s["p50"]) == (4, 10, 2.5, 1, 4, 3)
    assert XL.stats([])["n"] == 0 and XL.stats([])["max"] == 0


XL_SET = "2826a3b883210c653979103c09ce1c79e40fc4f7034b54027f2836482370d22a"
XL_F2_ERR = f"fingerprints v2 set_sha256 {XL_SET} (full set)\ndocs 3 flagged 1 (33.33%) by benchmark {{'bfcl_v3': 1}}\n"
XL_F2_OUT = '{"doc_id": "xlam:1", "flagged": true, "n_items": 1, "hits": [{"item": "bfcl_v3:test:simple_1"}]}\n'
XL_CAN_ERR = "canaries 4 from a, b\ndocs 3 with_canary 0 hits 0\n"


def test_xlam_read_summaries_keeps_ids_only():
    f2, can = XL.read_summaries(XL_F2_ERR, XL_F2_OUT, XL_CAN_ERR, "", 3)
    assert f2["flagged_docs"] == [{"doc_id": "xlam:1", "item_ids": ["bfcl_v3:test:simple_1"]}]
    assert (f2["flagged"], f2["by_benchmark"], can["hits"], can["hit_doc_ids"]) == (1, {"bfcl_v3": 1}, 0, [])
    can_err = "canaries 4 from a\ndocs 3 with_canary 1 hits 1\n"
    _, can = XL.read_summaries(XL_F2_ERR, XL_F2_OUT, can_err, '{"canary": "SECRET", "doc_id": "xlam:2", "offset": 5}\n', 3)
    assert can["hit_doc_ids"] == ["xlam:2"] and "SECRET" not in str(can)


@pytest.mark.parametrize("f2_err, f2_out, can_err, can_out, n, match", [
    (XL_F2_ERR.replace("(full set)", "(PARTIAL: bfcl_v3)"), XL_F2_OUT, XL_CAN_ERR, "", 3, "not the agreed full set"),
    (XL_F2_ERR.replace(XL_SET, "0" * 64), XL_F2_OUT, XL_CAN_ERR, "", 3, "not the agreed full set"),
    (XL_F2_ERR, XL_F2_OUT, XL_CAN_ERR, "", 4, "another number of docs"),
    (XL_F2_ERR, "", XL_CAN_ERR, "", 3, "flagged lines"),
    (XL_F2_ERR, XL_F2_OUT, XL_CAN_ERR.replace("hits 0", "hits 1"), "", 3, "canary lines"),
    ("nothing", XL_F2_OUT, XL_CAN_ERR, "", 3, "summary lines"),
])
def test_xlam_read_summaries_refuses(f2_err, f2_out, can_err, can_out, n, match):
    with pytest.raises(SystemExit, match=match):
        XL.read_summaries(f2_err, f2_out, can_err, can_out, n)
