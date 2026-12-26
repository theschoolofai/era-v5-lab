"""check_shard.py (and check_dictionary_shard.py on a tokenizer shard) report a manifest whose fields are missing, null or
of another type, and never stop on it.

The per-shard checks read some manifest fields directly: a manifest with no payload_uri stopped both auditors with
KeyError: 'payload_uri' (Team 12's review of #2413), and one with no index_uri, quality_report_uri, sample_metadata_uri,
payload_bytes, cleaning_pipeline_sha256 or decontam_set_sha256, a null file name or a null doc_count or token_count did
the same with a KeyError or TypeError. In folder mode that one shard stopped the audit of all the others. Now the field
FAILs, the checks that need it are NOT CHECKED or FAIL, and a folder audit goes on to its other shards.

    python -I -m pytest teams/01-data-a/tests/audit/test_check_shard_manifest_fields.py
"""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_check_shard as t  # noqa: E402  (its shard writer, run maker and check_shard module)

cs = t.cs
spec = importlib.util.spec_from_file_location("check_dictionary_shard", t.TEAM / "audit" / "check_dictionary_shard.py")
cds = importlib.util.module_from_spec(spec)
sys.modules.setdefault("check_shard", cs)
spec.loader.exec_module(cds)

FIELDS = ("payload_uri", "index_uri", "quality_report_uri", "sample_metadata_uri", "payload_bytes",
          "cleaning_pipeline_sha256", "decontam_set_sha256", "doc_count", "token_count")
NEEDS = {   # the checks a field's file or value is needed for: never PASS without it
    "payload_uri": ".bin checks (size, header, ids, EOS)", "index_uri": "index checks",
    "sample_metadata_uri": ".docs.parquet checks", "quality_report_uri": "quality report shard_id",
}


def changed(tmp_path, change):
    man_path = t.write_shard(tmp_path)
    m = json.loads(man_path.read_text())
    change(m)
    man_path.write_text(json.dumps(m))
    return m


def rows_named(rows, name):
    return [r for r in rows if r["check"] == name or r["check"].startswith(name + " (")]


@pytest.mark.parametrize("field", FIELDS)
def test_a_missing_field_fails_and_the_audit_does_not_stop(tmp_path, field):
    changed(tmp_path, lambda m: m.pop(field))
    rows = cs.run_checks(tmp_path, t.SID)
    fail = [r for r in rows if r["status"] == cs.FAIL and r["check"] == "all template fields present"]
    assert fail and field in fail[0]["observed"], rows
    if field in NEEDS:
        assert all(r["status"] != cs.PASS for r in rows_named(rows, NEEDS[field])), rows


@pytest.mark.parametrize("field", FIELDS)
def test_a_null_field_fails_and_the_audit_does_not_stop(tmp_path, field):
    changed(tmp_path, lambda m: m.__setitem__(field, None))
    rows = cs.run_checks(tmp_path, t.SID)
    fail = [r for r in rows if r["status"] == cs.FAIL and r["check"] == "no empty or placeholder values"]
    assert fail and field in fail[0]["observed"], rows


@pytest.mark.parametrize("value", [7, "", ["x.bin"]], ids=["a number", "empty", "a list"])
def test_a_file_name_of_another_type_fails(tmp_path, value):
    changed(tmp_path, lambda m: m.__setitem__("payload_uri", value))
    rows = cs.run_checks(tmp_path, t.SID)
    assert any(r["status"] == cs.FAIL for r in rows)
    assert all(r["status"] != cs.PASS for r in rows_named(rows, ".bin checks (size, header, ids, EOS)"))
    assert not any(r["check"].startswith(".bin size") for r in rows)  # no .bin was read


def test_the_checks_that_need_a_missing_file_name_are_not_checked(tmp_path):
    changed(tmp_path, lambda m: m.pop("payload_uri"))
    rows = cs.run_checks(tmp_path, t.SID)
    got = {r["check"]: (r["status"], r["observed"]) for r in rows}
    assert got["payload_sha256"] == (cs.NOT_CHECKED, "the manifest names no file (payload_uri)")
    assert got[".bin checks (size, header, ids, EOS)"] == (cs.NOT_CHECKED, "the manifest names no .bin")
    assert got["index length = doc_count + 1"][0] == cs.PASS and got["docs.parquet rows = doc_count"][0] == cs.PASS  # the other files still are


def test_an_empty_manifest_fails_without_stopping(tmp_path):
    changed(tmp_path, lambda m: m.clear())
    rows = cs.run_checks(tmp_path, t.SID)
    assert "all template fields present" in t.by_status(rows, cs.FAIL)
    assert all(r["status"] != cs.PASS for r in rows_named(rows, ".bin checks (size, header, ids, EOS)"))


def test_a_manifest_that_is_not_an_object_is_one_fail(tmp_path):
    man_path = t.write_shard(tmp_path)
    man_path.write_text(json.dumps(["not", "an", "object"]))
    rows = cs.run_checks(tmp_path, t.SID)
    assert [r["check"] for r in rows if r["status"] == cs.FAIL] == ["the manifest is a JSON object"]


def test_the_dictionary_auditor_reports_a_tokenizer_shard_without_payload_uri(tmp_path):
    changed(tmp_path, lambda m: m.pop("payload_uri"))
    rows = cds.run_checks(tmp_path, t.SID)
    assert any(r["status"] == cs.FAIL and r["check"] == "all template fields present" for r in rows)


def test_the_dictionary_auditor_keeps_check_shards_rows_on_a_dictionary_shard(tmp_path):
    """The runbook's audit runs check_dictionary_shard.py: on a dictionary shard the KeyError of check_shard.py's part was one
    FAIL row in place of all of its checks; now its rows are there, with the field named."""
    import test_check_dictionary_shard as td
    td.write_dictionary_shard(tmp_path)
    td.edit_manifest(tmp_path, payload_uri=td.DELETE)
    rows = td.cds.run_checks(tmp_path, td.SID)
    assert not [r for r in rows if r["check"] == td.cds.STOPPED_ROW], rows
    assert "all template fields present" in t.by_status(rows, cs.FAIL)
    assert "index length = doc_count + 1" in t.by_status(rows, cs.PASS)


@pytest.mark.parametrize("change", [lambda m: m.pop("payload_uri"), lambda m: m.__setitem__("doc_count", None)],
                         ids=["no payload_uri", "doc_count null"])
def test_a_folder_audit_goes_on_to_the_other_shards(tmp_path, change):
    t.make_run(tmp_path)
    man_path = tmp_path / "code-go-train-000000.json"
    m = json.loads(man_path.read_text())
    change(m)
    man_path.write_text(json.dumps(m))
    report = tmp_path / "audit.json"
    assert cs.main([str(tmp_path), "--json", str(report)]) == 1
    result = json.loads(report.read_text())
    assert len(result["shards"]) == 4 and result["shards"]["code-go-train-000000"]["counts"][cs.FAIL] > 0
    assert result["shards"]["code-go-train-000003"]["counts"][cs.FAIL] == 0



def test_a_quality_report_without_rows_read_does_not_stop_the_docs_checks(tmp_path):
    t.write_shard(tmp_path)
    qp = tmp_path / f"{t.SID}.quality_report.json"
    q = json.loads(qp.read_text())
    q.pop("rows_read")
    qp.write_text(json.dumps(q))
    rows = cs.run_checks(tmp_path, t.SID)
    assert "rows_read - first_row = docs_in_shard + left out" in t.by_status(rows, cs.FAIL)
    assert "docs.parquet rows = doc_count" in t.by_status(rows, cs.PASS)
