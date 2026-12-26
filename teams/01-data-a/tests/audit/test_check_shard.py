"""Tests for audit/check_shard.py on a made-up shard of three documents (token ids only, no text).

    python -m pytest teams/01-data-a/tests/audit -q
"""
import functools
import hashlib
import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

TEAM = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("check_shard", TEAM / "audit" / "check_shard.py")
cs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cs)

SID = "code-go-train-000007"
DOCS = [[11, 12, 13, cs.EOS_ID], [21, cs.EOS_ID], [31, 32, cs.EOS_ID]]


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


PART = "train/code-go/part-00000.parquet"
DEDUP = {"remove_list_sha256": "d" * 64, "remove_list_rows": 6,
         "overlap": {"matches_sha256": "e" * 64, "docs_sha256": "f" * 64, "k": 5, "floor": 0.5, "code_sha256": "a" * 64},
         "settings": {"cross_pack": True, "pack_order": ["code-go"], "licence_usable": {"code-go": True},
                      "default_licence_usable": False}, "code_sha256": "b" * 64}


def write_shard(d, docs=DOCS, dedup=DEDUP, sid=None, first_row=0, part=PART, rows=None):
    """Write a shard in format v1 with a manifest that matches it, and return the manifest path. sid, first_row, part
    and rows (input_row of each doc; default first_row, first_row + 1, ...) place it in a part, for the map tests."""
    global SID
    sid_saved, SID = SID, sid or SID
    try:
        return _write(d, docs, dedup, first_row, part, rows)
    finally:
        SID = sid_saved


def _write(d, docs, dedup, first_row, part, rows):
    toks = np.array([t for doc in docs for t in doc], dtype="<u4")
    header = np.zeros(cs.HEADER_BYTES // 4, dtype="<i4")
    header[:3] = [cs.MAGIC, cs.VERSION, len(toks)]
    header[3:11] = np.frombuffer(bytes.fromhex(cs.P1536_SHA256), dtype="<i4")  # R5: the manifest's tokenizer_sha256
    (d / f"{SID}.bin").write_bytes(header.tobytes() + toks.tobytes())
    idx = np.concatenate([[0], np.cumsum([len(x) for x in docs])]).astype(np.int64)
    np.save(d / f"{SID}.idx.npy", idx)
    rows = list(rows) if rows is not None else list(range(first_row, first_row + len(docs)))
    pq.write_table(pa.table({"doc_id": [f"{SID}_d{i}" for i in range(len(docs))], "input_part": [part] * len(docs),
                             "input_row": rows, "n_tokens": [len(x) for x in docs]}), d / f"{SID}.docs.parquet")
    qr = {"shard_id": SID, "first_row": first_row, "rows_read": first_row + len(docs), "docs_in_shard": len(docs),
          "left_out": {"secret": 0, "empty": 0, "special": 0, "roundtrip": 0, "oversize": 0},
          "left_out_docs": {"secret": [], "empty": [], "special": [], "roundtrip": [], "oversize": []},
          "upstream": {"input_part": part}}
    (d / f"{SID}.quality_report.json").write_text(json.dumps(qr))
    clean_sha = _sha(cs.CLEAN_PYS[0]) if cs.CLEAN_PYS[0].exists() else "0" * 64
    (d / "cleaning_pipeline.json").write_text(json.dumps(
        {"clean_py_sha256": clean_sha, "f2_set_sha256": cs.F2_V2_SHA256, "dedup": dedup}))
    man = json.loads(cs.TEMPLATE.read_text())
    man.update({
        "dataset_version": "test", "shard_id": SID, "tokenizer_sha256": cs.P1536_SHA256, "pack_id": "code-go", "language": "go", "domain": "code",
        "capability_lane": "code", "license": "test-licence", "license_source": "test", "split": "train",
        "programming_language": "go",
        "payload_uri": f"{SID}.bin", "payload_sha256": _sha(d / f"{SID}.bin"),
        "payload_bytes": cs.HEADER_BYTES + 4 * len(toks),
        "index_uri": f"{SID}.idx.npy", "index_sha256": _sha(d / f"{SID}.idx.npy"),
        "doc_count": len(docs), "token_count": len(toks),
        "inputs_sha256": "1" * 64, "cleaning_pipeline_sha256": _sha(d / "cleaning_pipeline.json"),
        "sample_metadata_uri": f"{SID}.docs.parquet", "sample_metadata_sha256": _sha(d / f"{SID}.docs.parquet"),
        "quality_report_uri": f"{SID}.quality_report.json",
        "quality_report_sha256": _sha(d / f"{SID}.quality_report.json"),
        "created_by": "2" * 40})
    path = d / f"{SID}.json"
    path.write_text(json.dumps(man))
    return path


def by_status(rows, status):
    return [r["check"] for r in rows if r["status"] == status]


LOW_SPECIALS = (36, 129994)  # two of the special ids below 130,725 in p1536 and C3


def test_good_shard_passes_every_check(tmp_path):
    write_shard(tmp_path)
    rows = cs.run_checks(tmp_path, SID, special_ids=LOW_SPECIALS, expect_dataset_version="test")
    assert by_status(rows, cs.FAIL) == []
    assert by_status(rows, cs.NOT_CHECKED) == []
    assert "every document ends with EOS" in by_status(rows, cs.PASS)


def test_a_truncated_index_fails_and_folder_audit_continues(tmp_path, capsys):
    make_run(tmp_path)
    index = tmp_path / 'code-go-train-000000.idx.npy'
    index.write_bytes(index.read_bytes()[:-8])
    report = tmp_path / 'audit.json'
    assert cs.main([str(tmp_path), '--json', str(report)]) == 1
    result = json.loads(report.read_text())
    assert 'index can be read' in by_status(result['shards']['code-go-train-000000']['checks'], cs.FAIL)
    assert len(result['shards']) == 4
    assert result['shards']['code-go-train-000003']['counts'][cs.FAIL] == 0


@pytest.mark.parametrize('suffix', ['.docs.parquet', '.bin', '.idx.npy', '.quality_report.json'])
def test_missing_manifest_listed_file_fails_a_full_folder_audit(tmp_path, suffix):
    make_run(tmp_path)
    (tmp_path / ('code-go-train-000000' + suffix)).unlink()
    report = tmp_path / 'audit.json'
    assert cs.main([str(tmp_path), '--json', str(report)]) == 1
    rows = json.loads(report.read_text())['shards']['code-go-train-000000']['checks']
    assert any(r['status'] == cs.FAIL and r['observed'] == 'file not present' for r in rows)


def test_missing_files_in_a_single_shard_partial_bundle_are_not_checked(tmp_path):
    write_shard(tmp_path)
    (tmp_path / f'{SID}.docs.parquet').unlink()
    rows = cs.run_checks(tmp_path, SID)
    assert by_status(rows, cs.FAIL) == []
    assert '.docs.parquet checks' in by_status(rows, cs.NOT_CHECKED)


@pytest.mark.parametrize('index', [np.array([], dtype=np.int64), np.array([[0, 9]], dtype=np.int64),
                                  np.array([0., 9.]), np.array([0, -1, 9], dtype=np.int64)])
def test_malformed_index_reports_failures_without_crashing(tmp_path, index):
    write_shard(tmp_path)
    np.save(tmp_path / f'{SID}.idx.npy', index)
    assert by_status(cs.run_checks(tmp_path, SID), cs.FAIL)


def test_low_special_id_inside_a_document_fails(tmp_path):
    write_shard(tmp_path, docs=[[11, 36, 13, cs.EOS_ID], [21, cs.EOS_ID]])
    rows = cs.run_checks(tmp_path, SID, special_ids=LOW_SPECIALS)
    assert by_status(rows, cs.FAIL) == ["none of the 2 special ids below 130725 inside a document"]
    unchecked = cs.run_checks(tmp_path, SID)  # without the special ids it cannot tell, and says so
    assert "special ids below 130725 inside a document" in by_status(unchecked, cs.NOT_CHECKED)


@pytest.mark.parametrize("chunk", [1, 2, 3, 5, 1 << 22])
def test_results_do_not_depend_on_the_chunk_size(tmp_path, monkeypatch, chunk):
    write_shard(tmp_path, docs=[[11, 36, 13, cs.EOS_ID], [21, cs.EOS_ID], [130725, 32, cs.EOS_ID], [5, 6, 7, 99]])
    monkeypatch.setattr(cs, "CHUNK", chunk)
    rows = {r["check"]: (r["status"], r["observed"]) for r in cs.run_checks(tmp_path, SID, special_ids=LOW_SPECIALS)}
    assert rows["every document ends with EOS"] == (cs.FAIL, "3")
    assert rows["no special id >= 130725 inside a document"] == (cs.FAIL, "1")
    assert rows["none of the 2 special ids below 130725 inside a document"] == (cs.FAIL, "1")
    assert rows["every id < vocab 131072"] == (cs.PASS, str(cs.EOS_ID))


def test_expected_tokenizer(tmp_path):
    write_shard(tmp_path)  # write_shard names p1536
    assert by_status(cs.run_checks(tmp_path, SID, expect_tokenizer=cs.P1536_SHA256), cs.FAIL) == []
    assert by_status(cs.run_checks(tmp_path, SID, expect_tokenizer=cs.C3_SHA256), cs.FAIL) == ["tokenizer_sha256 is C3"]


def test_special_ids_from_tokenizer_json(tmp_path):
    p = tmp_path / "tokenizer.json"
    p.write_text(json.dumps({"added_tokens": [{"id": 36, "special": True}, {"id": 500, "special": False},
                                              {"id": 130822, "special": True}]}))
    assert cs.special_ids_from(p) == [36, 130822]


def test_missing_bin_and_docs_are_not_checked_never_pass(tmp_path):
    write_shard(tmp_path)
    (tmp_path / f"{SID}.bin").unlink()
    (tmp_path / f"{SID}.docs.parquet").unlink()
    rows = cs.run_checks(tmp_path, SID)
    assert by_status(rows, cs.FAIL) == []
    not_checked = by_status(rows, cs.NOT_CHECKED)
    assert f"payload_sha256 ({SID}.bin)" in not_checked
    assert f"sample_metadata_sha256 ({SID}.docs.parquet)" in not_checked
    assert not any(".bin" in c or "docs.parquet" in c for c in by_status(rows, cs.PASS))


def test_changed_bin_fails_its_hash(tmp_path):
    write_shard(tmp_path)
    b = tmp_path / f"{SID}.bin"
    raw = bytearray(b.read_bytes())
    raw[cs.HEADER_BYTES] ^= 1  # one bit of the first token
    b.write_bytes(bytes(raw))
    assert f"payload_sha256 ({SID}.bin)" in by_status(cs.run_checks(tmp_path, SID), cs.FAIL)


def set_header_slots(tmp_path, values, start=3):
    """Overwrite header slots start.. of the shard's .bin and give the manifest the new payload sha256, so only the header
    checks can catch it."""
    b = tmp_path / f"{SID}.bin"
    raw = bytearray(b.read_bytes())
    raw[4 * start:4 * start + len(values)] = values
    b.write_bytes(bytes(raw))
    man = json.loads((tmp_path / f"{SID}.json").read_text())
    man["payload_sha256"] = _sha(b)
    (tmp_path / f"{SID}.json").write_text(json.dumps(man))


def test_the_header_holds_the_manifests_tokenizer_sha256(tmp_path):
    """R5: header slots 3-10 are the manifest's tokenizer_sha256 and 11-255 are zero."""
    write_shard(tmp_path)
    passed = by_status(cs.run_checks(tmp_path, SID), cs.PASS)
    assert ".bin header slots 3-10 = tokenizer_sha256" in passed and ".bin header slots 11-255 are zeros" in passed
    set_header_slots(tmp_path, bytes.fromhex(cs.C3_SHA256))  # another tokenizer's sha256 in the header
    assert by_status(cs.run_checks(tmp_path, SID), cs.FAIL) == [".bin header slots 3-10 = tokenizer_sha256"]
    set_header_slots(tmp_path, bytes.fromhex(cs.P1536_SHA256))
    set_header_slots(tmp_path, b"\x01", start=11)
    assert by_status(cs.run_checks(tmp_path, SID), cs.FAIL) == [".bin header slots 11-255 are zeros"]


def test_a_shard_from_before_r5_fails_unless_allowed(tmp_path):
    """Zeros in slots 3-10 (the header G6's write_shard() writes, as before R5): FAIL, or NOT CHECKED with allow_no_header_sha."""
    write_shard(tmp_path)
    set_header_slots(tmp_path, bytes(32))
    rows = cs.run_checks(tmp_path, SID)
    assert by_status(rows, cs.FAIL) == [".bin header slots 3-10 = tokenizer_sha256"]
    assert [r["observed"] for r in rows if r["status"] == cs.FAIL] == ["zeros (a shard written before R5)"]
    rows = cs.run_checks(tmp_path, SID, special_ids=LOW_SPECIALS, expect_dataset_version="test", allow_no_header_sha=True)
    assert by_status(rows, cs.FAIL) == [] and by_status(rows, cs.NOT_CHECKED) == [".bin header slots 3-10 = tokenizer_sha256"]
    assert cs.main([str(tmp_path), SID]) == 1 and cs.main([str(tmp_path), SID, "--allow-no-header-sha"]) == 0


def test_wrong_token_count_fails(tmp_path):
    man_path = write_shard(tmp_path)
    man = json.loads(man_path.read_text())
    man["token_count"] += 1
    man_path.write_text(json.dumps(man))
    failed = by_status(cs.run_checks(tmp_path, SID), cs.FAIL)
    assert "payload_bytes = 1024 + 4 x token_count" in failed
    assert "index ends at token_count" in failed


def test_doc_without_eos_and_special_id_inside_fail(tmp_path):
    write_shard(tmp_path, docs=[[11, 12, 13, 99], [cs.SPECIAL_LO, cs.EOS_ID]])
    failed = by_status(cs.run_checks(tmp_path, SID), cs.FAIL)
    assert "every document ends with EOS" in failed
    assert "no special id >= 130725 inside a document" in failed


def test_id_at_vocab_fails(tmp_path):
    write_shard(tmp_path, docs=[[cs.VOCAB, cs.EOS_ID]])
    assert "every id < vocab 131072" in by_status(cs.run_checks(tmp_path, SID), cs.FAIL)


def test_missing_dedup_version_fails(tmp_path):
    write_shard(tmp_path, dedup=None)
    assert by_status(cs.run_checks(tmp_path, SID), cs.FAIL) == ["cleaning_pipeline records a dedup run"]


@pytest.mark.parametrize("field,value", [("eos_token_id", 36), ("split", "test"),
                                          ("tokenizer_sha256", "f" * 64), ("schema_version", "shard-v0"),
                                          ("created_by", "5255556"), ("created_by", "<git commit of the shard writer>")])
def test_bad_manifest_values_fail(tmp_path, field, value):
    man_path = write_shard(tmp_path)
    man = json.loads(man_path.read_text())
    man[field] = value
    man_path.write_text(json.dumps(man))
    assert by_status(cs.run_checks(tmp_path, SID), cs.FAIL)


def test_missing_field_fails(tmp_path):
    man_path = write_shard(tmp_path)
    man = json.loads(man_path.read_text())
    del man["created_by"]
    man_path.write_text(json.dumps(man))
    assert "all template fields present" in by_status(cs.run_checks(tmp_path, SID), cs.FAIL)


# --- the dedup record, clean.py, dataset_version, licence fields and row ranges (format of #56 on g1-pipeline)

def test_dedup_record_without_its_fields_fails_and_null_code_hashes_are_reported(tmp_path):
    write_shard(tmp_path, dedup={"remove_list_sha256": "d" * 64, "remove_list_rows": 1, "overlap": None, "settings": {},
                                 "code_sha256": None})
    rows = cs.run_checks(tmp_path, SID)
    assert "dedup record has remove list, overlap and settings" in by_status(rows, cs.FAIL)
    assert "dedup and overlap code_sha256 recorded" in by_status(rows, cs.NOT_CHECKED)


# --- a streamed run's dedup record (provenance.streaming_record): dedup deferred to the global drop list, or MinHash off

STREAMED_ROW = "streamed dedup record: all deferred, or all MinHash off, no drop list"
BATCH_ROWS = {"dedup record has remove list, overlap and settings", "dedup and overlap code_sha256 recorded"}


@functools.lru_cache(maxsize=None)
def provenance():
    """The writer's shards/provenance.py (the auditor keeps its own copies of its values; the tests compare them)."""
    spec = importlib.util.spec_from_file_location("provenance", TEAM / "shards" / "provenance.py")
    prov = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prov)
    return prov


def set_f2(d, man_path, f2_set, marker=None, **record_fields):
    """Name f2_set in both cleaning_pipeline.json and the manifest (so they agree), with "f2": marker in the record
    when given, and these other record fields."""
    record = json.loads((d / "cleaning_pipeline.json").read_text())
    record.update({"f2_set_sha256": f2_set, **({"f2": marker} if marker else {}), **record_fields})
    (d / "cleaning_pipeline.json").write_text(json.dumps(record))
    man = json.loads(man_path.read_text())
    man.update({"cleaning_pipeline_sha256": _sha(d / "cleaning_pipeline.json"), "decontam_set_sha256": f2_set})
    man_path.write_text(json.dumps(man))


def write_streamed(d, state="deferred to the global drop list", f2=True, f2_set=None, **changes):
    """A shard with a streamed run's cleaning_pipeline.json, as provenance.streaming_record() writes it: F2 with
    f2_part.py's pinned set (v3.2), or with f2=False no F2 ("not run by decision", an empty set). The manifest names the
    same set. f2_set names another set in both. A change of None drops that key from the dedup record."""
    man_path = write_shard(d)
    dedup = {"overlap": state, "dedup": state, "apply": state, "drop_list_sha256": "", **changes}
    set_f2(d, man_path, f2_set if f2_set is not None else provenance().f2_pin() if f2 else "",
           None if f2 else provenance().F2_NOT_RUN, mode="streaming", clean_config_sha256="c" * 64,
           dedup={k: v for k, v in dedup.items() if v is not None})


@pytest.mark.parametrize("state", ["deferred to the global drop list", "minhash_disabled"])
def test_a_streamed_runs_dedup_record_passes(tmp_path, state):
    write_streamed(tmp_path, state)
    rows = cs.run_checks(tmp_path, SID)
    assert by_status(rows, cs.FAIL) == []
    assert STREAMED_ROW in by_status(rows, cs.PASS)
    assert not BATCH_ROWS & {r["check"] for r in rows}  # a batch record's fields are not asked of a streamed one


@pytest.mark.parametrize("changes", [{"dedup": "minhash_disabled"}, {"overlap": "skipped", "dedup": "skipped",
                                     "apply": "skipped"}, {"drop_list_sha256": "d" * 64}, {"apply": None},
                                     {"overlap": {"code_sha256": "a" * 64}}],
                         ids=["two states", "an unknown state", "a drop list named", "no apply", "an overlap record"])
def test_a_streamed_record_of_another_shape_fails(tmp_path, changes):
    write_streamed(tmp_path, **changes)
    assert by_status(cs.run_checks(tmp_path, SID), cs.FAIL) == [STREAMED_ROW]


def test_a_batch_record_whose_overlap_is_not_a_record_fails_without_stopping(tmp_path):
    write_shard(tmp_path, dedup={**DEDUP, "overlap": "deferred to the global drop list"})
    rows = cs.run_checks(tmp_path, SID)
    assert by_status(rows, cs.FAIL) == ["dedup record has remove list, overlap and settings"]
    code_row = next(r for r in rows if r["check"] == "dedup and overlap code_sha256 recorded")
    assert (code_row["status"], code_row["observed"]) == (cs.NOT_CHECKED, "null for ['overlap']: no overlap record (the row above)")


def test_the_streamed_states_are_provenances():
    """check_shard.py keeps its own copy (it imports nothing from shards/): it must be provenance.py's two states."""
    assert cs.STREAMED_STATES == (provenance().DEFERRED, provenance().MINHASH_DISABLED)


# --- the F2 set a shard names (decontam_set_sha256), as verify_shards.py checks it: F2 v2 (run_f2.py) in a batch run;
# in a streamed run f2_part.py's v3.2, or an empty set when the run has no F2 ("not run by decision", TSAI, 4 Dec)

BATCH_F2_ROW = "decontam_set_sha256 is F2 v2"
F2_V32_ROW = "decontam_set_sha256 is F2 v3.2: a streamed run with F2"
NO_F2_ROW = "decontam_set_sha256 is empty: a streamed run without F2 (not run by decision)"
EMPTY_ROW = "no empty or placeholder values"
F2_V32 = "6d579bdf67a5348210d0c20439b75df27d71c22e3828445b2466171b8243ea5c"  # f2_part.SET_SHA256 (G9's v3.2)


@pytest.mark.parametrize("f2", [True, False], ids=["F2 v3.2", "no F2"])
def test_a_streamed_shard_passes_with_its_runs_f2_set(tmp_path, f2):
    write_streamed(tmp_path, f2=f2)
    rows = cs.run_checks(tmp_path, SID)
    assert by_status(rows, cs.FAIL) == []
    assert (F2_V32_ROW if f2 else NO_F2_ROW) in by_status(rows, cs.PASS)
    assert BATCH_F2_ROW not in {r["check"] for r in rows}


@pytest.mark.parametrize("f2,f2_set,failed", [
    (True, "", {F2_V32_ROW, EMPTY_ROW}),  # F2 ran, the set left empty
    (True, cs.F2_V2_SHA256, {F2_V32_ROW}),  # F2 ran, the batch run's set named
    (False, F2_V32, {NO_F2_ROW}),  # no F2, v3.2 named
    (False, cs.F2_V2_SHA256, {NO_F2_ROW})],  # no F2, v2 named
    ids=["F2, empty set", "F2, v2", "no F2, v3.2", "no F2, v2"])
def test_a_streamed_shard_naming_another_f2_set_fails(tmp_path, f2, f2_set, failed):
    """The record and the manifest name the same set, so only the F2 rows can fail."""
    write_streamed(tmp_path, f2=f2, f2_set=f2_set)
    assert set(by_status(cs.run_checks(tmp_path, SID), cs.FAIL)) == failed


@pytest.mark.parametrize("f2_set,marker,failed", [
    (F2_V32, None, {BATCH_F2_ROW}),
    ("", None, {BATCH_F2_ROW, EMPTY_ROW}),
    ("", "not run by decision", {BATCH_F2_ROW, EMPTY_ROW})],  # the no-F2 mark counts only in a streamed record
    ids=["v3.2", "empty", "empty, marked no F2"])
def test_a_batch_shard_still_needs_f2_v2(tmp_path, f2_set, marker, failed):
    set_f2(tmp_path, write_shard(tmp_path), f2_set, marker)
    assert set(by_status(cs.run_checks(tmp_path, SID), cs.FAIL)) == failed


NO_RECORD_ROW = "decontam_set_sha256 (no cleaning_pipeline.json: batch or streamed unknown)"


@pytest.mark.parametrize("f2,f2_set,require_files,row,status,failed", [
    (True, None, False, NO_RECORD_ROW, cs.NOT_CHECKED, set()),  # F2 v3.2, a streamed run's set
    (False, None, False, NO_RECORD_ROW, cs.NOT_CHECKED, set()),  # empty, a streamed run without F2
    (True, None, True, NO_RECORD_ROW, cs.NOT_CHECKED, {"cleaning_pipeline_sha256"}),  # a folder audit FAILs the file
    (True, "e" * 64, False, NO_RECORD_ROW, cs.FAIL, {NO_RECORD_ROW}),  # a set no run names
    (True, cs.F2_V2_SHA256, False, BATCH_F2_ROW, cs.PASS, set())],  # F2 v2, which only a batch run names
    ids=["v3.2", "empty", "v3.2, folder audit", "another set", "v2"])
def test_a_shard_without_its_record_is_not_held_to_the_batch_rule(tmp_path, f2, f2_set, require_files, row, status,
                                                                  failed):
    """Without cleaning_pipeline.json the run is unknown: a streamed run's set is NOT CHECKED, not a FAIL of "is F2 v2";
    v2 still gets the batch row, and a set that no run names FAILs."""
    write_streamed(tmp_path, f2=f2, f2_set=f2_set)
    (tmp_path / "cleaning_pipeline.json").unlink()
    rows = {r["check"]: r for r in cs.run_checks(tmp_path, SID, require_files=require_files)}
    assert rows[row]["status"] == status
    assert {BATCH_F2_ROW, F2_V32_ROW, NO_F2_ROW, NO_RECORD_ROW} & set(rows) == {row}
    assert rows[EMPTY_ROW]["status"] == cs.PASS
    assert set(by_status(list(rows.values()), cs.FAIL)) == failed


def test_the_f2_values_are_the_pipelines():
    """check_shard.py keeps its own copies: run_f2.py's set (a batch run), f2_part.py's set (a streamed run, through
    provenance.f2_pin()) and provenance.py's mark of a run without F2."""
    run_f2 = (TEAM / "spec_v1" / "run_f2.py").read_text(encoding="utf-8")
    assert cs.F2_V2_SHA256 == re.search(r'^SET_SHA256 = "([0-9a-f]{64})"', run_f2, re.M)[1]
    assert cs.F2_V32_SHA256 == F2_V32 == provenance().f2_pin()
    assert cs.F2_NOT_RUN == provenance().F2_NOT_RUN


CLEAN_ROW = "cleaning_pipeline clean.py is a clean.py in this checkout"


@pytest.mark.parametrize("cfg", ["pipeline/clean.json", "jobs/2026-12-07-corpus-v1-stream-v14/run_of_record/cfg/clean.json"],
                         ids=["the pipeline's cleaner", "the run of record's cleaner"])
def test_the_pinned_cleaner_is_a_clean_py_in_this_checkout(tmp_path, cfg):
    """The cleaner the pipeline and the run of record pin (spec_v1_5, cleaner v1.5) is a known clean.py, as are the
    earlier builds still in the checkout."""
    pin = json.loads((TEAM / cfg).read_text(encoding="utf-8"))["clean_sha256"]
    set_f2(tmp_path, write_shard(tmp_path), cs.F2_V2_SHA256, clean_py_sha256=pin)
    rows = {r["check"]: r for r in cs.run_checks(tmp_path, SID)}
    assert rows[CLEAN_ROW]["status"] == cs.PASS
    assert {_sha(p) for p in TEAM.glob("spec_v1*/clean.py")} <= {_sha(p) for p in cs.CLEAN_PYS}


def test_expected_dataset_version(tmp_path):
    write_shard(tmp_path)
    assert by_status(cs.run_checks(tmp_path, SID, expect_dataset_version="test"), cs.FAIL) == []
    assert by_status(cs.run_checks(tmp_path, SID, expect_dataset_version="corpus-v1"), cs.FAIL) == ["dataset_version is corpus-v1"]
    assert "dataset_version (reported, no --expect-dataset-version)" in by_status(cs.run_checks(tmp_path, SID), cs.NOT_CHECKED)


def test_clean_py_must_be_one_of_the_checkouts(tmp_path):
    write_shard(tmp_path)
    assert by_status(cs.run_checks(tmp_path, SID, clean_pys=cs.CLEAN_PYS[1:]), cs.FAIL) == [
        "cleaning_pipeline clean.py is a clean.py in this checkout"]


def test_rows_outside_the_shards_range_or_from_two_parts_fail(tmp_path):
    write_shard(tmp_path, first_row=10, rows=[10, 11, 13])  # rows_read is 13, so row 13 is outside
    assert "docs.parquet input_row increasing, inside first_row..rows_read-1" in by_status(cs.run_checks(tmp_path, SID), cs.FAIL)
    write_shard(tmp_path)
    t = pq.read_table(tmp_path / f"{SID}.docs.parquet").to_pydict()
    t["input_part"][1] = "train/code-go/part-00001.parquet"
    pq.write_table(pa.table(t), tmp_path / f"{SID}.docs.parquet")
    man = json.loads((tmp_path / f"{SID}.json").read_text())
    man["sample_metadata_sha256"] = _sha(tmp_path / f"{SID}.docs.parquet")
    (tmp_path / f"{SID}.json").write_text(json.dumps(man))
    assert by_status(cs.run_checks(tmp_path, SID), cs.FAIL) == ["docs.parquet rows come from one input part"]


# --- folder mode: the part-to-shards map of shards_summary.json (run_shards.py, rollover)

HELD = "heldout/code-go/part-00000.parquet"


def make_run(d, layout=((PART, (3, 2, 1)), ("train/code-go/part-00001.parquet", (2,))), first=0, block=0):
    """Shards for a pack over several parts, numbered across them, and the summary run_shards.py would write.
    layout: (part, docs per shard) in part order; every doc has two tokens plus EOS. A heldout/ part's shards are
    code-go-validation-<n> (run_shards.py --split all), numbered apart from the train ones; without one in the layout,
    the held-out part is listed as not sharded. first, block: run_shards.py's --first-shard and --max-shards, put in the
    summary's settings when given."""
    summary, next_n, written = {"run_id": "r", "parts": {}, "verified": True, "problems": []}, {}, 0
    for part, sizes in layout:
        shards, row = [], 0
        split = {"train": "train", "heldout": "validation"}[part.split("/")[0]]
        for n in sizes:
            k = next_n.setdefault(split, first)
            sid = f"code-go-{split}-{k:06d}"
            write_shard(d, docs=[[11 + i, 12, cs.EOS_ID] for i in range(n)], sid=sid, first_row=row, part=part)
            shards.append({"shard_id": sid, "docs": n, "tokens": 3 * n, "first_row": row, "rows_read": row + n})
            row, next_n[split], written = row + n, k + 1, written + 1
        summary["parts"][part] = {"pack_id": "code-go", "status": "written", "shards": shards, "docs": row,
                                  "tokens": 3 * row, "rows_read": row, "rows_in_part": row, "truncated": False,
                                  "left_out": {"secret": 0, "empty": 0, "special": 0, "roundtrip": 0, "oversize": 0}}
    if HELD not in summary["parts"]:
        summary["parts"][HELD] = {"pack_id": "code-go", "status": "not_sharded", "reason": "held-out"}
    summary["counts"] = {"written": len(layout), "empty": 0, "all_left_out": 0, "failed": 0, "skipped": 0,
                         "not_sharded": len(summary["parts"]) - len(layout), "truncated": 0, "shards": written}
    if first or block:
        summary["settings"] = {"first_shard": first, "max_shards": block}
    summary["cleaning_pipeline_sha256"] = _sha(d / "cleaning_pipeline.json")
    (d / cs.SUMMARY).write_text(json.dumps(summary))
    return summary


def test_a_good_rollover_map_passes(tmp_path):
    rows = cs.run_map_checks(tmp_path, make_run(tmp_path))
    assert by_status(rows, cs.FAIL) == [] and by_status(rows, cs.NOT_CHECKED) == []
    assert "train/code-go: shards numbered from 000000 across its parts, in part order" in by_status(rows, cs.PASS)


def broken(tmp_path, change):
    s = make_run(tmp_path)
    change(s, tmp_path)
    return by_status(cs.run_map_checks(tmp_path, s), cs.FAIL)


def test_a_gap_between_shards_fails(tmp_path):
    def gap(s, d):
        s["parts"][PART]["shards"][1]["first_row"] = 4
    assert f"{PART}: shards cover its rows with no gap or overlap" in broken(tmp_path, gap)


def test_a_truncated_part_fails(tmp_path):
    def cut(s, d):
        s["parts"][PART]["rows_in_part"], s["parts"][PART]["truncated"] = 9, True
    assert f"{PART}: last rows_read = rows_read = rows_in_part, not truncated" in broken(tmp_path, cut)


def test_numbering_out_of_part_order_fails(tmp_path):
    def swap(s, d):
        a, b = s["parts"][PART]["shards"][0], s["parts"][PART]["shards"][1]
        a["shard_id"], b["shard_id"] = b["shard_id"], a["shard_id"]
    assert "train/code-go: shards numbered from 000000 across its parts, in part order" in broken(tmp_path, swap)


def test_a_held_out_part_is_numbered_as_validation_shards(tmp_path):
    """run_shards.py --split all (the production policy) names a heldout/ part's shards <pack>-validation-<n>
    (shard_writer.SHARD_SPLIT), numbered from 000000 apart from the train ones."""
    rows = cs.run_map_checks(tmp_path, make_run(tmp_path, layout=((PART, (3, 2)), (HELD, (2, 1)))))
    assert by_status(rows, cs.FAIL) == [] and by_status(rows, cs.NOT_CHECKED) == []
    assert "heldout/code-go: shards numbered from 000000 across its parts, in part order" in by_status(rows, cs.PASS)
    assert (tmp_path / "code-go-validation-000001.json").exists()


def test_the_split_names_are_the_writers():
    """check_shard.SHARD_SPLIT is a copy of shard_writer.SHARD_SPLIT (the auditor does not import the writer and its tokenizers),
    so the two must stay equal. The writer's value is read from its source, so this runs without torch or tokenizers."""
    import ast
    tree = ast.parse((TEAM / "shards" / "shard_writer.py").read_text(encoding="utf-8"))
    found = [ast.literal_eval(n.value) for n in tree.body
             if isinstance(n, ast.Assign) and [getattr(t, "id", None) for t in n.targets] == ["SHARD_SPLIT"]]
    assert found == [cs.SHARD_SPLIT]


def test_a_streamed_part_is_numbered_from_its_block(tmp_path):
    """A streamed part writes into its pack's block of numbers (run_shards.py --first-shard 64 --max-shards 64; stream_v1.py
    gives a pack's second part the block 64 to 127), so its shards start at 000064."""
    rows = cs.run_map_checks(tmp_path, make_run(tmp_path, layout=((PART, (3, 2, 1)),), first=64, block=64))
    assert by_status(rows, cs.FAIL) == [] and by_status(rows, cs.NOT_CHECKED) == []
    assert "train/code-go: shards numbered from 000064 across its parts, in part order" in by_status(rows, cs.PASS)
    assert f"{PART}: no more shards than its block (max_shards)" in by_status(rows, cs.PASS)


def test_shards_numbered_off_their_block_fail(tmp_path):
    s = make_run(tmp_path, layout=((PART, (3, 2, 1)),), first=64, block=64)
    s["settings"]["first_shard"] = 128
    assert "train/code-go: shards numbered from 000128 across its parts, in part order" in by_status(
        cs.run_map_checks(tmp_path, s), cs.FAIL)


def test_a_written_part_that_lists_no_shard_fails_without_an_exception(tmp_path, capsys):
    """A summary that lists a pack's only part as written with no shard (run_shards.py lists such a part as empty or all_left_out,
    so only a broken or edited summary does) gives FAIL rows, not an IndexError from the numbering check of the pack's empty list."""
    s = make_run(tmp_path, layout=((PART, (3, 2)),))
    s["parts"][PART]["shards"] = []
    fails = by_status(cs.run_map_checks(tmp_path, s), cs.FAIL)
    assert f"{PART}: has a shard" in fails and "folder: every shard is listed in the summary" in fails
    (tmp_path / cs.SUMMARY).write_text(json.dumps(s))
    assert cs.main([str(tmp_path)]) == 1
    assert "has a shard" in capsys.readouterr().out


def test_a_part_with_more_shards_than_its_block_fails(tmp_path):
    rows = cs.run_map_checks(tmp_path, make_run(tmp_path, layout=((PART, (1, 1, 1)),), first=64, block=2))
    assert by_status(rows, cs.FAIL) == [f"{PART}: no more shards than its block (max_shards)"]


def test_an_unlisted_shard_in_the_folder_fails(tmp_path):
    def extra(s, d):
        write_shard(d, sid="code-go-train-000009")
    assert "folder: every shard is listed in the summary" in broken(tmp_path, extra)


def test_summary_counts_that_are_not_the_shards_fail(tmp_path):
    def more(s, d):
        s["parts"][PART]["shards"][0]["docs"] = 4
        s["parts"][PART]["docs"] = 7
    failed = broken(tmp_path, more)
    assert f"{PART}: code-go-train-000000 docs/tokens = its manifest" in failed


def test_a_doc_in_two_shards_fails(tmp_path):
    def dup(s, d):
        t = pq.read_table(d / "code-go-train-000001.docs.parquet").to_pydict()
        t["doc_id"][0] = "code-go-train-000000_d0"
        pq.write_table(pa.table(t), d / "code-go-train-000001.docs.parquet")
    assert "train/code-go: no doc_id in two of its shards" in broken(tmp_path, dup)


def test_a_failed_part_fails_the_run(tmp_path):
    def fail(s, d):
        s["parts"]["train/code-go/part-00002.parquet"] = {"pack_id": "code-go", "status": "failed", "reason": "x"}
        s["counts"]["failed"] = 1
    assert "run: no part failed or skipped" in broken(tmp_path, fail)


def test_a_missing_shard_fails_unless_subset(tmp_path):
    s = make_run(tmp_path)
    for f in tmp_path.glob("code-go-train-000003.*"):
        f.unlink()
    name = "train/code-go/part-00001.parquet: every listed shard is in the folder"
    assert name in by_status(cs.run_map_checks(tmp_path, s), cs.FAIL)
    rows = cs.run_map_checks(tmp_path, s, subset=True)
    assert name in by_status(rows, cs.NOT_CHECKED) and by_status(rows, cs.FAIL) == []


def test_folder_mode_exit_codes(tmp_path, capsys):
    make_run(tmp_path)
    args = [str(tmp_path), "--expect-tokenizer", "p1536", "--expect-dataset-version", "test", "--specials-from"]
    tok = tmp_path / "tokenizer.json"
    tok.write_text(json.dumps({"added_tokens": [{"id": 36, "special": True}]}))
    assert cs.main(args + [str(tok)]) == 0
    assert "4 shard(s)" in capsys.readouterr().out
    assert cs.main(args + [str(tok), "--expect-dataset-version", "corpus-v1"]) == 1


def test_a_real_rollover_run_passes(tmp_path, monkeypatch):
    """The real run_shards.py with a forced rollover (as in shards/tests/test_run_shards.py): the map passes, and so does
    every shard except what a test run cannot have (G6's baseline tokenizer, a made-up clean.py, no licence)."""
    pytest.importorskip("torch")
    import sys
    sys.path.insert(0, str(TEAM / "shards" / "tests"))
    t = pytest.importorskip("test_run_shards")
    run = t.make_run(tmp_path / "pipeline", monkeypatch, {
        ("train", "pk-a/part-00000.parquet"): t.rows("pk-a", "a0_"), ("train", "pk-a/part-00001.parquet"): t.rows("pk-a", "a1_"),
        ("heldout", "pk-a/part-00000.parquet"): t.rows("pk-a", "h0_")})
    table = tmp_path / "pack_table.json"
    table.write_text(json.dumps(t.TABLE))
    code, out, summary = t.go(run, tmp_path, table, "--pack", "pk-a", "--tokens", "40")
    assert code == 0 and summary["counts"]["shards"] > 2
    rows = cs.run_map_checks(out, summary)
    assert by_status(rows, cs.FAIL) == [] and by_status(rows, cs.NOT_CHECKED) == []
    expected = {"tokenizer_sha256 is a frozen tokenizer (p1536 or C3)", "cleaning_pipeline clean.py is a clean.py in this checkout"}
    for sid in cs.shard_ids_in(out):
        assert set(by_status(cs.run_checks(out, sid, expect_dataset_version="test"), cs.FAIL)) == expected


@pytest.mark.parametrize("extra", [("--split", "all"), ("--split", "all", "--first-shard", "64", "--max-shards", "64")])
def test_a_real_split_all_run_passes_the_map(tmp_path, monkeypatch, extra):
    """The real run_shards.py as production runs it: --split all writes the held-out part as validation shards, and a
    streamed part's --first-shard / --max-shards block moves its numbers. The map passes both."""
    pytest.importorskip("torch")
    import sys
    sys.path.insert(0, str(TEAM / "shards" / "tests"))
    t = pytest.importorskip("test_run_shards")
    run = t.make_run(tmp_path / "pipeline", monkeypatch, {
        ("train", "pk-a/part-00000.parquet"): t.rows("pk-a", "a0_"), ("train", "pk-a/part-00001.parquet"): t.rows("pk-a", "a1_"),
        ("heldout", "pk-a/part-00000.parquet"): t.rows("pk-a", "h0_")})
    table = tmp_path / "pack_table.json"
    table.write_text(json.dumps(t.TABLE))
    code, out, summary = t.go(run, tmp_path, table, "--pack", "pk-a", "--tokens", "40", *extra)
    held = summary["parts"]["heldout/pk-a/part-00000.parquet"]
    assert code == 0 and held["status"] == "written" and held["shards"][0]["shard_id"].startswith("pk-a-validation-")
    rows = cs.run_map_checks(out, summary)
    assert by_status(rows, cs.FAIL) == [] and by_status(rows, cs.NOT_CHECKED) == []


@pytest.mark.parametrize("drop,fails", [(("license", "license_source"), False), (("license_source",), True)])
def test_the_licence_fields_are_both_or_neither(tmp_path, drop, fails):
    man_path = write_shard(tmp_path)
    man = json.loads(man_path.read_text())
    for field in drop:
        del man[field]
    man_path.write_text(json.dumps(man))
    assert ("all template fields present" in by_status(cs.run_checks(tmp_path, SID), cs.FAIL)) == fails


# --- PA-005's fields (programming_language, translation_provenance, #1639) and a dictionary shard's pins

def failed_checks(tmp_path, fields=None, drop=()):
    """The FAIL checks of a good shard whose manifest has these fields set (None: null) and these dropped."""
    man_path = write_shard(tmp_path)
    man = json.loads(man_path.read_text())
    man.update(fields or {})
    for field in drop:
        del man[field]
    man_path.write_text(json.dumps(man))
    return by_status(cs.run_checks(tmp_path, SID), cs.FAIL)


@pytest.mark.parametrize("fields", [
    {"capability_lane": "english", "language": "en", "domain": "web", "programming_language": None},  # not code
    {"language": "code", "programming_language": None},  # code in more than one language
    {"translation_provenance": "translated"}])
def test_pa005_values_the_writer_writes_pass(tmp_path, fields):
    assert failed_checks(tmp_path, fields) == []


LANGUAGE_CHECK = "programming_language matches capability_lane and language"


@pytest.mark.parametrize("fields,check", [
    ({"capability_lane": "english", "programming_language": "go"}, LANGUAGE_CHECK),  # not code
    ({"programming_language": "python"}, LANGUAGE_CHECK),  # code-go
    ({"programming_language": None}, LANGUAGE_CHECK),  # code-go: only a pack in more than one language has none
    ({"language": "code", "programming_language": "go"}, LANGUAGE_CHECK),  # code in more than one language
    ({"programming_language": ""}, "no empty or placeholder values"),
    ({"translation_provenance": None}, "no empty or placeholder values"),
    ({"translation_provenance": "machine"}, "translation_provenance is native or translated")])
def test_pa005_values_the_writer_never_writes_fail(tmp_path, fields, check):
    assert check in failed_checks(tmp_path, fields)


def test_a_manifest_from_before_pa005_lacks_two_template_fields(tmp_path):
    assert failed_checks(tmp_path, drop=("programming_language", "translation_provenance")) == ["all template fields present"]


@pytest.mark.parametrize("pins,lacking", [({"dictionary_sha256": "c" * 64, "encoder_sha256": "d" * 64}, False),
                                          ({"dictionary_sha256": "c" * 64}, True), ({"encoder_sha256": "d" * 64}, True)])
def test_a_dictionary_shards_pins_are_both_or_neither(tmp_path, pins, lacking):
    """Only the manifest fields: this shard's header still holds p1536, as the fixture writes it."""
    failed = failed_checks(tmp_path, pins)
    assert ("all template fields present" in failed) == lacking
    assert "no fields outside the template" not in failed


PIN_FORM_CHECK = "dictionary_sha256 and encoder_sha256 are 64 hex characters"


@pytest.mark.parametrize("pins,fails", [({"dictionary_sha256": "c" * 64, "encoder_sha256": "d" * 64}, False),
                                        ({"dictionary_sha256": "c" * 63, "encoder_sha256": "d" * 64}, True),  # truncated
                                        ({"dictionary_sha256": "c" * 64, "encoder_sha256": "D" * 64}, True),  # not a hexdigest
                                        ({"dictionary_sha256": "c" * 64, "encoder_sha256": 7}, True)])
def test_a_dictionary_shards_pins_are_sha256_hex(tmp_path, pins, fails):
    assert (PIN_FORM_CHECK in failed_checks(tmp_path, pins)) == fails


def test_a_tokenizer_shard_has_no_pin_form_check(tmp_path):
    write_shard(tmp_path)
    assert PIN_FORM_CHECK not in [r["check"] for r in cs.run_checks(tmp_path, SID)]


TRANSLATED_ID_CHECK = "translation_provenance is translated for a translated pack id"


@pytest.mark.parametrize("fields,fails", [({"pack_id": "ind-hi-sangraha-s", "translation_provenance": "native"}, True),
                                          ({"pack_id": "en-translated-web", "translation_provenance": "native"}, True),
                                          ({"pack_id": "ind-hi-sangraha-s", "translation_provenance": "translated"}, False)])
def test_a_translated_pack_id_needs_translated(tmp_path, fields, fails):
    """pack_table.translation_provenance: an id with "translated" or a Sangraha synthetic (-sangraha-s) is translated."""
    assert (TRANSLATED_ID_CHECK in failed_checks(tmp_path, fields)) == fails


def test_a_pack_id_that_says_nothing_has_no_translated_id_check(tmp_path):
    """code-go: only the source list could make it translated, and the auditor does not read the source list."""
    write_shard(tmp_path)
    assert TRANSLATED_ID_CHECK not in [r["check"] for r in cs.run_checks(tmp_path, SID)]
