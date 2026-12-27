"""Tests for audit/check_dictionary_shard.py on held-out shards (shards/heldout_shards.py, #2107): dictionary shards that no
pipeline run wrote, so they have no quality report, cleaning record or F2 set. The shards here are made up (token ids only, no
text); the last test runs the real heldout_shards.py, once it is in the checkout.

    python -m pytest teams/01-data-a/tests/audit -q
"""
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

TEAM = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("_dictionary_shard_fixtures", Path(__file__).with_name("test_check_dictionary_shard.py"))
dfx = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dfx)
cds, cs, by_status, EOS, VOCAB = dfx.cds, dfx.cs, dfx.by_status, dfx.EOS, dfx.VOCAB

SET = "heldout_x"
SHARDS = [[[11, 131_072, EOS], [VOCAB - 1, EOS], [500_000, 32, EOS]], [[12, 13, EOS], [14, EOS]]]  # 5 documents in two shards
FIRST, SECOND = f"{SET}-validation-000000", f"{SET}-validation-000001"
SPECIALS = {"special_ids": dfx.LOW_SPECIALS}
ROW_STOPPED = "check_shard.py's checks ran to the end"


def write_heldout(d, shards=SHARDS, pin=cds.INDIC3_SHA256):
    """A held-out set as heldout_shards.py writes it: per shard the .bin, the index, docs.parquet and the manifest, and last
    the manifest list."""
    d.mkdir(parents=True, exist_ok=True)
    first, total = 0, sum(len(docs) for docs in shards)
    for n, docs in enumerate(shards):
        sid = f"{SET}-validation-{n:06d}"
        toks = np.array([t for doc in docs for t in doc], dtype="<u4")
        header = np.zeros(cs.HEADER_BYTES // 4, dtype="<i4")
        header[:3] = [cs.MAGIC, cs.VERSION, len(toks)]
        header[3:11] = np.frombuffer(bytes.fromhex(pin), dtype="<i4")
        (d / f"{sid}.bin").write_bytes(header.tobytes() + toks.tobytes())
        np.save(d / f"{sid}.idx.npy", np.concatenate([[0], np.cumsum([len(x) for x in docs])]).astype(np.int64))
        lens = [len(x) for x in docs]
        pq.write_table(pa.table({"doc_id": [f"h-{first + i}" for i in range(len(docs))], "input_row": list(range(first, first + len(docs))),
                                 "n_tokens": lens, "n_chars": lens, "n_bytes": lens, "n_raw_bytes": lens}), d / f"{sid}.docs.parquet")
        man = {"schema_version": "shard-v1", "dataset_version": SET, "shard_id": sid, "format": "brahmic_u32_v2+doc_index",
               "token_dtype": "uint32", "payload_uri": f"{sid}.bin", "payload_bytes": cs.HEADER_BYTES + 4 * len(toks),
               "index_uri": f"{sid}.idx.npy", "doc_count": len(docs), "token_count": len(toks), "eos_token_id": EOS,
               "tokenizer_sha256": cs.P1536_SHA256, "dictionary_sha256": pin, "encoder_sha256": "e" * 64, "pack_id": SET,
               "language": "mixed", "capability_lane": "heldout", "split": "validation", "heldout_input": f"{SET}.jsonl",
               "heldout_input_sha256": "a" * 64, "heldout_docs": total, "sample_metadata_uri": f"{sid}.docs.parquet",
               "created_by": "2" * 40}
        (d / f"{sid}.json").write_text(json.dumps(man))
        seal(d, sid)
        first += len(docs)
    return d


def seal(d, sid, **fields):
    """Set the manifest's fields, give it its files' sha256, and write the manifest list again, so only the check under test
    can fail."""
    path = d / f"{sid}.json"
    man = {**json.loads(path.read_text()), **fields}
    for name in ("payload", "index", "sample_metadata"):
        man[f"{name}_sha256"] = dfx._sha(d / man[f"{name}_uri"])
    path.write_text(json.dumps({k: v for k, v in man.items() if v is not dfx.DELETE}))
    write_list(d)


def write_list(d):
    listed = [{"path": p.name, "sha256": dfx._sha(p)} for p in sorted(d.glob(f"{SET}-validation-??????.json"))]
    (d / cds.HELDOUT_LIST).write_text(json.dumps(listed))


def edit_docs(d, sid, **columns):
    table = pq.read_table(d / f"{sid}.docs.parquet").to_pydict()
    pq.write_table(pa.table({**table, **columns}), d / f"{sid}.docs.parquet")
    seal(d, sid)


def audit(d, *options):
    """(exit code, the --json report) of the command line on the folder."""
    report = d.parent / f"{d.name}-report.json"
    return cds.main([str(d), "--json", str(report), *options]), json.loads(report.read_text())


def failed(report):
    rows = [r for s in report["shards"].values() for r in s["checks"]] + report["heldout_set"]["checks"]
    return by_status(rows, cs.FAIL)


# --- good shards

def test_a_heldout_shard_passes_every_check(tmp_path):
    write_heldout(tmp_path)
    for sid in (FIRST, SECOND):
        rows = cds.run_checks(tmp_path, sid, require_files=True, **SPECIALS)
        assert by_status(rows, cs.FAIL) == by_status(rows, cs.NOT_CHECKED) == []
        assert set(dfx.DICT_ROWS) | {cds.PIN_FROZEN} <= set(by_status(rows, cs.PASS))  # the dictionary rows are still there
        assert len({r["check"] for r in rows}) == len(rows)
        assert {f"payload_sha256 ({sid}.bin)", f"index_sha256 ({sid}.idx.npy)", f"sample_metadata_sha256 ({sid}.docs.parquet)"} <= {
            r["check"] for r in rows}


def test_a_heldout_folder_passes_and_says_what_it_leaves_out(tmp_path, capsys):
    d = write_heldout(tmp_path / "set")
    code, report = audit(d, "--specials-from", str(specials_file(tmp_path)))
    out = capsys.readouterr().out
    assert code == 0 and report["counts"][cs.FAIL] == report["counts"][cs.NOT_CHECKED] == 0
    assert list(report["shards"]) == [FIRST, SECOND] and report["heldout_set"]["counts"][cs.PASS] == 4
    assert out.count(cds.HELDOUT_NOTE) == 2 and "map" not in out
    assert cds.main([str(d), FIRST, "--specials-from", str(tmp_path / "tokenizer.json")]) == 0
    assert cds.HELDOUT_NOTE in capsys.readouterr().out


def specials_file(folder):
    path = folder / "tokenizer.json"
    path.write_text(json.dumps({"added_tokens": [{"id": i, "special": True} for i in dfx.LOW_SPECIALS]}))
    return path


def test_the_dataset_version_is_the_sets_unless_one_is_given(tmp_path):
    write_heldout(tmp_path)
    assert by_status(cds.run_checks(tmp_path, FIRST, expect_dataset_version="corpus-v1"), cs.FAIL) == ["dataset_version is corpus-v1"]
    assert by_status(cds.run_checks(tmp_path, FIRST, expect_tokenizer=cs.P1536_SHA256), cs.FAIL) == []
    assert by_status(cds.run_checks(tmp_path, FIRST, expect_tokenizer=cs.C3_SHA256), cs.FAIL) == ["tokenizer_sha256 is C3"]


# --- which shards are held-out shards

def test_a_pipeline_shard_with_the_heldout_field_is_still_checked_as_a_pipeline_shard(tmp_path):
    dfx.write_dictionary_shard(tmp_path)
    before = cds.run_checks(tmp_path, dfx.SID)
    dfx.edit_manifest(tmp_path, heldout_input_sha256="a" * 64)
    after = cds.run_checks(tmp_path, dfx.SID)
    assert [r["check"] for r in after] == [r["check"] for r in before]
    assert any(r["check"].startswith("quality_report_sha256") for r in after)
    assert dfx.OUTSIDE in by_status(after, cs.FAIL)


def test_a_pipeline_shard_with_no_quality_report_still_fails(tmp_path):
    dfx.write_dictionary_shard(tmp_path)
    dfx.edit_manifest(tmp_path, quality_report_uri=dfx.DELETE)
    fails = by_status(cds.run_checks(tmp_path, dfx.SID), cs.FAIL)
    assert ROW_STOPPED in fails or "all template fields present" in fails


def test_a_folder_with_both_kinds_checks_the_set_and_the_map(tmp_path, capsys):
    d = write_heldout(tmp_path / "both")
    dfx.write_dictionary_shard(d)
    _, report = audit(d)
    assert report["heldout_set"]["counts"][cs.PASS] == 4
    assert f"map: NOT CHECKED, no {cs.SUMMARY}" in capsys.readouterr().out


# --- one fault at a time in a shard

@pytest.mark.parametrize("fields,check", [
    ({"split": "train"}, "split is validation"),
    ({"schema_version": "shard-v0"}, "schema_version"),
    ({"format": "other"}, "format"),
    ({"token_dtype": "uint16"}, "token_dtype"),
    ({"dataset_version": "corpus-v1"}, f"dataset_version is {SET}"),
    ({"created_by": "5255556"}, "created_by is a full git commit hash"),
    ({"language": ""}, "no empty or placeholder values"),
    ({"shard_id": SECOND}, "shard_id = <pack_id>-validation-<6 digits>"),
    ({"heldout_input_sha256": "not a sha"}, "dictionary_sha256, encoder_sha256 and heldout_input_sha256 are 64 hex characters"),
    ({"capability_lane": dfx.DELETE}, "all held-out manifest fields present"),
    ({"domain": "web"}, "no fields outside the held-out manifest"),
    ({"payload_bytes": 5}, "payload_bytes = 1024 + 4 x token_count"),
    ({"heldout_docs": 2}, "token_count, doc_count and heldout_docs are counts, doc_count <= heldout_docs"),
    ({"doc_count": "3"}, "token_count, doc_count and heldout_docs are counts, doc_count <= heldout_docs"),
    ({"doc_count": 4}, "index length = doc_count + 1"),
    ({"token_count": 9}, "index ends at token_count"),
    ({"token_count": 2**26 + 1}, "shard within 2^26 tokens, or one document"),
    ({"eos_token_id": 36}, cds.EOS_ROW),
], ids=lambda v: next(iter(v)) if isinstance(v, dict) else "")
def test_a_wrong_manifest_value_fails(tmp_path, fields, check):
    write_heldout(tmp_path)
    seal(tmp_path, FIRST, **fields)
    assert check in by_status(cds.run_checks(tmp_path, FIRST), cs.FAIL)


@pytest.mark.parametrize("name,suffix", [("payload", ".bin"), ("index", ".idx.npy"), ("sample_metadata", ".docs.parquet")])
def test_a_changed_or_missing_file_fails(tmp_path, name, suffix):
    d = write_heldout(tmp_path / "set")
    path, check = d / f"{FIRST}{suffix}", f"{name}_sha256 ({FIRST}{suffix})"
    raw = path.read_bytes()
    path.write_bytes(raw + b"\0")
    assert check in by_status(cds.run_checks(d, FIRST), cs.FAIL)
    path.unlink()
    assert check in by_status(cds.run_checks(d, FIRST), cs.NOT_CHECKED)  # one shard of a partial bundle, as check_shard.py
    code, report = audit(d)
    assert code == 1 and check in failed(report)  # a folder must hold every file its manifests name


@pytest.mark.parametrize("columns,check", [
    ({"input_row": [0, 2, 1]}, "docs.parquet input_row: consecutive lines of the set"),
    ({"input_row": [3, 4, 5]}, "docs.parquet input_row: consecutive lines of the set"),
    ({"doc_id": ["h-0", "h-1", "h-0"]}, "docs.parquet doc_ids unique"),
    ({"n_tokens": [3, 3, 2]}, "docs.parquet n_tokens = index lengths"),
], ids=["lines out of order", "a line past the set", "a repeated id", "other lengths"])
def test_a_wrong_docs_parquet_fails(tmp_path, columns, check):
    write_heldout(tmp_path)
    edit_docs(tmp_path, FIRST, **columns)
    assert by_status(cds.run_checks(tmp_path, FIRST), cs.FAIL) == [check]


def test_a_wrong_index_or_header_fails(tmp_path):
    write_heldout(tmp_path)
    np.save(tmp_path / f"{FIRST}.idx.npy", np.array([0, 3, 4, 8], dtype=np.int64))  # the second document is one token
    seal(tmp_path, FIRST)
    assert "every document has >= 2 tokens (text + EOS)" in by_status(cds.run_checks(tmp_path, FIRST), cs.FAIL)
    path = tmp_path / f"{SECOND}.bin"
    good = path.read_bytes()
    for slot, check in ((2, ".bin header magic, version and token count"), (11, ".bin header slots 11-255 are zeros")):
        raw = bytearray(good)
        raw[4 * slot] ^= 1
        path.write_bytes(bytes(raw))
        seal(tmp_path, SECOND)
        assert by_status(cds.run_checks(tmp_path, SECOND), cs.FAIL) == [check]


@pytest.mark.parametrize("docs,check", [([[11, VOCAB, EOS]], cds.ID_ROW), ([[11, EOS, 12, EOS]], cds.SPECIAL_ROW),
                                        ([[11, 12]], "every document ends with EOS")])
def test_the_dictionary_rows_still_catch_a_bad_id(tmp_path, docs, check):
    write_heldout(tmp_path, shards=[docs])
    assert by_status(cds.run_checks(tmp_path, FIRST), cs.FAIL) == [check]


# --- the whole set

def test_the_set_must_be_whole(tmp_path):
    lists = "heldout_manifests.json lists every shard's manifest and its sha256"
    numbers, lines = "the shards are numbered from 000000 with no gap", "every line of the set is written once, in file order"
    d = write_heldout(tmp_path / "no list")
    (d / cds.HELDOUT_LIST).unlink()
    assert failed(audit(d)[1]) == [lists]

    d = write_heldout(tmp_path / "a stale list")
    man = json.loads((d / f"{SECOND}.json").read_text())
    (d / f"{SECOND}.json").write_text(json.dumps(man, indent=1))
    assert failed(audit(d)[1]) == [lists]

    d = write_heldout(tmp_path / "the last shard is gone")
    for p in d.glob(f"{SECOND}*"):
        p.unlink()
    assert failed(audit(d)[1]) == [lists, lines]
    code, report = audit(d, "--subset")  # said to be a part of the set: what it cannot show is NOT CHECKED
    assert code == 0 and by_status(report["heldout_set"]["checks"], cs.NOT_CHECKED) == [numbers, lines]

    d = write_heldout(tmp_path / "the first shard is gone")
    for p in d.glob(f"{FIRST}*"):
        p.unlink()
    write_list(d)
    assert failed(audit(d)[1]) == [numbers, lines]


def test_the_shards_must_be_of_one_set(tmp_path):
    d = write_heldout(tmp_path / "set")
    seal(d, SECOND, heldout_input_sha256="b" * 64)
    code, report = audit(d)
    assert code == 1 and failed(report) == ["one set, input file, dictionary and encoder in every shard"]


# --- the real writer

@pytest.mark.skipif(not (TEAM / "shards" / "heldout_shards.py").is_file(), reason="shards/heldout_shards.py comes with #2107")
@pytest.mark.skipif(os.name == "nt", reason="the fake encoder is a shell script here")
def test_the_set_heldout_shards_writes_passes(tmp_path, monkeypatch, capsys):
    pytest.importorskip("tokenizers")
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(TEAM / "shards" / "tests"))
    import test_heldout_shards as hst
    monkeypatch.delenv("FAKE_ENC", raising=False)
    dic = hst.si.make(tmp_path / "dictionary", n_words=20, dup_rows=3)
    dic.program = hst.si.executable_encoder(tmp_path)
    out = tmp_path / "out"
    hst.hs.main(hst.argv(dic, hst.write_set(tmp_path), out, extra=["--tokens", "80"]))
    man = json.loads(next(iter(sorted(out.glob("*-validation-??????.json")))).read_text())
    assert set(man) == set(cds.HELDOUT_FIELDS)  # the writer's fields are the auditor's
    code, report = audit(out, "--dictionary", str(dic.package))
    assert code == 0 and failed(report) == [] and report["counts"][cs.NOT_CHECKED] == 0
    assert len(report["shards"]) > 1 and cds.HELDOUT_NOTE in capsys.readouterr().out
