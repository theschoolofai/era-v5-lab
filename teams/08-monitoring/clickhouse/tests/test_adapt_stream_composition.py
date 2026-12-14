"""Tests for the streamed-store composition adapter (`adapt_stream_composition.py`).

Stores are written in stream_v1's committed layout: done/<part>.json lists its outputs (key, bytes, sha256) and carries
the counts; shard manifests are shard-v1 (pack_id, split, shard_id, doc_count, token_count, domain, language,
dataset_version). One test builds the done marker's counts with stream_v1's own done_record."""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import pytest

from clickhouse import adapt_stream_composition as asc

REPO = Path(__file__).resolve().parents[4]
PACKS = {"_note": "test table", "packs": {
    "en-fineweb-edu": {"domain": "english", "language": "en", "lane": "english"},
    "ind-hi-fw2": {"domain": "indic", "language": "hi", "lane": "indic"},
    "ind-sa-fw2": {"domain": "indic", "language": "sa", "lane": "indic"}}}


def shard(sid, pack, split, tokens, docs, version="corpus-v1"):
    info = PACKS["packs"].get(pack, {"domain": "other", "language": "xx"})
    return {"schema_version": "shard-v1", "dataset_version": version, "shard_id": sid, "pack_id": pack, "split": split,
            "doc_count": docs, "token_count": tokens, "domain": info["domain"], "language": info["language"]}


def publish(store, part, files, counts):
    """Put `files` ({relative name: dict}) under out/<part>/run-001/ and write the done marker that lists them."""
    outs = []
    for name, d in files.items():
        key = f"out/{part}/run-001/{name}"
        raw = json.dumps(d).encode()
        (store / key).parent.mkdir(parents=True, exist_ok=True)
        (store / key).write_bytes(raw)
        outs.append({"key": key, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()})
    (store / "done").mkdir(parents=True, exist_ok=True)
    (store / "done" / f"{part}.json").write_text(json.dumps({"part": part, "outputs": outs, "counts": counts}))


def commit(store, part, rows_raw, rows_clean, shards):
    files = {f"shards/{s['shard_id']}.json": s for s in shards}
    files[f"parts/train/x/{part}.json"] = {"schema": "part-provenance-v1",
                                           "clean": {"summary": {"input_rows": rows_raw, "output_rows": rows_clean}}}
    counts = {"shards": len(shards), "docs": sum(s["doc_count"] for s in shards), "tokens": sum(s["token_count"] for s in shards),
              "rows_raw": rows_raw, "rows_clean": rows_clean}
    publish(store, part, files, counts)


@pytest.fixture
def store(tmp_path):
    s = tmp_path / "corpus" / "shared"
    commit(s, "en-fineweb-edu--a.parquet", 100, 90, [shard("en-fineweb-edu-train-000000", "en-fineweb-edu", "train", 5000, 88)])
    commit(s, "en-fineweb-edu--b.parquet", 50, 40, [shard("en-fineweb-edu-train-000064", "en-fineweb-edu", "train", 2000, 40)])
    commit(s, "ind-hi-fw2--c.parquet", 200, 150, [shard("ind-hi-fw2-train-000000", "ind-hi-fw2", "train", 9000, 150),
                                                   shard("ind-hi-fw2-train-000001", "ind-hi-fw2", "train", 1000, 0)])
    commit(s, "ind-hi-fw2--v.parquet", 10, 9, [shard("ind-hi-fw2-validation-000000", "ind-hi-fw2", "validation", 300, 9)])
    return s


def queue_of(store):
    return [{"part": p.stem, "split": "train"} for p in sorted((store / "done").glob("*.json"))]


def test_one_train_row_per_pack_summed_over_parts(store):
    rows, info = asc.adapt(store, PACKS, "rehearsal-x")
    by = {r["pack_id"]: r for r in rows}
    assert set(by) == {"en-fineweb-edu", "ind-hi-fw2"}
    assert (by["en-fineweb-edu"]["docs_in"], by["en-fineweb-edu"]["docs_kept"], by["en-fineweb-edu"]["token_count"]) == (150, 130, 7000)
    assert by["en-fineweb-edu"]["drop_rate_pct"] == round(20 / 150 * 100, 4)
    assert (by["ind-hi-fw2"]["docs_in"], by["ind-hi-fw2"]["docs_kept"], by["ind-hi-fw2"]["token_count"]) == (200, 150, 10000)
    assert (by["ind-hi-fw2"]["domain"], by["ind-hi-fw2"]["language"], by["ind-hi-fw2"]["stage"]) == ("indic", "hi", "train")
    assert all(r["dataset_version"] == "rehearsal-x" for r in rows)
    assert info == {"other_splits": {"validation": 1}, "manifest_dataset_version": "corpus-v1"}


def test_main_dry_run_prints_the_rows_and_the_two_labels(store, tmp_path, capsys):
    pt = tmp_path / "pt.json"
    pt.write_text(json.dumps(PACKS))
    assert asc.main(["--store", str(store), "--pack-table", str(pt), "--dataset-version", "rehearsal-x", "--dry-run"]) == 0
    out, err = capsys.readouterr()
    assert [json.loads(line)["pack_id"] for line in out.splitlines()] == ["en-fineweb-edu", "ind-hi-fw2"]
    assert "label 'rehearsal-x'" in err and "dataset_version 'corpus-v1'" in err and "{'validation': 1}" in err


def test_main_refuses_with_exit_2_and_loads_nothing(store, tmp_path, capsys):
    pt = tmp_path / "pt.json"
    pt.write_text(json.dumps({"packs": {}}))
    assert asc.main(["--store", str(store), "--pack-table", str(pt), "--dataset-version", "x", "--url", "http://127.0.0.1:9"]) == 2
    assert "refused: pack en-fineweb-edu: missing from the pack table" in capsys.readouterr().err


def test_a_marker_without_clean_counts_is_refused(store):
    publish(store, "en-fineweb-edu--old.parquet", {"shards/x.json": shard("en-fineweb-edu-train-000128", "en-fineweb-edu", "train", 10, 1)},
            {"shards": 1, "docs": 1, "tokens": 10})
    with pytest.raises(asc.CompositionError, match="no rows_raw / rows_clean"):
        asc.adapt(store, PACKS, "v")


def test_counts_that_do_not_add_up_are_refused(tmp_path):
    s = tmp_path / "s"
    commit(s, "en-fineweb-edu--a.parquet", 10, 20, [shard("en-fineweb-edu-train-000000", "en-fineweb-edu", "train", 5, 1)])
    with pytest.raises(asc.CompositionError, match="above rows_raw"):
        asc.adapt(s, PACKS, "v")
    s2 = tmp_path / "s2"
    commit(s2, "en-fineweb-edu--a.parquet", 10, 5, [shard("en-fineweb-edu-train-000000", "en-fineweb-edu", "train", 5, 6)])
    with pytest.raises(asc.CompositionError, match="more than the 5 the cleaner kept"):
        asc.adapt(s2, PACKS, "v")


def test_a_changed_manifest_is_refused_through_the_token_ledger_reader(store):
    victim = next((store / "out").rglob("en-fineweb-edu-train-000000.json"))
    victim.write_text(victim.read_text().replace("5000", "5001"))     # same size, another sha256 than the done marker lists
    with pytest.raises(asc.CompositionError, match="store:"):
        asc.adapt(store, PACKS, "v")


def test_the_pack_table_must_have_the_pack_and_match_the_shards(store):
    with pytest.raises(asc.CompositionError, match="missing from the pack table"):
        asc.adapt(store, {"packs": {"en-fineweb-edu": PACKS["packs"]["en-fineweb-edu"]}}, "v")
    other = json.loads(json.dumps(PACKS))
    other["packs"]["ind-hi-fw2"]["language"] = "mr"
    with pytest.raises(asc.CompositionError, match="pass the table the shards were written with"):
        asc.adapt(store, other, "v")


def test_a_store_with_two_dataset_versions_is_refused(store):
    commit(store, "en-fineweb-edu--c.parquet", 5, 5, [shard("en-fineweb-edu-train-000192", "en-fineweb-edu", "train", 10, 5, version="corpus-v2")])
    with pytest.raises(asc.CompositionError, match="mixes dataset versions"):
        asc.adapt(store, PACKS, "v")


def test_queue_coverage(store):
    q = queue_of(store)
    asc.adapt(store, PACKS, "v", queue=q)
    with pytest.raises(asc.CompositionError, match="1 queued part"):
        asc.adapt(store, PACKS, "v", queue=q + [{"part": "en-fineweb-edu--z.parquet", "split": "train"}])
    with pytest.raises(asc.CompositionError, match="1 done part"):
        asc.adapt(store, PACKS, "v", queue=q[1:])


def test_a_part_with_no_shards_takes_its_split_from_the_queue(store):
    commit(store, "en-fineweb-edu--empty.parquet", 5, 0, [])
    with pytest.raises(asc.CompositionError, match="split cannot be told"):
        asc.adapt(store, PACKS, "v")
    rows, _ = asc.adapt(store, PACKS, "v", queue=queue_of(store))
    assert {r["pack_id"]: r for r in rows}["en-fineweb-edu"]["docs_in"] == 155


def test_the_finish_receipt_must_be_complete_for_this_store_and_queue(store):
    q = queue_of(store)
    good = {"status": "complete", "config": {"store": str(store)}, "queue_parts": len(q)}
    asc.adapt(store, PACKS, "v", queue=q, receipt=good)
    for bad, msg in ((dict(good, status="failed"), "not 'complete'"), (dict(good, config={"store": "/elsewhere"}), "for store"),
                     (dict(good, config={}), "names no store"), (dict(good, queue_parts=99), "counts 99 queued parts")):
        with pytest.raises(asc.CompositionError, match=msg):
            asc.adapt(store, PACKS, "v", queue=q, receipt=bad)


def test_the_counts_come_from_stream_v1_done_record(tmp_path):
    """The marker's counts are made by stream_v1.done_record from the manifests run_shards.py writes, as a worker does."""
    sys.path.insert(0, str(REPO / "teams" / "02-data-b" / "pipeline"))
    import stream_v1 as sv
    tok, dic, enc, cpl, cln, cfg = ("a" * 64, "b" * 64, "c" * 64, "d" * 64, "e" * 64, "f" * 64)
    pins = {"tokenizer_sha256": tok, "dictionary_sha256": dic, "cleaning_pipeline_sha256": cpl, "decontam_set_sha256": ""}
    files = {"shards/ind-sa-fw2-train-000000.json": dict(shard("ind-sa-fw2-train-000000", "ind-sa-fw2", "train", 40, 3), **pins),
             "shards/ind-sa-fw2-train-000001.json": dict(shard("ind-sa-fw2-train-000001", "ind-sa-fw2", "train", 25, 2), **pins),
             "parts/train/ind-sa-fw2/part-00000.parquet.json": {
                 "schema": "part-provenance-v1", "tokenizer_sha256": tok, "dictionary_sha256": dic, "encoder_sha256": enc,
                 "cleaning_pipeline_sha256": cpl, "clean": {"clean_py_sha256": cln, "config_sha256": cfg,
                                                            "summary": {"input_rows": 7, "output_rows": 5}},
                 "f2": {"status": "not run by decision", "set_sha256": ""}}}
    out = tmp_path / "stage_out"
    for name, d in files.items():
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        (out / name).write_text(json.dumps(d))
    rec = sv.done_record(out, "1" * 40)
    assert rec["counts"] == {"shards": 2, "docs": 5, "tokens": 65, "rows_raw": 7, "rows_clean": 5}
    store = tmp_path / "corpus" / "shared"
    publish(store, "ind-sa-fw2--data__san_Deva__train__000_00000.parquet", files, rec["counts"])
    rows, info = asc.adapt(store, PACKS, "e2e-rehearsal")
    assert [(r["pack_id"], r["docs_in"], r["docs_kept"], r["token_count"]) for r in rows] == [("ind-sa-fw2", 7, 5, 65)]
    assert info["manifest_dataset_version"] == "corpus-v1"


def test_the_real_pack_table_has_domain_and_language_for_every_pack():
    real = json.loads((REPO / "teams" / "01-data-a" / "shards" / "pack_table.json").read_text(encoding="utf-8"))
    packs = {k: v for k, v in real.get("packs", real).items() if not k.startswith("_")}
    assert packs and all(v.get("domain") and v.get("language") for v in packs.values())
