"""Tests for pipeline/attribution_v1.py: a made-up shard folder, raw packs and reconcile summary (no real data)."""
import hashlib
import json
import sys
from pathlib import Path

import pytest

pa = pytest.importorskip("pyarrow")
import pyarrow.parquet as pq  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import attribution_v1 as av  # noqa: E402

SHARDS = {"code-go-train-000000": ("code-go", "train", ["g1", "g2", "g3"]),
          "code-go-validation-000000": ("code-go", "validation", ["g9"]),
          "ind-hi-indiccorp-train-000000": ("ind-hi-indiccorp", "train", ["h1", "h2"])}
RAW = {"code-go": [("g1", "org/repo/a.go"), ("g2", "org/repo/b.go"), ("g3", "org/repo/c.go"), ("g4", "x"), ("g9", "v.go")],
       "ind-hi-indiccorp": [("h1", None), ("h2", None)]}
SOURCE = {"code-go": "bigcode/starcoderdata", "ind-hi-indiccorp": "ai4bharat/IndicCorpV2"}
APPROVED = {"name": "test-scope", "source_policy": {"commit": "e" * 40, "file": "licence_table.md"},
            "packs": [{"pack_id": "code-go", "source": "bigcode/starcoderdata", "source_revision": None,
                       "license": "other (attribution required)", "license_source": "licence_table.md@eee (Stage 0)"},
                      {"pack_id": "ind-hi-indiccorp", "source": "ai4bharat/IndicCorpV2", "source_revision": "r1",
                       "license": "CC-BY-4.0", "license_source": "licence_table.md@eee (Stage 0)"}]}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def world(tmp_path, shards=SHARDS, raw=RAW, extra_raw=None, reconcile_change=None, pack_column=True, sources=SOURCE):
    s, r = tmp_path / "shards", tmp_path / "raw"
    s.mkdir(parents=True)
    parts = {}
    for sid, (pack, split, ids) in shards.items():
        dmap = s / f"{sid}.docs.parquet"
        pq.write_table(pa.table({"doc_id": ids, "n_tokens": [1] * len(ids)}), dmap)
        (s / f"{sid}.json").write_text(json.dumps({"schema_version": "shard-v1", "shard_id": sid, "pack_id": pack,
                                                    "split": split, "doc_count": len(ids),
                                                    "sample_metadata_sha256": sha(dmap)}))
        folder = "train" if split == "train" else "heldout"
        parts[f"{folder}/{pack}/{sid}.parquet"] = {"pack_id": pack, "status": "written", "shards": [{"shard_id": sid}]}
    (s / "shards_summary.json").write_text(json.dumps({"run_id": "test-run", "settings": {"dataset_version": "sample"},
                                                       "cleaning_pipeline_sha256": "c" * 64, "parts": parts}))
    for pack, rows in raw.items():
        p = r / pack / "Part_1" / "part-00000.parquet"
        p.parent.mkdir(parents=True)
        cols = {"doc_id": [d for d, _ in rows], "text": ["t"] * len(rows), "url": [u for _, u in rows],
                "source": [sources[pack]] * len(rows)}
        if pack_column:
            cols["pack_id"] = [pack] * len(rows)
        pq.write_table(pa.table(cols), p)
    for i, (pack, d, url) in enumerate(extra_raw or []):
        p = r / pack / f"extra-{i}.parquet"
        pq.write_table(pa.table({"doc_id": [d], "url": [url], "source": [SOURCE[pack]], "pack_id": [pack]}), p)
    by_pack = {}
    for sid, (pack, split, ids) in shards.items():
        by_pack.setdefault(pack, {}).setdefault("train" if split == "train" else "heldout", {"in_shard": 0})
        by_pack[pack]["train" if split == "train" else "heldout"]["in_shard"] += len(ids)
    n = sum(len(v[2]) for v in shards.values())
    rec = {"ok": True, "ledger_rows": n + 2, "kept": n + 1, "in_shards": n,
           "totals": {"in_shard": n, "left_out:secret": 1}, "by_pack": by_pack}
    rec["inputs"] = {"shard_files": {p.name: sha(p) for p in s.iterdir()}}
    rec["run_id"] = "test-run"
    rec.update(reconcile_change or {})
    inventory = {"shards": [{"path": p.relative_to(r).as_posix(),
                              "pack_id": p.relative_to(r).parts[0],
                              "rows": pq.ParquetFile(p).metadata.num_rows, "sha256": sha(p)}
                             for p in sorted(r.rglob("*.parquet"))]}
    (tmp_path / "raw_inventory.json").write_text(json.dumps(inventory))
    (tmp_path / "reconcile_summary.json").write_text(json.dumps(rec))
    (tmp_path / "approved_inputs.json").write_text(json.dumps(APPROVED))
    return s, r, tmp_path / "reconcile_summary.json"


def run(tmp_path, approved=None, **kw):
    s, r, rec = world(tmp_path, **kw)
    if approved is not None:
        (tmp_path / "approved_inputs.json").write_text(json.dumps(approved))
    out = av.REPO / "out" / f"attr_test_{tmp_path.name}"
    code = av.main(["--expected-run-id", "test-run", "--raw-inventory", str(tmp_path / "raw_inventory.json"),"--shards", str(s), "--raw", str(r), "--reconcile", str(rec), "--out", str(out),
                    "--approved-inputs", str(tmp_path / "approved_inputs.json")])
    return code, json.loads((out / "attribution_summary.json").read_text()), out


@pytest.fixture(autouse=True)
def _clean(tmp_path):
    yield
    import shutil
    shutil.rmtree(av.REPO / "out" / f"attr_test_{tmp_path.name}", ignore_errors=True)


def test_complete_table(tmp_path):
    code, s, out = run(tmp_path)
    assert code == 0 and s["complete"]
    t = pq.read_table(out / "attribution_v1.parquet").to_pydict()
    assert t["doc_id"] == ["g1", "g2", "g3", "g9", "h1", "h2"]          # written documents only: g4 is not in a shard
    assert t["url"][:3] == ["org/repo/a.go", "org/repo/b.go", "org/repo/c.go"]
    assert set(t) == {"doc_id", "pack_id", "url", "source", "dataset", "dataset_revision", "licence", "licence_source"}
    assert t["url"][4:] == ["not in source data"] * 2                    # TSAI 30 Nov: never built or guessed
    assert t["dataset"][0] == "bigcode/starcoderdata" and t["dataset_revision"][:4] == ["not in source data"] * 4  # TSAI 1 Dec ruling
    assert t["dataset_revision"][4] == "r1" and t["licence"][4] == "CC-BY-4.0"
    assert s["by_split"] == {"train": 5, "validation": 1}
    assert s["by_pack"]["ind-hi-indiccorp"] == {"documents": 2, "url_not_in_source": 2} and s["url_not_in_source"] == 2
    assert s["approved_inputs"]["dataset_revision_null"] == ["code-go"] and s["no_source"] == 0
    assert s["approved_inputs"]["file_sha256_lf"] == sha(tmp_path / "approved_inputs.json")
    assert s["reconcile"]["left_out_by_writer"] == {"left_out:secret": 1}
    assert s["file"]["sha256"] == sha(out / "attribution_v1.parquet") and s["run"]["run_id"] == "test-run"
    assert s["builder_sha256"] == sha(Path(av.__file__))


def test_a_written_document_without_a_raw_row_is_not_complete(tmp_path):
    raw = {**RAW, "code-go": [r for r in RAW["code-go"] if r[0] != "g2"]}
    code, s, out = run(tmp_path, raw=raw)
    assert code == 1 and not s["complete"] and s["join"]["missing_first"] == [{"pack_id": "code-go", "doc_id": "g2"}]
    assert not (out / "attribution_v1.parquet").exists() and s["file"] is None


def test_two_raw_rows_that_disagree_are_a_conflict(tmp_path):
    code, s, _ = run(tmp_path, extra_raw=[("code-go", "g1", "other/repo/a.go")])
    assert code == 1 and s["join"]["conflict"] == 1


def test_two_identical_raw_rows_fail(tmp_path):
    code, s, _ = run(tmp_path, extra_raw=[("code-go", "g1", "org/repo/a.go")])
    assert code == 1 and s["join"]["duplicate_identical"] == 1 and s["rows"] == 6


def test_raw_without_a_pack_column_uses_the_pack_folder(tmp_path):
    code, s, _ = run(tmp_path, pack_column=False)
    assert code == 0 and s["rows"] == 6


@pytest.mark.parametrize("change", [{"in_shards": 99}, {"ok": False},
                                    {"by_pack": {"code-go": {"train": {"in_shard": 2}, "heldout": {"in_shard": 1}},
                                                 "ind-hi-indiccorp": {"train": {"in_shard": 3}}}}])
def test_reconcile_must_agree(tmp_path, change):
    code, s, _ = run(tmp_path, reconcile_change=change)
    assert code == 1 and not s["complete"]


def test_a_document_map_off_its_manifest_stops(tmp_path):
    s, r, rec = world(tmp_path)
    pq.write_table(pa.table({"doc_id": ["g1", "g2", "gX"], "n_tokens": [1, 1, 1]}), s / "code-go-train-000000.docs.parquet")
    with pytest.raises(SystemExit, match="sample_metadata_sha256"):
        av.main(["--raw-inventory", str(tmp_path / "raw_inventory.json"), "--reconcile", str(rec), "--shards", str(s), "--raw", str(r), "--out", str(av.REPO / "out" / f"attr_test_{tmp_path.name}")])


def test_a_document_written_twice_stops(tmp_path):
    shards = {**SHARDS, "code-go-train-000001": ("code-go", "train", ["g1"])}
    s, r, rec = world(tmp_path, shards=shards)
    with pytest.raises(SystemExit, match="written twice"):
        av.main(["--raw-inventory", str(tmp_path / "raw_inventory.json"), "--reconcile", str(rec), "--shards", str(s), "--raw", str(r), "--out", str(av.REPO / "out" / f"attr_test_{tmp_path.name}")])


def test_out_must_be_inside_out(tmp_path):
    s, r, rec = world(tmp_path)
    with pytest.raises(SystemExit, match="inside the repository's out/"):
        av.main(["--raw-inventory", str(tmp_path / "raw_inventory.json"), "--reconcile", str(rec), "--shards", str(s), "--raw", str(r), "--out", str(tmp_path / "x")])


def test_a_document_without_a_source_is_not_complete(tmp_path):
    code, s, _ = run(tmp_path, sources={**SOURCE, "ind-hi-indiccorp": None})
    assert code == 1 and not s["complete"] and s["no_source"] == 2


def test_a_written_pack_missing_from_the_approved_inputs_stops(tmp_path):
    with pytest.raises(SystemExit, match="not in approved_inputs.json"):
        run(tmp_path, approved={**APPROVED, "packs": APPROVED["packs"][:1]})


@pytest.mark.parametrize("field", ["source", "license", "license_source"])
@pytest.mark.parametrize("value", [None, "", "   "])
def test_required_credit_metadata(tmp_path, field, value):
    import copy
    approved = copy.deepcopy(APPROVED)
    approved["packs"][0][field] = value
    with pytest.raises(SystemExit, match="missing required credit field"):
        run(tmp_path, approved=approved)
    out = av.REPO / "out" / f"attr_test_{tmp_path.name}"
    assert not (out / "attribution_v1.parquet").exists()
    assert not json.loads((out / "attribution_summary.json").read_text())["complete"]


def test_duplicate_pack_definition(tmp_path):
    with pytest.raises(SystemExit, match="duplicate pack definition"):
        run(tmp_path, approved={**APPROVED, "packs": APPROVED["packs"] + APPROVED["packs"][:1]})


@pytest.mark.parametrize("change", [{"run_id": "other"}, {"inputs": {}},
                                    {"inputs": {"shard_files": {"shards_summary.json": "0" * 64}}}])
def test_reconcile_identity_is_required(tmp_path, change):
    with pytest.raises(SystemExit, match="reconcile"):
        run(tmp_path, reconcile_change=change)


def direct_build(tmp_path, **kwargs):
    kwargs.setdefault("expected_run_id", "test-run")
    return av.build(tmp_path / "shards", tmp_path / "raw", tmp_path / "result",
                    tmp_path / "reconcile_summary.json", tmp_path / "approved_inputs.json",
                    tmp_path / "raw_inventory.json", **kwargs)


@pytest.mark.parametrize("run_id", ["test-run", "other-run", None])
def test_production_default_rejects_wrong_or_missing_run(tmp_path, run_id, monkeypatch):
    shards, raw, rec = world(tmp_path)
    summary_path = shards / "shards_summary.json"
    summary = json.loads(summary_path.read_text())
    summary["run_id"] = run_id
    summary_path.write_text(json.dumps(summary))
    # Keep reconciliation self-consistent: matching hashes alone must not accept a sample.
    reconciliation = json.loads(rec.read_text())
    reconciliation["run_id"] = run_id
    reconciliation["inputs"]["shard_files"]["shards_summary.json"] = sha(summary_path)
    rec.write_text(json.dumps(reconciliation))
    def unexpected_raw_read(*args):
        pytest.fail("wrong run must fail before raw reads")
    monkeypatch.setattr(av, "raw_rows", unexpected_raw_read)
    out = av.REPO / "out" / f"attr_test_{tmp_path.name}"
    with pytest.raises(SystemExit, match="expected run_id 'first-training-v1'"):
        av.main(["--shards", str(shards), "--raw", str(raw), "--reconcile", str(rec),
                 "--raw-inventory", str(tmp_path / "raw_inventory.json"),
                 "--approved-inputs", str(tmp_path / "approved_inputs.json"), "--out", str(out)])
    assert not (out / "attribution_v1.parquet").exists()
    assert not json.loads((out / "attribution_summary.json").read_text())["complete"]


def test_python_api_defaults_to_production_run(tmp_path):
    shards, raw, rec = world(tmp_path)
    with pytest.raises(av.BuildError, match="expected run_id 'first-training-v1'"):
        av.build(shards, raw, tmp_path / "result", rec, tmp_path / "approved_inputs.json",
                 tmp_path / "raw_inventory.json")


def test_production_default_accepts_matching_run(tmp_path):
    shards, raw, rec = world(tmp_path)
    summary_path = shards / "shards_summary.json"
    summary = json.loads(summary_path.read_text())
    summary["run_id"] = "first-training-v1"
    summary_path.write_text(json.dumps(summary))
    reconciliation = json.loads(rec.read_text())
    reconciliation["run_id"] = "first-training-v1"
    reconciliation["inputs"]["shard_files"]["shards_summary.json"] = sha(summary_path)
    rec.write_text(json.dumps(reconciliation))
    result = av.build(shards, raw, tmp_path / "result", rec, tmp_path / "approved_inputs.json",
                      tmp_path / "raw_inventory.json")
    assert result["complete"]
    assert result["run"]["run_id"] == result["run"]["expected_run_id"] == "first-training-v1"


@pytest.mark.parametrize("expected", [None, "", "   "])
def test_expected_run_cannot_be_disabled(tmp_path, expected):
    world(tmp_path)
    with pytest.raises(av.BuildError, match="nonblank run ID"):
        direct_build(tmp_path, expected_run_id=expected)


def test_expected_sample_run_is_recorded(tmp_path):
    world(tmp_path)
    summary = direct_build(tmp_path)
    assert summary["complete"]
    assert summary["run"]["expected_run_id"] == "test-run"


@pytest.mark.parametrize("target", ["shards_summary.json", "code-go-train-000000.json"])
def test_same_counts_changed_shard_inputs_fail(tmp_path, target):
    s, _, _ = world(tmp_path)
    path = s / target
    path.write_text(path.read_text() + " ")
    with pytest.raises(av.BuildError, match="reconcile shard input hash mismatch"):
        direct_build(tmp_path)
    assert not (tmp_path / "result/attribution_v1.parquet").exists()


@pytest.mark.parametrize("fault", ["hash", "rows", "columns", "missing", "duplicate", "escape", "pack"])
def test_raw_inventory_validation(tmp_path, fault):
    _, r, _ = world(tmp_path)
    invpath = tmp_path / "raw_inventory.json"
    inv = json.loads(invpath.read_text())
    entry = inv["shards"][0]
    path = r / entry["path"]
    if fault == "hash":
        entry["sha256"] = "0" * 64
    elif fault == "rows":
        entry["rows"] += 1
    elif fault == "missing":
        path.unlink()
    elif fault == "duplicate":
        inv["shards"].append(entry)
    elif fault == "escape":
        entry["path"] = "../outside.parquet"
    else:
        t = pq.read_table(path)
        if fault == "columns":
            t = t.drop(["source"])
        else:
            t = t.set_column(t.schema.get_field_index("pack_id"), "pack_id", pa.array(["other"] * len(t)))
        pq.write_table(t, path)
        entry["sha256"] = sha(path)
    invpath.write_text(json.dumps(inv))
    with pytest.raises(av.BuildError):
        direct_build(tmp_path)
    assert not (tmp_path / "result/attribution_v1.parquet").exists()


def test_unlisted_file_is_reported_and_not_read(tmp_path):
    _, r, _ = world(tmp_path)
    (r / "unlisted.parquet").write_bytes(b"not parquet")
    summary = direct_build(tmp_path)
    assert summary["complete"]
    assert summary["inputs"]["unlisted_files"] == ["unlisted.parquet"]


def test_output_reuse_cannot_leave_stale_artifact(tmp_path):
    world(tmp_path)
    direct_build(tmp_path)
    with pytest.raises(av.BuildError, match="output already exists"):
        direct_build(tmp_path)


@pytest.mark.parametrize("missing", ["reconcile", "raw_inventory"])
def test_acceptance_inputs_mandatory_for_python_api(tmp_path, missing):
    s, r, rec = world(tmp_path)
    args = dict(reconcile=rec, raw_inventory=tmp_path / "raw_inventory.json")
    args[missing] = None
    with pytest.raises(av.BuildError, match="mandatory"):
        av.build(s, r, tmp_path / "result", approved=tmp_path / "approved_inputs.json", **args)


def test_raw_batches_are_bounded(tmp_path, monkeypatch):
    world(tmp_path)
    original = pq.ParquetFile.iter_batches
    calls = []
    def batches(self, *args, **kwargs):
        calls.append(kwargs["batch_size"])
        # Force multiple small batches to exercise matches across boundaries.
        kwargs["batch_size"] = 2
        return original(self, *args, **kwargs)
    monkeypatch.setattr(pq.ParquetFile, "iter_batches", batches)
    assert direct_build(tmp_path)["complete"]
    assert calls and all(size == 65536 for size in calls)


@pytest.mark.parametrize("option", ["--reconcile", "--raw-inventory"])
def test_cli_requires_acceptance_inputs(tmp_path, option):
    s, r, rec = world(tmp_path)
    args = ["--shards", str(s), "--raw", str(r), "--reconcile", str(rec),
            "--raw-inventory", str(tmp_path / "raw_inventory.json")]
    i = args.index(option)
    del args[i:i + 2]
    with pytest.raises(SystemExit) as exc:
        av.main(args)
    assert exc.value.code == 2


def test_failed_parquet_write_never_publishes(tmp_path, monkeypatch):
    world(tmp_path)
    def fail(table, where, **kwargs):
        Path(where).write_bytes(b"incomplete")
        raise OSError("simulated write failure")
    monkeypatch.setattr(pq, "write_table", fail)
    with pytest.raises(av.BuildError, match="simulated write failure"):
        direct_build(tmp_path)
    result = tmp_path / "result"
    assert not list(result.glob("*.parquet*"))
    assert not json.loads((result / "attribution_summary.json").read_text())["complete"]


@pytest.mark.parametrize("revision", [None, "", "   "])
def test_missing_revision_disposition_is_written_per_row(tmp_path, revision):
    import copy
    approved = copy.deepcopy(APPROVED)
    approved["packs"][0]["source_revision"] = revision
    code, summary, out = run(tmp_path, approved=approved)
    assert code == 0
    values = pq.read_table(out / "attribution_v1.parquet").to_pydict()
    assert values["dataset_revision"] == ["not in source data"] * 4 + ["r1"] * 2
    assert summary["approved_inputs"]["dataset_revision_not_in_source"] == ["code-go"]
    assert summary["approved_inputs"]["dataset_revision_missing_value"] == "not in source data"


def test_all_38_approved_revisions_have_tsai_disposition():
    packs, summary = av.approved_packs(av.REPO / av.APPROVED)
    assert len(packs) == 38
    assert all(p["dataset_revision"] == "not in source data" for p in packs.values())
    assert summary["dataset_revision_not_in_source"] == sorted(packs)
