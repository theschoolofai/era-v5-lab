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
    rec.update(reconcile_change or {})
    (tmp_path / "reconcile_summary.json").write_text(json.dumps(rec))
    (tmp_path / "approved_inputs.json").write_text(json.dumps(APPROVED))
    return s, r, tmp_path / "reconcile_summary.json"


def run(tmp_path, approved=None, **kw):
    s, r, rec = world(tmp_path, **kw)
    if approved is not None:
        (tmp_path / "approved_inputs.json").write_text(json.dumps(approved))
    out = av.REPO / "out" / f"attr_test_{tmp_path.name}"
    code = av.main(["--shards", str(s), "--raw", str(r), "--reconcile", str(rec), "--out", str(out),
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
    assert t["dataset"][0] == "bigcode/starcoderdata" and t["dataset_revision"][0] is None   # a null revision stays null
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
    assert "g2" not in pq.read_table(out / "attribution_v1.parquet").column("doc_id").to_pylist()


def test_two_raw_rows_that_disagree_are_a_conflict(tmp_path):
    code, s, _ = run(tmp_path, extra_raw=[("code-go", "g1", "other/repo/a.go")])
    assert code == 1 and s["join"]["conflict"] == 1


def test_two_identical_raw_rows_are_kept_once(tmp_path):
    code, s, _ = run(tmp_path, extra_raw=[("code-go", "g1", "org/repo/a.go")])
    assert code == 0 and s["join"]["duplicate_identical"] == 1 and s["rows"] == 6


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
        av.main(["--shards", str(s), "--raw", str(r), "--out", str(av.REPO / "out" / f"attr_test_{tmp_path.name}")])


def test_a_document_written_twice_stops(tmp_path):
    shards = {**SHARDS, "code-go-train-000001": ("code-go", "train", ["g1"])}
    s, r, rec = world(tmp_path, shards=shards)
    with pytest.raises(SystemExit, match="written twice"):
        av.main(["--shards", str(s), "--raw", str(r), "--out", str(av.REPO / "out" / f"attr_test_{tmp_path.name}")])


def test_out_must_be_inside_out(tmp_path):
    s, r, rec = world(tmp_path)
    with pytest.raises(SystemExit, match="inside the repository's out/"):
        av.main(["--shards", str(s), "--raw", str(r), "--out", str(tmp_path / "x")])


def test_a_document_without_a_source_is_not_complete(tmp_path):
    code, s, _ = run(tmp_path, sources={**SOURCE, "ind-hi-indiccorp": None})
    assert code == 1 and not s["complete"] and s["no_source"] == 2


def test_a_written_pack_missing_from_the_approved_inputs_stops(tmp_path):
    with pytest.raises(SystemExit, match="not in approved_inputs.json"):
        run(tmp_path, approved={**APPROVED, "packs": APPROVED["packs"][:1]})
