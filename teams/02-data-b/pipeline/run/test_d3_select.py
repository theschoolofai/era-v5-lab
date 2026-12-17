"""d3_select.py: D3 selection bound to the committed catalog (review ROOT-002)."""
import hashlib
import json
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pa = pytest.importorskip("pyarrow")
import pyarrow.parquet as pq  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import d3_select as d3  # noqa: E402


def put(root, key, data: bytes):
    f = Path(root) / key
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(data)
    return {"key": key, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def shard(root, part, attempt, stem, lens, fam="fw2", ids=None, token_bytes=2):
    base = f"out/{part}/{attempt}/{stem}"
    ids = ids or [f"{part}:{stem}:{i}" for i in range(len(lens))]
    idx = np.concatenate([[0], np.cumsum(lens)]).astype("int64")
    import io
    b = io.BytesIO()
    np.save(b, idx)
    tb = io.BytesIO()
    pq.write_table(pa.table({"doc_id": ids, "n_tokens": lens, "source_family": [fam] * len(lens)}), tb)
    return [dict(part=part, **put(root, base + ".docs.parquet", tb.getvalue())), dict(part=part, **put(root, base + ".idx.npy", b.getvalue())),
            dict(part=part, **put(root, base + ".bin", b"\0" * (int(idx[-1]) * token_bytes)))]


def plan(tmp_path, objs):
    p = tmp_path / "winning_plan.json"
    p.write_text(json.dumps({"objects": objs}))
    return p


def run(tmp_path, objs, **kw):
    return d3.select(plan(tmp_path, objs), tmp_path, tmp_path / "sel", kw.pop("min_tokens", 100), **kw)


def test_selects_long_documents_of_committed_shards_with_identity(tmp_path):
    objs = shard(tmp_path, "p1", "a1", "s0", [50, 9000, 8192, 10], fam="finepdfs") + shard(tmp_path, "p2", "a1", "s1", [20000, 5], fam="fw2")
    m = run(tmp_path, objs, min_tokens=8192)
    rows = [json.loads(l) for l in (tmp_path / "sel/selection.jsonl").read_text().splitlines()]
    assert [(r["shard"], r["doc_index"]) for r in rows] == [(0, 1), (0, 2), (1, 0)] and m["selection"]["tokens"] == 9000 + 8192 + 20000
    assert m["shards"][0]["bin"]["sha256"] and m["shards"][0]["attempt"] == "a1" and rows[0]["start"] == 50
    assert d3.verify(tmp_path / "sel", tmp_path)["selection"]["rows"] == 3


def test_an_orphan_attempt_with_the_same_basename_is_never_selected(tmp_path):
    win = shard(tmp_path, "p1", "a2", "s0", [9000, 9000])
    shard(tmp_path, "p1", "a1", "s0", [9000, 9000, 9000])           # the lost attempt: on disk, not in the catalog
    m = run(tmp_path, win, min_tokens=100)
    assert m["selection"]["rows"] == 2 and [s["attempt"] for s in m["shards"]] == ["a2"]


def test_a_shard_missing_a_member_or_a_file_is_refused(tmp_path):
    objs = shard(tmp_path, "p1", "a1", "s0", [200, 300])
    with pytest.raises(SystemExit, match="lacks"):
        run(tmp_path, objs[:2])
    (tmp_path / objs[2]["key"]).unlink()
    with pytest.raises(SystemExit, match="not in"):
        run(tmp_path, objs)


def test_a_same_length_modified_file_is_refused(tmp_path):
    objs = shard(tmp_path, "p1", "a1", "s0", [200, 300])
    f = tmp_path / objs[1]["key"]
    data = bytearray(f.read_bytes())
    data[-1] ^= 1
    f.write_bytes(bytes(data))
    with pytest.raises(SystemExit, match="sha256 differs"):
        run(tmp_path, objs)


def test_offsets_that_leave_the_payload_or_disagree_with_the_table_are_refused(tmp_path):
    objs = shard(tmp_path, "p1", "a1", "s0", [200, 300])
    objs[2] = dict(objs[2], **put(tmp_path, objs[2]["key"], b"\0" * 100))     # the payload is shorter than the idx says
    with pytest.raises(SystemExit, match="payload holds"):
        run(tmp_path, objs)
    objs = shard(tmp_path, "p2", "a1", "s1", [200, 300])
    import io
    tb = io.BytesIO()
    pq.write_table(pa.table({"doc_id": ["x", "y"], "n_tokens": [201, 300], "source_family": ["f", "f"]}), tb)
    objs[0] = dict(objs[0], **put(tmp_path, objs[0]["key"], tb.getvalue()))
    with pytest.raises(SystemExit, match="n_tokens"):
        run(tmp_path, [objs[0], objs[1], objs[2]])


def test_an_interrupted_selection_leaves_no_accepted_manifest(tmp_path, monkeypatch):
    objs = shard(tmp_path, "p1", "a1", "s0", [200, 300])
    real = d3.os.replace
    calls = []

    def boom(a, b):
        calls.append(str(b))
        if str(b).endswith("selection.manifest.json"):
            raise OSError("disk gone")
        return real(a, b)
    monkeypatch.setattr(d3.os, "replace", boom)
    with pytest.raises(OSError):
        run(tmp_path, objs, min_tokens=100)
    assert (tmp_path / "sel/selection.jsonl").exists() and not (tmp_path / "sel/selection.manifest.json").exists()
    with pytest.raises(SystemExit, match="no accepted selection"):
        d3.verify(tmp_path / "sel", tmp_path)


def test_budgets_stop_selection_and_record_the_shortfall(tmp_path):
    objs = shard(tmp_path, "p1", "a1", "s0", [1000] * 5, fam="a") + shard(tmp_path, "p1", "a1", "s1", [1000] * 5, fam="b")
    m = run(tmp_path, objs, min_tokens=100, budget_tokens=7000, family_budget={"a": 2500, "b": 9000})
    assert m["per_family"] == {"a": {"documents": 2, "tokens": 2000}, "b": {"documents": 5, "tokens": 5000}}
    assert m["shortfall"] == {"overall_tokens": 0, "family_tokens": {"a": 500, "b": 4000}}


def test_duplicate_document_ids_are_selected_once_and_counted(tmp_path):
    objs = shard(tmp_path, "p1", "a1", "s0", [500, 500], ids=["d", "e"]) + shard(tmp_path, "p2", "a1", "s1", [500, 500], ids=["d", "f"])
    m = run(tmp_path, objs, min_tokens=100)
    assert m["selection"]["rows"] == 3 and m["duplicate_doc_ids_skipped"] == 1


def test_selection_is_deterministic_and_never_overwritten(tmp_path):
    objs = shard(tmp_path, "p2", "a1", "s1", [500]) + shard(tmp_path, "p1", "a1", "s0", [500])
    m1 = run(tmp_path, objs, min_tokens=100)
    assert [s["part"] for s in m1["shards"]] == ["p1", "p2"]
    with pytest.raises(SystemExit, match="not overwritten"):
        run(tmp_path, objs, min_tokens=100)


def test_verify_detects_a_changed_selection_file(tmp_path):
    objs = shard(tmp_path, "p1", "a1", "s0", [500, 600])
    run(tmp_path, objs, min_tokens=100)
    sel = tmp_path / "sel/selection.jsonl"
    sel.write_text(sel.read_text().replace('"start": 0', '"start": 1'))
    with pytest.raises(SystemExit, match="does not match the manifest"):
        d3.verify(tmp_path / "sel", tmp_path)
