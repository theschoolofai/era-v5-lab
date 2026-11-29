"""Tests for ke2/heldout_text.py (R2): the lane table, steps 1 and 2, the output rows, the out-folder checks."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import heldout_text as ht  # noqa: E402


class StubCleaner:
    """drop a text that says "drop"; fix "fixme" to "fixed"; keep the rest."""

    @staticmethod
    def clean(doc):
        if doc["text"] == "drop":
            return ("drop", doc["text"])
        if doc["text"] == "fixme":
            return ("fix", "fixed")
        return ("keep", doc["text"])


def test_lane_table_matches_approved_inputs():
    approved = {p["pack_id"]: p for p in json.loads(ht.APPROVED.read_text(encoding="utf-8"))["packs"]}
    for lane, packs in ht.LANE_PACKS.items():
        for pid in packs:
            assert approved[pid]["lane"] == lane, pid
    team1_text = {p for p, m in approved.items() if m["lane"] in ("english", "code-adjacent", "math", "science")}
    assert {p for packs in ht.LANE_PACKS.values() for p in packs} == team1_text


def test_steps_one_and_two_count_every_row_once():
    rows = [{"doc_id": "a", "text": "seen in train"}, {"doc_id": "b", "text": "drop"},
            {"doc_id": "c", "text": "fixme"}, {"doc_id": "d", "text": "plain"}]
    kept, counts, near = ht.first_two_steps(rows, {ht.text_key("seen in train")}, StubCleaner())
    assert counts == {"rows": 4, "in_train_exact": 1, "near_train": 0, "clean_dropped": 1, "clean_fixed": 1}
    assert [(d["doc_id"], d["text"]) for d in kept] == [("c", "fixed"), ("d", "plain")]


def test_a_near_copy_of_train_is_left_out_and_counted():
    rows = [{"doc_id": "a", "text": "x"}, {"doc_id": "b", "text": "y"}]
    seen = []

    class Recording(StubCleaner):
        @staticmethod
        def clean(doc):
            seen.append(doc["doc_id"])
            return ("keep", doc["text"])

    rows += [{"doc_id": "c", "text": "in train"}]
    kept, counts, near = ht.first_two_steps(rows, {ht.text_key("in train")}, Recording(), near={"b", "c"})
    assert [d["doc_id"] for d in kept] == ["a"] and counts["near_train"] == 1 and counts["in_train_exact"] == 1
    assert near == ["b"] and seen == ["a"]  # an exact copy counts once, as exact; the cleaner never sees a near copy


def test_a_train_copy_is_left_out_before_the_cleaner_sees_it():
    seen = []

    class Recording(StubCleaner):
        @staticmethod
        def clean(doc):
            seen.append(doc["doc_id"])
            return ("keep", doc["text"])

    ht.first_two_steps([{"doc_id": "x", "text": "t"}, {"doc_id": "y", "text": "u"}], {ht.text_key("t")}, Recording())
    assert seen == ["y"]


def test_final_rows_carry_the_language_label_and_licence_sorted_by_doc_id():
    meta = {"language": "en", "lane": "english", "source": "hub/x", "license": "ODC-By", "license_source": "src"}
    docs = [{"doc_id": "2", "text": "b", "lang_label": "en", "url": "u2"},
            {"doc_id": "1", "text": "a", "lang_label": "en", "url": "u1", "source": "s1"}]
    rows = ht.final_rows(docs, meta, "en-dclm")
    assert [r["doc_id"] for r in rows] == ["1", "2"]
    assert tuple(rows[0]) == ht.COLUMNS
    assert rows[0]["lang_label"] == "en" and rows[0]["source"] == "s1" and rows[1]["source"] == "hub/x"
    assert rows[1]["license"] == "ODC-By" and rows[1]["pack_id"] == "en-dclm" and rows[1]["lane"] == "english"


def test_out_must_be_inside_the_repository_out_folder(tmp_path):
    with pytest.raises(SystemExit, match="inside the repository's out/"):
        ht.main(["--packs", str(tmp_path), "--out", str(tmp_path / "elsewhere")])


def test_out_must_be_empty(tmp_path):
    made_root = not (ht.REPO / "out").exists()
    out = ht.REPO / "out" / "test_heldout_text_not_empty"
    out.mkdir(parents=True, exist_ok=True)
    (out / "x").write_text("x")
    try:
        with pytest.raises(SystemExit, match="is not empty"):
            ht.main(["--packs", str(tmp_path), "--out", str(out)])
    finally:
        (out / "x").unlink()
        out.rmdir()
        if made_root:
            (ht.REPO / "out").rmdir()


def write_part(path, docs):
    import pyarrow as pa
    import pyarrow.parquet as pq
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = ("doc_id", "text", "url", "lang_label", "pack_id", "source")
    pq.write_table(pa.table({c: [d.get(c) for d in docs] for c in cols}), path)
    return {"path": f"{path.parent.name}/{path.name}", "bytes": path.stat().st_size, "sha256": ht.sha256(path),
            "rows": len(docs)}


@pytest.mark.parametrize("layout", ["course", "split"])
def test_find_heldout_in_both_layouts(tmp_path, layout):
    where = tmp_path / "sci-finepdfs" / "Heldout" if layout == "course" else tmp_path / "heldout" / "sci-finepdfs"
    part = write_part(where / "part-00000.parquet", [{"doc_id": "h1", "text": "held"}])
    (found, listed), = ht.find_heldout(tmp_path, "sci-finepdfs", [part])
    assert found == where / "part-00000.parquet" and listed is part


class FakeF2:
    """Stands in for run_f2: drops a doc whose text says "leaks" (no benchmark text in a test)."""
    set_sha256 = "fake"

    def fingerprints(self):
        return self

    @staticmethod
    def run_file(src, dst, fp, sha):
        import pyarrow as pa
        import pyarrow.parquet as pq
        t = pq.read_table(src)
        rows = t.to_pylist()
        dst.parent.mkdir(parents=True, exist_ok=True)  # as run_f2.run_file does
        pq.write_table(pa.Table.from_pylist([r for r in rows if "leaks" not in r["text"]], schema=t.schema), dst)
        dropped = [{"doc_id": r["doc_id"], "items": ["bench:test:1"]} for r in rows if "leaks" in r["text"]]
        return {"errors": [], "dropped_by_f2": len(dropped), "dropped": dropped}


def test_main_end_to_end_train_copy_cleaner_drop_and_f2_drop_leave_the_output(tmp_path, monkeypatch):
    import shutil
    import pyarrow.parquet as pq
    pid = "sci-finepdfs"
    base = {"url": None, "lang_label": "en", "pack_id": pid, "source": "hub/x"}
    held = [dict(base, doc_id="d3", text="kept"), dict(base, doc_id="d1", text="fixme"),
            dict(base, doc_id="d2", text="in train"), dict(base, doc_id="d4", text="drop"),
            dict(base, doc_id="d5", text="leaks a benchmark"), dict(base, doc_id="d6", text="near copy")]
    hpart = write_part(tmp_path / "packs" / "heldout" / pid / "part-00000.parquet", held)
    tpart = write_part(tmp_path / "packs" / "train" / pid / "part-00000.parquet", [dict(base, doc_id="t1", text="in train")])
    shards = [dict(hpart, pack_id=pid, split="heldout"), dict(tpart, pack_id=pid, split="train")]
    (tmp_path / "manifest.json").write_text(json.dumps({"shards": shards}))
    (tmp_path / "approved.json").write_text(json.dumps({"packs": [
        {"pack_id": pid, "language": "en", "lane": "science", "source": "hub/x", "license": "L", "license_source": "S"}]}))
    cleaner = tmp_path / "clean.py"
    cleaner.write_text("def clean(doc):\n"
                       "    if doc['text'] == 'drop':\n        return ('drop', doc['text'])\n"
                       "    if doc['text'] == 'fixme':\n        return ('fix', 'fixed')\n"
                       "    return ('keep', doc['text'])\n")
    (tmp_path / "clean.json").write_text(json.dumps({"clean": str(cleaner), "clean_sha256": ht.sha256(cleaner)}))
    (tmp_path / "groups.csv").write_text("group_id,pack_id,split,doc_id\nG1,sci-finepdfs,heldout,d6\nG1,sci-finepdfs,train,t9\n"
                                         "G2,sci-finepdfs,heldout,d3\nG2,sci-finepdfs,heldout,d1\n")
    monkeypatch.setattr(ht, "load_run_f2", FakeF2)
    monkeypatch.setattr(ht, "LANE_PACKS", {"science": (pid,)})
    made_root = not (ht.REPO / "out").exists()
    out = ht.REPO / "out" / "test_heldout_text_main"
    try:
        ht.main(["--packs", str(tmp_path / "packs"), "--out", str(out), "--approved", str(tmp_path / "approved.json"),
                 "--manifest", str(tmp_path / "manifest.json"), "--clean-settings", str(tmp_path / "clean.json"),
                 "--dedup-groups", str(tmp_path / "groups.csv")])
        rows = pq.read_table(out / "science" / "docs.parquet").to_pylist()
        assert [(r["doc_id"], r["text"]) for r in rows] == [("d1", "fixed"), ("d3", "kept")]
        assert (rows[0]["license"], rows[0]["lang_label"], rows[0]["lane"]) == ("L", "en", "science")
        s = json.loads((out / "r2_summary.json").read_text())
        p = s["packs"][pid]
        steps = (p["rows"], p["in_train_exact"], p["near_train"], p["clean_dropped"], p["clean_fixed"], p["f2_dropped"],
                 p["docs"])
        assert steps == (6, 1, 1, 1, 1, 1, 2)  # d3 and d1 are grouped only with each other (held-out): kept
        assert p["f2_dropped_docs"] == [{"doc_id": "d5", "item_ids": ["bench:test:1"]}] and s["set_sha256"] == "fake"
        assert p["near_train_docs"] == [{"doc_id": "d6", "group_id": "G1", "train_copies": ["sci-finepdfs:t9"]}]
    finally:
        shutil.rmtree(out, ignore_errors=True)
        if made_root and (ht.REPO / "out").exists() and not any((ht.REPO / "out").iterdir()):
            (ht.REPO / "out").rmdir()
