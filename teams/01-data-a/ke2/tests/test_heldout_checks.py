"""Tests for ke2/heldout_checks.py: near copies from dedup groups, and the exact check end to end on tiny parts."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import heldout_checks as hc  # noqa: E402


def g(gid, pack, split, doc):
    return {"group_id": gid, "pack_id": pack, "split": split, "doc_id": doc}


def test_near_copies_reports_held_out_docs_grouped_with_train_docs_only():
    groups = [g("G1", "p", "heldout", "h1"), g("G1", "p", "train", "t1"), g("G1", "q", "train", "t2"),
              g("G2", "p", "heldout", "h2"), g("G2", "p", "heldout", "h3"),     # held-out with held-out: not a copy
              g("G3", "p", "train", "t3"), g("G3", "p", "train", "t4"),         # train with train
              g("G4", "p", "heldout", "h9"), g("G4", "p", "train", "t9")]       # h9 is not in --docs
    removed = [{"pack_id": "p", "split": "train", "doc_id": "t1"}, {"pack_id": "q", "split": "train", "doc_id": "t2"}]
    out = hc.near_copies(groups, removed, {"h1", "h2", "h3"})
    assert out == [{"doc_id": "h1", "pack_id": "p", "group_id": "G1", "train_copies": ["p:t1", "q:t2"],
                    "all_on_remove_list": True}]
    assert hc.near_copies(groups, removed[:1], {"h1"})[0]["all_on_remove_list"] is False


def test_main_finds_exact_copies_by_text_and_doc_id(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    docs = tmp_path / "docs" / "english"
    docs.mkdir(parents=True)
    pq.write_table(pa.table({"doc_id": ["h1", "h2", "h3"], "text": ["same text", "other", "unique"],
                             "pack_id": ["p", "p", "p"]}), docs / "docs.parquet")
    part = tmp_path / "packs" / "p" / "Part_1" / "part-00000.parquet"
    part.parent.mkdir(parents=True)
    pq.write_table(pa.table({"doc_id": ["t1", "h2"], "text": ["same text", "not the same"]}), part)
    dedup = tmp_path / "dedup"
    dedup.mkdir()
    (dedup / "dedup_groups.csv").write_text("group_id,pack_id,split,doc_id\nG1,p,heldout,h3\nG1,p,train,t7\n")
    (dedup / "remove_list.csv").write_text("pack_id,split,doc_id\np,train,t7\n")
    made_root = not (hc.REPO / "out").exists()
    out = hc.REPO / "out" / "test_heldout_checks"
    try:
        hc.main(["--packs", str(tmp_path / "packs"), "--docs", str(tmp_path / "docs"), "--out", str(out),
                 "--dedup", str(dedup)])
        s = json.loads((out / "heldout_checks.json").read_text())
        assert s["exact"] == {"text_hits": ["h1"], "doc_id_hits": ["h2"]}
        assert (s["held_out_docs"], s["train_parts"], s["train_docs"]) == (3, 1, 2)
        assert s["near_copies"]["docs"] == 1 and s["near_copies"]["all_on_remove_list"] is True
    finally:
        import shutil
        shutil.rmtree(out, ignore_errors=True)
        if made_root and (hc.REPO / "out").exists() and not any((hc.REPO / "out").iterdir()):
            (hc.REPO / "out").rmdir()
