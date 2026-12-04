"""Tests for quality/anneal_tiers.py (D7's keep-list) on made-up scores and train ids (no real data)."""
import csv
import sys
from pathlib import Path

import pytest

pa = pytest.importorskip("pyarrow")
import pyarrow.parquet as pq  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import anneal_tiers as at  # noqa: E402

DOCS = {"code-go": [("g1", 0.5, 10), ("g2", 1.5, 10), ("g3", 2.5, 10), ("g4", 3.5, 10), ("g5", 4.0, 60)],
        "math-megamath": [("m1", 2.0, 50), ("m2", 1.0, 30), ("m3", 3.0, 20)]}


def world(tmp_path, docs=DOCS, train_drop=()):
    s = tmp_path / "scores"
    s.mkdir()
    for pack, rows in docs.items():
        pq.write_table(pa.table({"doc_id": [d for d, _, _ in rows], "part": [f"train/{pack}/part-00000.parquet"] * len(rows),
                                 "row": list(range(len(rows))), "score": [x for _, x, _ in rows],
                                 "int_score": [round(x) for _, x, _ in rows], "n_chars": [1] * len(rows)}), s / f"{pack}.parquet")
    ids = [(p, d, n) for p, rows in docs.items() for d, _, n in rows if d not in train_drop] + [("ind-hi-fw2", "i1", 40)]
    pq.write_table(pa.table({"pack_id": [p for p, _, _ in ids], "shard_id": ["x"] * len(ids), "doc_id": [d for _, d, _ in ids],
                             "n_tokens": [n for _, _, n in ids]}), tmp_path / "train.parquet")
    return s, tmp_path / "train.parquet"


def rows(path):
    with open(path, encoding="utf-8") as f:
        return [(r["doc_id"], r["pack_id"]) for r in csv.DictReader(f)]


def test_top_tier_is_the_highest_scores_up_to_the_share_of_tokens(tmp_path):
    s, t = world(tmp_path)
    out = at.build(s, t, tmp_path / "out", share=0.10)
    # code-go: 100 tokens, target 10: g5 (score 4.0, 60 tokens) alone; the tier ends on the document that reaches the target
    assert out["packs"]["code-go"]["tier_documents"] == 1 and out["packs"]["code-go"]["tier_tokens"] == 60
    # math: 100 tokens, target 10: m3 (score 3.0) alone
    assert rows(tmp_path / "out" / "d7_anneal_top10.csv") == [("g5", "code-go"), ("m3", "math-megamath")]
    assert out["unlisted_packs"] == ["ind-hi-fw2"] and out["file"]["rows"] == 2


def test_scored_documents_outside_the_train_shards_are_left_out(tmp_path):
    s, t = world(tmp_path, train_drop={"g5"})
    at.build(s, t, tmp_path / "out", share=0.10)
    assert ("g5", "code-go") not in rows(tmp_path / "out" / "d7_anneal_top10.csv")


def test_ties_are_broken_by_doc_id(tmp_path):
    s, t = world(tmp_path, docs={"code-go": [("b", 3.0, 10), ("a", 3.0, 10), ("c", 1.0, 80)]})
    at.build(s, t, tmp_path / "out", share=0.05)
    assert rows(tmp_path / "out" / "d7_anneal_top5.csv") == [("a", "code-go")]


def test_reproducible(tmp_path):
    s, t = world(tmp_path)
    assert at.build(s, t, tmp_path / "o1")["file"] == at.build(s, t, tmp_path / "o2")["file"]


@pytest.mark.parametrize("share", [0, 1])
def test_share_must_be_strictly_between_0_and_1(tmp_path, share):
    s, t = world(tmp_path)
    with pytest.raises(SystemExit):
        at.build(s, t, tmp_path / "out", share=share)
