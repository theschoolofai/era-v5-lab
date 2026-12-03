"""Tests for quality/quality_tiers.py on made-up scores and train ids (no real data)."""
import csv
import json
import sys
from pathlib import Path

import pytest

pa = pytest.importorskip("pyarrow")
import pyarrow.parquet as pq  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import quality_tiers as qt  # noqa: E402

# pack -> [(doc_id, score, n_tokens)]; int_score = round(score)
DOCS = {"code-go": [("g1", 0.5, 10), ("g2", 1.5, 10), ("g3", 2.5, 10), ("g4", 3.5, 10), ("g5", 4.0, 60)],
        "math-megamath": [("m1", 2.0, 50), ("m2", 1.0, 30), ("m3", 3.0, 20)]}


def world(tmp_path, docs=DOCS, extra_scored=(), train_drop=(), part_of=None):
    s = tmp_path / "scores"
    s.mkdir()
    for pack, rows in docs.items():
        rows = list(rows) + [r for p, r in extra_scored if p == pack]
        part = (part_of or {}).get(pack, f"train/{pack}/part-00000.parquet")
        pq.write_table(pa.table({"doc_id": [d for d, _, _ in rows], "part": [part] * len(rows), "row": list(range(len(rows))),
                                 "score": [x for _, x, _ in rows], "int_score": [round(x) for _, x, _ in rows],
                                 "n_chars": [1] * len(rows)}), s / f"{pack}.parquet")
    ids = [(p, d, n) for p, rows in docs.items() for d, _, n in rows if d not in train_drop] + [("ind-hi-fw2", "i1", 40)]
    pq.write_table(pa.table({"pack_id": [p for p, _, _ in ids], "shard_id": ["x"] * len(ids), "doc_id": [d for _, d, _ in ids],
                             "n_tokens": [n for _, _, n in ids]}), tmp_path / "train.parquet")
    return s, tmp_path / "train.parquet"


def rows(path):
    with open(path, encoding="utf-8") as f:
        return [(r["doc_id"], float(r["weight"])) for r in csv.DictReader(f)]


def test_tier_is_the_lowest_scores_up_to_the_share_of_tokens(tmp_path):
    s, t = world(tmp_path)
    out = qt.build(s, t, tmp_path / "out", share=0.20, downweight=0.5)
    # code-go: 100 tokens, target 20: g1 (0 before) and g2 (10 before) are in, g3 (20 before) is not
    assert out["packs"]["code-go"]["tier_documents"] == 2 and out["packs"]["code-go"]["tier_tokens"] == 20
    # math: 100 tokens, target 20: m2 (score 1.0, 30 tokens) alone; the tier ends on the document that reaches the target
    assert out["packs"]["math-megamath"]["tier_tokens"] == 30 and out["packs"]["math-megamath"]["score_cut"] == 1.0
    assert rows(tmp_path / "out" / "d5_drop_b20.csv") == [("g1", 0.0), ("g2", 0.0), ("m2", 0.0)]
    assert rows(tmp_path / "out" / "d5_down_b20_w050.csv") == [("g1", 0.5), ("g2", 0.5), ("m2", 0.5)]
    assert out["unscored_packs_weight_1"] == ["ind-hi-fw2"]   # packs without a classifier are not listed: weight 1


def test_scored_documents_outside_the_train_shards_are_left_out(tmp_path):
    s, t = world(tmp_path, train_drop={"g1"})
    out = qt.build(s, t, tmp_path / "out")
    listed = {d for d, _ in rows(tmp_path / "out" / "d5_drop_b20.csv")}
    assert "g1" not in listed and out["packs"]["code-go"]["scored_not_in_train"] == 1


def test_ties_are_broken_by_doc_id(tmp_path):
    docs = {"code-go": [("b", 1.0, 10), ("a", 1.0, 10), ("c", 3.0, 80)]}
    s, t = world(tmp_path, docs=docs)
    qt.build(s, t, tmp_path / "out", share=0.10)
    assert rows(tmp_path / "out" / "d5_drop_b10.csv") == [("a", 0.0)]


def test_files_and_summary_are_reproducible(tmp_path):
    s, t = world(tmp_path)
    a = qt.build(s, t, tmp_path / "o1")
    b = qt.build(s, t, tmp_path / "o2")
    assert a["files"] == b["files"]
    assert json.loads((tmp_path / "o1" / "tiers_summary.json").read_text())["files"] == a["files"]


def test_a_train_document_without_a_score_stops(tmp_path):
    s, t = world(tmp_path)
    pq.write_table(pa.table({"pack_id": ["code-go"] * 6, "shard_id": ["x"] * 6, "doc_id": ["g1", "g2", "g3", "g4", "g5", "g9"],
                             "n_tokens": [10] * 6}), t)
    with pytest.raises(SystemExit, match="without a score"):
        qt.build(s, t, tmp_path / "out")


def test_a_score_row_from_another_pack_stops(tmp_path):
    s, t = world(tmp_path, part_of={"code-go": "train/code-rust/part-00000.parquet"})
    with pytest.raises(SystemExit, match="not pack code-go"):
        qt.build(s, t, tmp_path / "out")


@pytest.mark.parametrize("share,down", [(0, 0.5), (1, 0.5), (0.2, 0), (0.2, 1)])
def test_settings_must_be_strictly_between_0_and_1(tmp_path, share, down):
    s, t = world(tmp_path)
    with pytest.raises(SystemExit):
        qt.build(s, t, tmp_path / "out", share=share, downweight=down)
