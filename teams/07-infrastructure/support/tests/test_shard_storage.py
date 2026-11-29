"""Shard count and storage checks. Run: python -m pytest -q support/tests/test_shard_storage.py"""
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, ".."), os.path.join(HERE, "..", "..")]
from cost import shard_storage as ss  # noqa: E402

LIMIT = 100  # a small shard limit keeps the numbers readable


def shard(sid, docs, tokens):
    return {"shard_id": sid, "docs": docs, "tokens": tokens, "first_row": 0, "rows_read": docs}


def part(pack, split, shards, status="written"):
    if status != "written":
        return {"pack_id": pack, "status": status, "reason": "test"}
    return {"pack_id": pack, "status": "written", "shards": shards,
            "docs": sum(s["docs"] for s in shards), "tokens": sum(s["tokens"] for s in shards)}


def summary():
    """Two train parts (one rolls over into 2 shards), one validation part, one empty and one not-sharded part."""
    return {"run_id": "t", "settings": {"tokens": LIMIT, "dataset_version": "t", "tokenizer_sha256": "x" * 64},
            "parts": {
                "train/a/part-00000.parquet": part("a", "train", [shard("a-train-000000", 3, 90), shard("a-train-000001", 1, 30)]),
                "train/b/part-00000.parquet": part("b", "train", [shard("b-train-000000", 2, 40)]),
                "train/c/part-00000.parquet": part("c", "train", [], status="empty"),
                "heldout/a/part-00000.parquet": part("a", "validation", [shard("a-validation-000000", 2, 20)]),
                "heldout/b/part-00000.parquet": part("b", "validation", [], status="not_sharded"),
            }}


def test_formula_undercounts_per_part_shards():
    r = ss.analyse(summary())
    tr, va, tot = r["splits"]["train"], r["splits"]["validation"], r["total"]
    assert r["shard_tokens"] == LIMIT
    assert (tr["tokens"], tr["docs"], tr["shards"], tr["formula_shards"], tr["per_part_ceil"]) == (160, 6, 3, 2, 3)
    assert (va["tokens"], va["shards"], va["formula_shards"]) == (20, 1, 1)
    assert tot["shards"] == 4 and tot["formula_shards"] == 2      # ceil(180 / 100) = 2, but 4 shards are written
    assert tr["statuses"] == {"written": 2, "empty": 1} and va["statuses"] == {"written": 1, "not_sharded": 1}
    assert tr["largest_shard"] == 90 and tr["smallest_shard"] == 30
    assert tr["fill"] == pytest.approx(160 / 300)


def test_bytes_follow_team1_shard_format():
    r = ss.analyse(summary())
    tr, tot = r["splits"]["train"], r["total"]
    assert tr["bin_bytes"] == 3 * 1024 + 4 * 160                     # header per shard + uint32 ids
    assert tr["idx_bytes"] == 3 * 128 + 8 * ((3 + 1) + (1 + 1) + (2 + 1))
    assert tr["uint16_bin_bytes"] == 3 * 1024 + 2 * 160
    assert tot["files"] == 4 * 6 + 1 and tot["list_requests"] == 1


def test_streaming_rate():
    x = ss.streaming(train_tokens=3_600_000, mean_shard_tokens=1_000, rate_tokens_s=1_000)
    assert x["h_per_train_pass"] == pytest.approx(1.0)
    assert x["read_mib_s"] == pytest.approx(4000 / 1024 ** 2)
    assert x["s_per_mean_shard"] == pytest.approx(1.0)


def test_problems_and_unknown_split():
    s = summary()
    s["parts"]["train/a/part-00000.parquet"]["tokens"] = 999          # part total disagrees with its shards
    s["parts"]["train/b/part-00000.parquet"]["shards"][0]["tokens"] = 150  # above the limit
    s["parts"]["train/b/part-00000.parquet"]["tokens"] = 150
    probs = ss.analyse(s)["splits"]["train"]["problems"]
    assert any("!= part" in p for p in probs) and any("above" in p for p in probs)
    with pytest.raises(ValueError):
        ss.split_of("test/a/part-00000.parquet")


def test_cli_writes_report_and_json(tmp_path, capsys):
    p = tmp_path / "shards_summary.json"
    p.write_text(json.dumps(summary()))
    out = tmp_path / "r.json"
    assert ss.main(["--summary", str(p), "--label", "test", "--rate", "x=1,000", "--json", str(out)]) == 0
    text = capsys.readouterr().out
    assert "**Actual shards written** | **3** | **1** | **4**" in text and "### Streaming" in text
    j = json.loads(out.read_text())
    assert j["total"]["shards"] == 4 and j["streaming"]["x"]["tokens_per_s"] == 1000
