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


def metrics():
    """Three steps of 100 positions: step 1 (warm-up, slow) is left out of the in-step median, not out of the wall clock."""
    return [{"step": 0, "val/bpb": 2.0},
            {"step": 1, "train/input_positions": 100, "train/scored_tokens": 40, "perf/step_ms": 1000.0},
            {"step": 2, "train/input_positions": 100, "train/scored_tokens": 50, "perf/step_ms": 100.0},
            {"step": 3, "train/input_positions": 100, "train/scored_tokens": 30, "perf/step_ms": 50.0}]


def test_dryrun_rates():
    d = ss.dryrun_rates(metrics(), wall_seconds=3.0)
    r = d["rates"]
    assert d["steps"] == 3 and d["positions"] == 300 and d["scored"] == 120 and d["positions_per_step"] == [100]
    assert d["scored_share"] == pytest.approx(0.4)
    assert r["wall_positions"]["value"] == pytest.approx(100) and r["wall_scored"]["value"] == pytest.approx(40)
    assert r["step_positions"]["value"] == pytest.approx(1500)  # median(1000, 2000): step 1 left out
    assert r["step_scored"]["value"] == pytest.approx(550)      # median(500, 600)
    with pytest.raises(ValueError):
        ss.dryrun_rates([{"step": 0}], 1.0)


def test_projection_budget_and_burst():
    p = ss.project(250, shard_tokens=LIMIT)
    assert p["min_shards"] == 3 and p["bin_bytes"] == 4 * 250 + 1024 * 3
    b = ss.budget(tokens=86_400 * 2, days=2)
    assert b["tokens_per_s"] == pytest.approx(1) and b["read_mb_s"] == pytest.approx(4e-6)
    x = ss.burst(8)
    assert x["shard_bytes"] == 1024 + 4 * 2 ** 26 and x["local_disk_bytes"] == 2 * x["burst_bytes"] == 16 * x["shard_bytes"]
    assert ss.parse_budget("Stage 1=20e12@30") == ("Stage 1", 20e12, 30.0)
    assert ss.parse_named("supply=7,080.8e9") == ("supply", 7080.8e9)
    with pytest.raises(ValueError):
        ss.parse_budget("Stage 1=20e12")


def test_budget_passes_use_projections_when_given():
    r = ss.build(summary(), projections=[("supply", 1000)], budgets=[("b", 4000, 1)])
    assert r["budgets"]["b"]["passes"] == {"supply": 4.0}
    r = ss.build(summary(), budgets=[("b", 320, 1)])
    assert r["budgets"]["b"]["passes"] == {"summary train split": 2.0}  # 320 / 160 train tokens


def test_cli_writes_report_and_json(tmp_path, capsys):
    p = tmp_path / "shards_summary.json"
    p.write_text(json.dumps(summary()))
    m, s = tmp_path / "metrics.jsonl", tmp_path / "summary.json"
    m.write_text("\n".join(json.dumps(r) for r in metrics()) + "\n")
    s.write_text(json.dumps({"wall_seconds": 3.0}))
    out = tmp_path / "r.json"
    assert ss.main(["--summary", str(p), "--label", "test", "--rate", "x=1,000", "--json", str(out),
                    "--dryrun-metrics", str(m), "--dryrun-summary", str(s),
                    "--tokens", "supply=1000", "--budget", "b=4000@1"]) == 0
    text = capsys.readouterr().out
    assert "**Actual shards written** | **3** | **1** | **4**" in text
    for section in ("### Projection", "### Training rate (dry run 2 shape, not the production model)",
                    "### Streaming", "### Token budget", "### Start and restore burst"):
        assert section in text
    j = json.loads(out.read_text())
    assert j["total"]["shards"] == 4 and j["streaming"]["x"]["tokens_per_s"] == 1000
    assert j["dryrun"]["rates"]["wall_positions"]["value"] == pytest.approx(100)
    assert j["projections"]["supply"]["min_shards"] == 10    # 1,000 tokens at the summary's 100-token limit
    assert j["budgets"]["b"]["passes"]["supply"] == 4.0
    with pytest.raises(SystemExit):
        ss.main(["--summary", str(p), "--dryrun-metrics", str(m)])  # the summary.json is needed for the wall clock
