"""Shard count and storage checks. Run: python -m pytest -q support/tests/test_shard_storage.py"""
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, ".."), os.path.join(HERE, "..", "..")]
from cost import shard_storage as ss  # noqa: E402

LIMIT = 100  # a small shard limit keeps the numbers readable


# corpus-v1's returned files reach main with Team 1's results PR (#1106); until then these tests are skipped, not failed
CORPUS_V1 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "01-data-a", "jobs", "results",
                         "2026-11-19-first-training", "shards_summary.json")
needs_corpus_v1 = pytest.mark.skipif(not os.path.exists(CORPUS_V1),
                                     reason="corpus-v1's returned files are not in the repository yet (Team 1, #1106)")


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


def test_projection_budget_streaming_and_burst():
    p = ss.project(250, shard_tokens=LIMIT)
    assert p["min_shards"] == 3 and p["bin_bytes"] == 4 * 250 + 1024 * 3
    b = ss.budget(tokens=86_400 * 2 * 250_000)          # 2 days at 250,000 tokens/s = 1 MB/s
    assert b["read_mb_s_x_days"] == pytest.approx(2.0)
    x = ss.streaming(1000, shard_tokens=3_600_000)
    assert x["read_mib_s"] == pytest.approx(4000 / 1024 ** 2) and x["h_per_full_shard"] == pytest.approx(1.0)
    x = ss.burst(8)
    assert x["shard_bytes"] == 1024 + 4 * 2 ** 26 and x["local_disk_bytes"] == 2 * x["burst_bytes"] == 16 * x["shard_bytes"]


def test_build_projections_budgets_and_rates():
    r = ss.build(summary(), projections=[{"name": "Supply", "tokens": 1000, "source": "s"}],
                 budgets=[{"name": "b", "tokens": 4000, "source": "s", "example_days": [1, 2]}],
                 rates=[{"name": "x", "tokens_per_s": 1000, "source": "s"}])
    assert r["projections"][0]["min_shards"] == 10                 # 1,000 tokens at the summary's 100-token limit
    b = r["budgets"][0]
    assert b["passes"] == {"Supply": 4.0} and b["examples"]["2"] == pytest.approx(b["examples"]["1"] / 2)
    assert r["streaming"][0]["tokens_per_s"] == 1000


def test_cli_reads_the_inputs_file(tmp_path, capsys):
    p = tmp_path / "shards_summary.json"
    p.write_text(json.dumps(summary()))
    m, s = tmp_path / "metrics.jsonl", tmp_path / "summary.json"
    m.write_text("\n".join(json.dumps(r) for r in metrics()) + "\n")
    s.write_text(json.dumps({"wall_seconds": 3.0}))
    inputs = tmp_path / "inputs.json"   # absolute paths: they do not depend on the repository root
    inputs.write_text(json.dumps({
        "supply": {"name": "Supply", "raw_tokens": 1000, "cleaned_tokens": 1000, "source": "s"},
        "node": {"gpus": 8},
        "dry_run": {"metrics": str(m), "summary": str(s)},
        "shards": {"summary": str(p), "label": "Test",
                   "budgets": [{"name": "b", "tokens": 4000, "source": "s", "example_days": [1]}],
                   "rates": [{"name": "x", "tokens_per_s": 1000, "source": "s"}]}}))
    out = tmp_path / "r.json"
    assert ss.main(["--inputs", str(inputs), "--json", str(out)]) == 0
    text = capsys.readouterr().out
    assert "**Actual shards written** | **3** | **1** | **4**" in text
    assert "| Shards | 4 written (2 by formula) | at least 10 (formula) |" in text
    for section in ("### Storage", "### Training rate (dry run 2 shape, not the production model)",
                    "### Streaming", "### Token budget", "### Start and restore burst"):
        assert section in text
    j = json.loads(out.read_text())
    assert j["total"]["shards"] == 4 and j["dryrun"]["rates"]["wall_positions"]["value"] == pytest.approx(100)
    assert j["budgets"][0]["passes"]["Supply"] == 4.0


@needs_corpus_v1
def test_committed_inputs_run():
    """The shared inputs file next to the script names files that exist in the repository."""
    assert ss.main([]) == 0
