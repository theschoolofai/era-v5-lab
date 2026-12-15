"""A reload must not add a second copy of a run to the rollup tables (code review of 5 Dec, item 2).

The loaders reload a run by deleting its `metrics_raw` rows and inserting them again. The materialized views in
`rollups_v1.sql` add every inserted block to the `*_agg` tables, but a DELETE on `metrics_raw` never reaches them.
So each reload added one more copy: run_a, 240 raw rows, gave 7,680 rows in `metrics_rollup_10_agg` after
repeated loads. The loaders must also delete the run from every `*_agg` table before they insert.

The offline tests record the SQL each loader sends. The live test (skipped without ClickHouse) loads run_a twice
and compares the rollup counts with `metrics_raw`.
"""
from pathlib import Path
import re
import sys

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import load_jsonl  # noqa: E402
import load_node_logs  # noqa: E402

RUN_A = "teams/05-architecture/experiments/evidence/run_a/metrics.jsonl"
NODE_LOG = "teams/07-infrastructure/health/results/health_sample_v5.json"


def _agg_tables():
    """Every rollup table that rollups_v1.sql creates, so a new one cannot be forgotten."""
    sql = (HERE / "rollups_v1.sql").read_text(encoding="utf-8")
    names = re.findall(r"CREATE TABLE IF NOT EXISTS (\w+_agg)\b", sql)
    assert len(names) == 5, names        # 10, 100, 1,000, 10,000 steps and the 1 s GPU rollup
    return names


class Recorder:
    """Stands in for the ClickHouse client: keeps every statement, answers '' to all."""

    def __init__(self):
        self.sql = []

    def __call__(self, sql, data=None, url=None):
        self.sql.append(" ".join(sql.split()))
        return ""

    def first(self, prefix):
        return next((i for i, s in enumerate(self.sql) if s.startswith(prefix)), None)


def _check_cleared_before_insert(rec, run_id):
    insert = rec.first("INSERT INTO metrics_raw")
    assert insert is not None, "the loader inserted no metrics_raw rows"
    for table in _agg_tables():
        delete = rec.first(f"ALTER TABLE {table} DELETE WHERE run_id = '{run_id}'")
        assert delete is not None, f"a reload of {run_id} leaves its old rows in {table}"
        assert delete < insert, f"{table} is cleared after the new rows went in, so it loses them"


def test_load_jsonl_reload_clears_every_rollup(monkeypatch):
    rec = Recorder()
    monkeypatch.setattr(load_jsonl, "ch_Exec", rec)
    load_jsonl.load_source(RUN_A)
    _check_cleared_before_insert(rec, "run_a")


def test_load_jsonl_eval_rows_leave_rollups_alone(monkeypatch):
    """eval_mini rows never reach metrics_raw, so loading them must not wipe a run's rollups."""
    rec = Recorder()
    monkeypatch.setattr(load_jsonl, "ch_Exec", rec)
    monkeypatch.setattr(load_jsonl, "parse_source", lambda source, run_id_override=None: {
        "target_table": "eval_mini", "run_id": "run_a", "source_file": "eval.jsonl", "rows": [],
        "jsonl_lines": 0, "metric_rows": 0, "null_rows": 0})
    load_jsonl.load_source("eval.jsonl")
    assert not [s for s in rec.sql if re.match(r"ALTER TABLE \w+_agg DELETE", s)]


def test_load_node_logs_reload_clears_every_rollup(monkeypatch):
    rec = Recorder()
    monkeypatch.setattr(load_node_logs, "ch_exec", rec)
    load_node_logs.load_node_logs(NODE_LOG)
    _check_cleared_before_insert(rec, "health_sample_v5")


def _ch_available():
    try:
        return "1" in load_jsonl.ch_Exec("SELECT 1")
    except Exception:
        return False


@pytest.mark.skipif(not _ch_available(), reason="ClickHouse not reachable")
def test_live_reload_keeps_one_copy_in_rollups():
    run_id = "rollup_reload_check"
    try:
        for _ in range(2):
            load_jsonl.load_source(RUN_A, run_id_override=run_id)
        raw = int(load_jsonl.ch_Exec(
            f"SELECT count() FROM metrics_raw WHERE run_id = '{run_id}' AND value IS NOT NULL").strip())
        assert raw == 240
        for width in (10, 100, 1000, 10000):
            agg = int(load_jsonl.ch_Exec(
                f"SELECT countMerge(count_state) FROM metrics_rollup_{width}_agg WHERE run_id = '{run_id}'").strip())
            assert agg == raw, f"metrics_rollup_{width}_agg counts {agg} values for {raw} raw rows"
    finally:
        for table in ["metrics_raw", "ingest_manifest"] + _agg_tables():
            load_jsonl.ch_Exec(f"ALTER TABLE {table} DELETE WHERE run_id = '{run_id}' SETTINGS mutations_sync = 2")
