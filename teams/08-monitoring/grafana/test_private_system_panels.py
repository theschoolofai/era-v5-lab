"""Private panels 50 and up: the system feed from Team 07's metrics/sysmon.py (GPU, node, checkpoints, restarts).

The panels read `metrics_raw` only, for run ids such as `dryrun4-sys` that the sampler writes through
`clickhouse/watch_jsonl.py`. These tests check the JSON statically: unique ids, no overlap, the run and time
filters on every query, and that every metric name a query asks for is one the sampler writes (an unknown name
leaves a panel empty without any error).
"""
from __future__ import annotations

import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
PRIVATE_JSON = HERE / "private_v1.json"
FIRST = 50                                       # the first panel id of the system feed section
LAST = 73                                        # its last; the activation row (74 and up) follows it

# What metrics/sysmon.py writes (its module docstring). gpu_memory_used is mem_used_mib in bytes, made by load_jsonl.py.
FEED_NAMES = {
    "gpu_util_pct", "mem_used_mib", "mem_total_mib", "sm_clock_mhz", "mem_clock_mhz", "gpu_memory_used",
    "power_w", "temp_c",
    "cpu_count", "cpu_freq_mhz", "cpu_percent", "disk_free_bytes", "disk_used_bytes", "disk_total_bytes",
    "net_rx_bytes_per_s", "net_tx_bytes_per_s",
    "ckpt_step", "ckpt_duration_s", "ckpt_stall_s", "ckpt_bytes", "ckpt_loss", "ckpt_loss_step",
    "restart_count", "restore_step",
}


def _dash():
    return json.loads(PRIVATE_JSON.read_text(encoding="utf-8"))


def _feed_panels():
    return [p for p in _dash()["panels"] if FIRST <= p["id"] <= LAST and p["type"] != "row"]


def test_ids_are_unique_and_no_two_panels_overlap_anywhere_in_the_file():
    """The whole file, not only the system feed: a merge that moves panels cannot silently stack two on one spot."""
    d = _dash()
    ids = [p["id"] for p in d["panels"]]
    assert len(ids) == len(set(ids)), sorted({i for i in ids if ids.count(i) > 1})
    boxes = [(p["id"], p["gridPos"]["x"], p["gridPos"]["y"], p["gridPos"]["w"], p["gridPos"]["h"]) for p in d["panels"]]
    for _, x, y, w, h in boxes:
        assert x >= 0 and y >= 0 and w > 0 and h > 0 and x + w <= 24
    for i, a in enumerate(boxes):
        for b in boxes[i + 1:]:
            overlap = a[1] < b[1] + b[3] and b[1] < a[1] + a[3] and a[2] < b[2] + b[4] and b[2] < a[2] + a[4]
            assert not overlap, (a, b)


def test_the_system_feed_starts_below_every_other_panel():
    d = _dash()
    others = [p for p in d["panels"] if p["id"] < FIRST]
    ours = [p for p in d["panels"] if FIRST <= p["id"] <= LAST]
    assert min(p["gridPos"]["y"] for p in ours) >= max(p["gridPos"]["y"] + p["gridPos"]["h"] for p in others)


def test_every_query_reads_metrics_raw_with_the_run_and_time_filters():
    panels = _feed_panels()
    assert len(panels) == 19                # 6 stats, 4 GPU, 4 node, 3 checkpoint charts, 2 tables
    for p in panels:
        for t in p["targets"]:
            sql = t["rawSql"]
            assert set(re.findall(r"\b(?:FROM|JOIN)\s+([a-z_0-9]+)", sql)) == {"metrics_raw"}, p["title"]
            assert "run_id IN ($run)" in sql and "$__timeFilter(time)" in sql, p["title"]
            assert sql.count("(") == sql.count(")"), p["title"]


def test_every_metric_name_in_a_query_is_written_by_the_sampler():
    for p in _feed_panels():
        for t in p["targets"]:
            sql = t["rawSql"]
            used = set(re.findall(r"name = '([a-z_0-9]+)'", sql))
            for group in re.findall(r"name IN \(([^)]*)\)", sql):
                used |= set(re.findall(r"'([a-z_0-9]+)'", group))
            assert used, p["title"]
            assert used <= FEED_NAMES, (p["title"], used - FEED_NAMES)


def test_names_match_the_sampler_when_it_is_in_the_checkout():
    sysmon = HERE.parent.parent / "07-infrastructure" / "metrics" / "sysmon.py"
    if not sysmon.exists():
        return                                    # Team 07's sampler is a separate change; this runs once both are merged
    src = sysmon.read_text(encoding="utf-8")
    for name in FEED_NAMES - {"gpu_memory_used"}:
        assert name in src, f"{name} is not in metrics/sysmon.py"


def test_the_system_feed_text_has_no_em_or_en_dash():
    text = json.dumps([(p["title"], p.get("description", "")) for p in _feed_panels()], ensure_ascii=False)
    assert "\u2014" not in text and "\u2013" not in text


def test_the_checkpoint_table_shows_the_training_step_not_the_row_key():
    """The `step` of a checkpoint or restore row is the event time in milliseconds (sysmon.py), not the training
    step. The table must read ckpt_step; the raw step column may only appear in GROUP BY."""
    table = next(p for p in _dash()["panels"] if p["title"] == "Checkpoints (newest first)")
    sql = table["targets"][0]["rawSql"]
    select = sql[len("SELECT"):sql.index(" FROM ")]
    assert re.search(r"maxIf\(value, name = 'ckpt_step'\) AS ckpt_step", select)
    assert not re.search(r"(^|[\s,])step\s*(,|$)", select), select                  # no bare `step` column in the SELECT list
    assert "'ckpt_step'" in sql.split("WHERE", 1)[1]                                 # and its rows are fetched
    assert "GROUP BY run_id, time, step" in sql                                       # two checkpoints in one millisecond stay apart
