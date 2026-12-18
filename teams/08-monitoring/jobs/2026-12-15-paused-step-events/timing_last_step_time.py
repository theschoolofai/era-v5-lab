"""Time the page's last_step_time query, main's and this branch's, on one large run in ClickHouse.

The run is made in the server (INSERT ... SELECT FROM numbers), with no Python loop over rows: --steps training steps
with five metrics each in metrics_raw (loss_ntp among them), and one train.step event per 60 steps in run_events.
Each query runs --repeat times, alternating, through the exporter's read_query; the medians are printed.

    CLICKHOUSE_URL=http://127.0.0.1:8123 python3 \\
        teams/08-monitoring/jobs/2026-12-15-paused-step-events/timing_last_step_time.py --steps 200000    (repo root)

Needs a local test ClickHouse server whose default user has no password. Removes its rows at the end.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import statistics
import sys
import time

REPO = Path(__file__).resolve().parents[4]
G8 = REPO / "teams/08-monitoring"
sys.path[:0] = [str(G8 / "clickhouse"), str(G8 / "public-page")]

import exporter  # noqa: E402
import load_jsonl  # noqa: E402
import load_run_events  # noqa: E402
import queries  # noqa: E402

MAIN_LAST_STEP_TIME = ("SELECT if(count() > 0, toUnixTimestamp64Milli(max(time)), NULL) AS last_step_ms FROM "
                       "metrics_raw WHERE run_id = {run:String} AND name = 'loss_ntp' AND step > 0 AND value IS NOT "
                       "NULL")   # main 33f1b039, public-page/queries.py


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--steps", type=int, default=200_000)
    ap.add_argument("--repeat", type=int, default=20)
    a = ap.parse_args(argv)
    url = os.environ.get("CLICKHOUSE_URL", "http://127.0.0.1:8123")
    os.environ.update(PUBLIC_CH_USER="default", PUBLIC_CH_PASSWORD="", PUBLIC_CH_URL=url.rstrip("/") + "/")
    run = f"timing-paused-{os.getpid()}"
    load_jsonl.ensure_schema(url=url)
    load_run_events.ensure_table(url=url)
    t = time.perf_counter()
    load_jsonl.ch_Exec(
        "INSERT INTO metrics_raw (run_id, step, time, name, value) SELECT '" + run + "', intDiv(number, 5) + 1, "
        "toDateTime64('2026-12-01 00:00:00', 3, 'UTC') + toIntervalSecond(intDiv(number, 5)), "
        "['loss_ntp', 'gradient_norm', 'lr', 'tokens_per_second', 'loss_mtp'][number % 5 + 1], toFloat64(number) "
        f"FROM numbers({a.steps * 5})", url=url)
    load_jsonl.ch_Exec(
        "INSERT INTO run_events (run_id, event_time, step, kind, event, severity, detail, source, event_key) SELECT '"
        + run + "', toDateTime64('2026-12-01 00:00:00', 3, 'UTC') + toIntervalSecond(number * 60), number * 60 + 1, "
        "'other', 'train.step', '', '{}', 'v5-event', toString(number) "
        f"FROM numbers({a.steps // 60})", url=url)
    made = time.perf_counter() - t
    try:
        took = {"main": [], "branch": []}
        answers = {}
        for _ in range(a.repeat):
            for name, sql in (("main", MAIN_LAST_STEP_TIME), ("branch", queries.LAST_STEP_TIME)):
                t = time.perf_counter()
                answers[name] = exporter.read_query(sql, run)[0]["last_step_ms"]
                took[name].append((time.perf_counter() - t) * 1000)
        print(f"run: {a.steps:,} steps x 5 metrics = {a.steps * 5:,} metrics_raw rows, {a.steps // 60:,} train.step "
              f"events; made in {made:.2f} s")
        for name in took:
            print(f"{name:6}: median {statistics.median(took[name]):.1f} ms, min {min(took[name]):.1f} ms over "
                  f"{a.repeat} runs; last_step_ms {answers[name]}")
    finally:
        for table in ("metrics_raw", "run_events"):
            load_jsonl.ch_Exec(f"ALTER TABLE {table} DELETE WHERE run_id = '{run}' SETTINGS mutations_sync = 2",
                               url=url)
        load_jsonl.delete_run_rollups(run, url=url)


if __name__ == "__main__":
    main()
