"""End to end for the public page's "Paused" notice, on a live run loaded from Team 05's own metrics.jsonl.

The chain:
- the trainer's own metrics.jsonl: Team 05's row keys and no `time` field, as its JsonWriter writes them;
- the run's train.step events, written with Team 07's common/events.py `emit`, as the trainer writes them;
- clickhouse/load_jsonl.py and clickhouse/load_run_events.py, through their command lines, into ClickHouse;
- public-page/exporter.py `build_data`, as a read-only user with only the three grants of public-page/README.md;
- the page's own pauseText() from public-page/site/index.html, run with node at the current time.

    CLICKHOUSE_URL=http://127.0.0.1:8123 python3 \\
        teams/08-monitoring/jobs/2026-12-15-paused-step-events/e2e_paused_page.py --work WORK    (from the repo root)

Needs a local test ClickHouse server (the script creates and drops a user there) and node. It removes its rows and
its user at the end. Prints the run's last step time, the page's notice now and 11 minutes later (the page's
limit is 600 s), and each stage's time.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[4]
G8 = REPO / "teams/08-monitoring"
sys.path[:0] = [str(G8 / "clickhouse"), str(G8 / "public-page"), str(REPO / "teams/07-infrastructure")]

import exporter  # noqa: E402
import load_jsonl  # noqa: E402
import load_run_events  # noqa: E402
from common.events import emit  # noqa: E402  (Team 07's event writer, which the trainer uses)

GRANTS = ("metrics_raw", "run_events", "shard_composition")   # public-page/README.md, "ClickHouse access"


def page_notice(run, now_ms):
    """The page's own pauseText(run, now), from site/index.html, run with node."""
    page = (G8 / "public-page/site/index.html").read_text(encoding="utf8")
    func = re.search(r"function pauseText\(.*?\n", page).group(0)
    script = func + f"process.stdout.write(pauseText({json.dumps(run)}, {now_ms}));"
    return subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True).stdout


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--work", required=True, help="an empty folder for the run's files")
    ap.add_argument("--steps", type=int, default=300)
    a = ap.parse_args(argv)
    url = os.environ.get("CLICKHOUSE_URL", "http://127.0.0.1:8123")
    work = Path(a.work)
    work.mkdir(parents=True)
    run, user, password = f"e2e-paused-{os.getpid()}", f"e2e_paused_{os.getpid()}", secrets.token_hex(16)
    times = {}

    t = time.perf_counter()
    metrics = work / "train" / "metrics.jsonl"
    metrics.parent.mkdir()
    rows = [{"step": 0, "val/bpb": 3.1, "val/nll_nats": 1.0e6, "val/utf8_bytes": 465000}]
    rows += [{"step": s, "loss_ntp": 6.0 - s / 100, "gradient_norm": 1.0, "tokens_per_second": 5.0e4, "lr": 3e-4}
             for s in range(1, a.steps + 1)]
    metrics.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf8")
    os.environ.update(V5_EVENTS_DIR=str(work / "events"), RUN_ID=run)
    for step in range(a.steps // 3, a.steps + 1, a.steps // 3):
        emit("train.step", step=step, loss=6.0 - step / 100, step_s=1.0, first_after_start=step == a.steps // 3)
    times["write the run's files"] = time.perf_counter() - t

    t = time.perf_counter()
    load_jsonl.main([str(metrics), "--run-id", run, "--url", url])
    load_run_events.main(["--events", str(work / "events"), "--url", url])
    times["load_jsonl.py and load_run_events.py"] = time.perf_counter() - t
    try:
        load_jsonl.execute_sql_file(G8 / "clickhouse" / "shard_composition.sql", url=url)   # the page's third table
        load_jsonl.ch_Exec(f"CREATE USER {user} IDENTIFIED WITH sha256_password BY '{password}' "
                           "SETTINGS readonly = 1", url=url)
        for table in GRANTS:
            load_jsonl.ch_Exec(f"GRANT SELECT ON default.{table} TO {user}", url=url)
        os.environ.update(PUBLIC_CH_USER=user, PUBLIC_CH_PASSWORD=password, PUBLIC_CH_URL=url.rstrip("/") + "/")
        t = time.perf_counter()
        data = exporter.build_data(run, "E2E paused check")
        times["exporter build_data (all page queries)"] = time.perf_counter() - t
        now_ms = int(time.time() * 1000)
        notice = page_notice(data["run"], now_ms)
        n_events = sum(f.read_text(encoding="utf8").count('"train.step"') for f in (work / "events").glob("*.jsonl"))
        print(f"run {a.steps} steps, rows without time; train.step events written and loaded: {n_events}")
        print(f"now: {datetime.fromtimestamp(now_ms / 1000, timezone.utc):%Y-%m-%dT%H:%M:%SZ}")
        print(f"page last_step_time: {data['run'].get('last_step_time')}")
        print(f"page notice: {notice or '(none: the run reads as live)'}")
        later = page_notice(data["run"], now_ms + 11 * 60_000)
        print(f"page notice 11 min later, with no new step or event: {later or '(none)'}")
        for name, seconds in times.items():
            print(f"time: {name} {seconds:.2f} s")
    finally:
        load_jsonl.ch_Exec(f"DROP USER IF EXISTS {user}", url=url)
        for table in ("metrics_raw", "run_events", "ingest_manifest"):
            load_jsonl.ch_Exec(f"ALTER TABLE {table} DELETE WHERE run_id = '{run}' SETTINGS mutations_sync = 2",
                               url=url)
        load_jsonl.delete_run_rollups(run, url=url)


if __name__ == "__main__":
    main()
