"""Time one round of metrics/watch.py (--once) on a large event folder: 90 days of the main run's step events
(one a minute), a commit every 600 s, two holds, two NaN trips, and the alert.fired events of an earlier watcher.

    python3 -B time_watch.py <teams/07-infrastructure> <events folder> <alerts folder>
"""
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

TEAM7, EVENTS, ALERTS = (Path(p).resolve() for p in sys.argv[1:4])
RUN = "v5main"


def iso(t):
    return datetime.fromtimestamp(t, timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


if not EVENTS.exists():
    EVENTS.mkdir(parents=True)
    t0 = time.time() - 90 * 86400
    rows = [{"time": iso(t0), "event": "train.started"}]
    for k in range(90 * 1440):
        t = t0 + 60 * (k + 1)
        rows.append({"time": iso(t), "event": "train.step", "step": k, "rank": 0, "step_s": 6.1})
        if k % 10 == 9:
            rows.append({"time": iso(t), "event": "checkpoint.committed", "step": k, "bytes": 1, "stall_s": 1.4,
                         "commit_latency_s": 2.0})
    rows += [{"time": iso(t0 + 86400), "event": "job.held", "cause": "crash_loop"},
             {"time": iso(t0 + 2 * 86400), "event": "job.held", "cause": "hang_loop"},
             {"time": iso(t0 + 3 * 86400), "event": "train.nonfinite", "step": 4000},
             {"time": iso(t0 + 4 * 86400), "event": "train.nonfinite", "step": 6000}]
    with open(EVENTS / "gpu-1-1.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps({"schema": "v5-event/1", "host": "gpu-1", "run_id": RUN, "job_id": "7", **r}) + "\n")
    print(f"wrote {len(rows):,} events")

env = {**os.environ, "V5_EVENTS_DIR": str(ALERTS), "RUN_ID": RUN, "V5_ALERT_WEBHOOK": ""}
cmd = [sys.executable, "-B", str(TEAM7 / "metrics" / "watch.py"), "--events", str(EVENTS), "--run", RUN, "--nodes", "2",
       "--interval-s", "600", "--once"]
for k in range(3):
    s = time.perf_counter()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
    wall = time.perf_counter() - s
    alerts = [json.loads(x)["id"] for x in p.stdout.splitlines() if x.startswith("{")]
    print(f"round {k + 1}: exit {p.returncode}, {wall:.2f} s, alerts {alerts}")
    if p.returncode:
        print(p.stderr[-2000:])
