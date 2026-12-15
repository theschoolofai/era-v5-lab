"""Two rounds of metrics/watch.py (--once, a new process each time) with RUN_ID unset: the second round is a restart.
A watcher that reads back its own alert.fired events sends nothing in round 2.

    python3 -B restart_without_run_id.py <teams/07-infrastructure> <events folder> <new alerts folder>

The events folder is the one time_watch.py writes (142,565 events).
"""
import json
import os
import subprocess
import sys
from pathlib import Path

TEAM7, EVENTS, ALERTS = (Path(p).resolve() for p in sys.argv[1:4])
ALERTS.mkdir(parents=True, exist_ok=True)

env = {k: v for k, v in os.environ.items() if k != "RUN_ID"}
env.update(V5_EVENTS_DIR=str(ALERTS), V5_ALERT_WEBHOOK="")
cmd = [sys.executable, "-B", "metrics/watch.py", "--events", str(EVENTS), "--run", "v5main", "--nodes", "2",
       "--interval-s", "600", "--once"]
for k in range(2):
    p = subprocess.run(cmd, cwd=TEAM7, env=env, capture_output=True, text=True, timeout=600)
    alerts = [json.loads(x)["id"] for x in p.stdout.splitlines() if x.startswith("{")]
    print(f"round {k + 1}: exit {p.returncode}, alerts {alerts}")
    if p.returncode:
        print(p.stderr[-2000:])
