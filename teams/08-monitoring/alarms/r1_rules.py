"""R1 alarms (TSAI, G8 3 Dec): no new step for 10 minutes, and node lost, plus a watcher that runs all five alarms.

Every rule in `alarms.py` runs when a metrics row arrives. A hung trainer writes no rows, so none of them runs. The
two rules here check the clock instead: the watcher calls `check(now)` every `interval_s` (60 s).

no_new_step (page)
    Tracks the newest metrics row: its `time` (MetricsWriter writes one per row) or, for a row without one, the
    clock when the watcher read it. Fires once when `now - that time >= stall_s` (default 600 s), naming the last
    step. Any later row re-arms it. It is armed only after the first row, so a slow model load or restore before the
    first step does not page; past `final_step` (the run's last step, if given) it stays quiet.
    Rows reach the file in flushes (MetricsWriter: every 10 steps; Team 5's own JsonWriter: every
    `flush_every_steps`, with no `time` field). With `time`, the stall counts from the newest step on disk; without
    it, from when the watcher read that step, so the page can come up to one check (60 s) later. Steps still in the
    writer's buffer are not on disk, so in a healthy run the newest row on disk can be one flush interval old:
    stall_s must be well above one flush interval, or a healthy run pages.

node_lost (page)
    Tracks when each node last wrote an event line (`v5-event/1`, as `common/events.py` writes them to
    `$V5_EVENTS_DIR`). A node is lost when it has written nothing for `lost_s` (default 300 s) while at least one
    other node wrote in that time. Fires once per node and re-arms when that node writes again. When every node goes
    quiet at once, nothing fires here: that is a stop or a hang, which no_new_step pages.
    Checkpoint lines are minutes apart, so each node needs a steady line: call `node_beacon()` once per step; it
    writes `node.alive` at most once per `every_s` (60 s). A node is named by its `node` field (NODE_RANK,
    GROUP_RANK or SLURM_NODEID), else by the order it was first seen: never by hostname.

Watcher
    Reads new lines from metrics.jsonl and the events directory (whole lines only; a torn last line waits for the
    next read), runs the rows through `alarms.AlarmMonitor` (loss spike, NaN or Inf, tokens/s drop, ...) and then
    the two clock rules. Each alarm is printed as one JSON line in the shape `alarms.py` prints, so
    `clickhouse/load_run_events.py --alarms` loads it as it is, and is passed to `notify.Router`.

Usage:
    python -I r1_rules.py --metrics run/metrics.jsonl --events $V5_EVENTS_DIR --run-id <run> --dry-run
    python -I r1_rules.py --metrics run/metrics.jsonl --events $V5_EVENTS_DIR --run-id <run> > alarms.jsonl
    python -I r1_rules.py --metrics run/metrics.jsonl --once --dry-run   (one read and one check, then exit)
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import glob
import json
import math
import os
from pathlib import Path
import socket
import sys
import time

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from alarms import AlarmMonitor  # noqa: E402

RULES = ("no_new_step", "node_lost")
EVENT_SCHEMA = "v5-event/1"
STALL_S = 600.0
LOST_S = 300.0
INTERVAL_S = 60.0
BEACON_S = 60.0
NODE_ENV = ("NODE_RANK", "GROUP_RANK", "SLURM_NODEID")


def _finite(v):
    if v is None or isinstance(v, bool):
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _step(v):
    if v is None or isinstance(v, bool):
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def _event_time(val):
    """v5-event time (ISO 8601 UTC, '...Z') -> Unix seconds, or None."""
    if not isinstance(val, str) or not val.strip():
        return None
    try:
        dt = datetime.fromisoformat(val.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


class NoNewStepMonitor:
    """Page when no new metrics row has arrived for stall_s seconds."""

    def __init__(self, stall_s=STALL_S, final_step=None):
        if stall_s <= 0:
            raise ValueError("stall_s must be > 0")
        self.stall_s = float(stall_s)
        self.final_step = final_step
        self.last_step = None
        self.last_time = None
        self._fired = False

    def observe(self, row, now):
        """One metrics row, read at clock time `now`."""
        step = _step(row.get("step"))
        if step is None:
            return
        t = _finite(row.get("time"))
        if t is None or t > now:   # no time, or a clock ahead of ours: use the time we read it
            t = now
        if self.last_time is None or t >= self.last_time:
            self.last_time = t
            self.last_step = step
            self._fired = False

    def check(self, now):
        if self.last_time is None or self._fired:
            return []
        if self.final_step is not None and self.last_step >= self.final_step:
            return []
        age = now - self.last_time
        if age < self.stall_s:
            return []
        self._fired = True
        return [{
            "step": self.last_step, "metric": "step", "rule": "no_new_step", "severity": "page",
            "value": round(age, 1), "stall_s": self.stall_s,
            "detail": f"no new step for {age:.0f} s (limit {self.stall_s:.0f} s); last step {self.last_step}",
        }]


class NodeLostMonitor:
    """Page when one node stops writing event lines while the others go on."""

    def __init__(self, lost_s=LOST_S):
        if lost_s <= 0:
            raise ValueError("lost_s must be > 0")
        self.lost_s = float(lost_s)
        self._last = {}       # node key -> last seen time
        self._index = {}      # node key -> node index shown in alarms
        self._fired = set()

    def _key(self, rec):
        node = rec.get("node")
        if node is not None and not isinstance(node, bool):
            try:
                return ("node", int(node))
            except (TypeError, ValueError):
                pass
        host = rec.get("host")
        return ("host", str(host)) if host else None

    def _name(self, key):
        if key[0] == "node":
            return key[1]
        if key not in self._index:
            self._index[key] = len(self._index)
        return self._index[key]

    def observe(self, rec, now=None):
        """One event line. Its own `time` counts; a line without one counts at `now`."""
        if rec.get("schema") != EVENT_SCHEMA:
            return
        key = self._key(rec)
        if key is None:
            return
        self._name(key)
        t = _event_time(rec.get("time"))
        if t is None:
            if now is None:
                return
            t = now
        if t > self._last.get(key, float("-inf")):
            self._last[key] = t
            self._fired.discard(key)

    def check(self, now, step=None):
        fresh = [k for k, t in self._last.items() if now - t < self.lost_s]
        if not fresh:
            return []
        out = []
        for key, t in sorted(self._last.items(), key=lambda kv: self._name(kv[0])):
            age = now - t
            if age < self.lost_s or key in self._fired:
                continue
            self._fired.add(key)
            name = self._name(key)
            out.append({
                "step": step, "metric": f"node_{name}", "rule": "node_lost", "severity": "page",
                "value": round(age, 1), "lost_s": self.lost_s, "node": name,
                "detail": (f"node {name} wrote no event line for {age:.0f} s (limit {self.lost_s:.0f} s) "
                           f"while {len(fresh)} other node(s) did"),
            })
        return out


class JsonlTail:
    """New whole JSON lines from a file, or from every *.jsonl file in a directory, since the last read."""

    def __init__(self, path):
        self.path = Path(path)
        self._pos = {}
        self.torn = 0

    def _files(self):
        if self.path.is_dir():
            return sorted(Path(p) for p in glob.glob(glob.escape(str(self.path)) + "/*.jsonl"))
        return [self.path] if self.path.exists() else []

    def read(self):
        out = []
        for f in self._files():
            pos = self._pos.get(f, 0)
            try:
                size = f.stat().st_size
            except OSError:
                continue
            if size < pos:      # file was replaced or cut: read it again from the start
                pos = 0
            with open(f, "rb") as fh:
                fh.seek(pos)
                data = fh.read()
            end = data.rfind(b"\n")
            if end < 0:
                continue
            self._pos[f] = pos + end + 1
            for line in data[:end].split(b"\n"):
                line = line.strip()
                if not line:
                    continue
                start = line.find(b"{")
                try:
                    rec = json.loads(line[start:]) if start >= 0 else None
                except json.JSONDecodeError:
                    rec = None
                if isinstance(rec, dict):
                    out.append(rec)
                else:
                    self.torn += 1
        return out


class Watcher:
    """Runs all R1 alarms over a run's files. `poll(now)` reads what is new, checks the clock rules, routes alarms."""

    def __init__(self, metrics=None, events=None, router=None, run_id="", stall_s=STALL_S, lost_s=LOST_S,
                 final_step=None, monitor=None):
        self.metrics = JsonlTail(metrics) if metrics else None
        self.events = JsonlTail(events) if events else None
        self.router = router
        self.run_id = run_id
        self.monitor = monitor if monitor is not None else AlarmMonitor()
        self.no_new_step = NoNewStepMonitor(stall_s, final_step)
        self.node_lost = NodeLostMonitor(lost_s)

    def poll(self, now=None):
        now = time.time() if now is None else now
        alarms = []
        if self.metrics:
            for row in self.metrics.read():
                step = _step(row.get("step"))
                if step is None:
                    continue
                metrics = {k: v for k, v in row.items() if k not in ("step", "time", "run_id")}
                alarms += self.monitor.step(step, **metrics)
                self.no_new_step.observe({**row, "step": step}, now)
        if self.events:
            for rec in self.events.read():
                self.node_lost.observe(rec, now)
        alarms += self.no_new_step.check(now)
        alarms += self.node_lost.check(now, step=self.no_new_step.last_step)
        if self.router is not None:
            for al in alarms:
                self.router.route(al, run_id=self.run_id)
        return alarms


def node_index():
    for name in NODE_ENV:
        val = os.environ.get(name)
        if val is not None and val.strip().lstrip("-").isdigit():
            return int(val)
    return None


_last_beacon = [None]


def node_beacon(every_s=BEACON_S, events_dir=None, clock=time.time, **fields):
    """Write one `node.alive` event line, at most once per every_s. Call it once per step on each node.

    Same line as `common/events.py` emit() writes, to the same place: `$V5_EVENTS_DIR/<host>-<pid>.jsonl`. A no-op
    when V5_EVENTS_DIR is unset. Returns the record written, or None.
    """
    now = clock()
    if _last_beacon[0] is not None and now - _last_beacon[0] < every_s:
        return None
    out_dir = events_dir or os.environ.get("V5_EVENTS_DIR")
    if not out_dir:
        return None
    _last_beacon[0] = now
    host = socket.gethostname()
    rec = {
        "schema": EVENT_SCHEMA,
        "time": datetime.fromtimestamp(now, timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
        "host": host,
        "run_id": os.environ.get("RUN_ID", ""),
        "job_id": os.environ.get("SLURM_JOB_ID", ""),
        "event": "node.alive",
        "node": node_index(),
        **fields,
    }
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"{host}-{os.getpid()}.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser(description="Watch a run's metrics.jsonl and event lines; print and route alarms.")
    ap.add_argument("--metrics", help="the run's metrics.jsonl")
    ap.add_argument("--events", help="the run's V5_EVENTS_DIR (event lines, one file per process)")
    ap.add_argument("--run-id", default="", help="shown in each message")
    ap.add_argument("--stall-s", type=float, default=STALL_S, help="no_new_step limit, seconds (default 600)")
    ap.add_argument("--lost-s", type=float, default=LOST_S, help="node_lost limit, seconds (default 300)")
    ap.add_argument("--final-step", type=int, help="the run's last step: no_new_step stays quiet after it")
    ap.add_argument("--interval", type=float, default=INTERVAL_S, help="seconds between checks (default 60)")
    ap.add_argument("--once", action="store_true", help="read and check once, then exit")
    ap.add_argument("--dry-run", action="store_true", help="print what each sender would send; send nothing")
    ap.add_argument("--rota", help="markdown file with the rota table (default: EVIDENCE_W5.md)")
    ap.add_argument("--no-notify", action="store_true", help="print alarms only; do not route them")
    args = ap.parse_args(argv)
    if not args.metrics and not args.events:
        ap.error("give --metrics, --events or both")

    router = None
    if not args.no_notify:
        import notify
        router = notify.router_from_env(dry_run=args.dry_run, rota_path=args.rota)
    w = Watcher(args.metrics, args.events, router, args.run_id, args.stall_s, args.lost_s, args.final_step)
    while True:
        for al in w.poll():
            print(json.dumps(al, sort_keys=True), flush=True)
        if args.once:
            return 0
        time.sleep(args.interval)


if __name__ == "__main__":
    sys.exit(main())
