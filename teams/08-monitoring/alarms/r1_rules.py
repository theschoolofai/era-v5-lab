"""R1 alarms (TSAI, G8 3 Dec, and the 08 closure list, 4 Dec 19:20 IST): no new step for 10 minutes, node lost (a
Spot node taken away), a data part that fails twice, a data part that exceeds its time, and a worker with no event,
plus a watcher that runs them with
the row rules of alarms.py (loss spike, NaN or Inf, tokens/s drop).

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

data_part_failed (page)
    Data-run parts (Team 2's stream_v1.py). Its store keeps `state/<part>.json` per part: status and attempt; every
    try of a part adds 1 to attempt, and a try that fails writes status "failed". The rule fires once per part when a
    part is "failed" at attempt `fail_limit` (2) or later: it has failed twice, across runs too, and its data is not
    in the run. It also counts `part.failed` / `data.part.failed` event lines that carry `part` (one per attempt).

part_overdue (page)
    Data-run parts (stream_v1.py), next to data_part_failed: a part whose current attempt has been in progress for
    `part_limit_s` (default 3,600 s) or more. In progress: `state/<part>.json` is downloading, downloaded, processed or
    uploaded, and the store has no `done/<part>.json` (a done part's state stays "uploaded"; the watcher reads the
    store's done/ folder next to state/ for that). The time counts from the attempt's `started`. stream_v1's heartbeat
    keeps renewing the claim of a stage that never ends, so no other worker takes the part and no other rule fires:
    this is the alarm for a hung download, stage or upload. Fires once per part and attempt; a new attempt re-arms it,
    and a part that finishes or fails is no longer watched. Set the limit above the slowest healthy part.
    It also fires, at once, when stream_v1 itself ended a part's stage for its time: the state is failed with
    stream_v1's StageTimeout text ("ran past its deadline of N s" or "made no progress for N s"). stream_v1's stage
    deadline (default max(7,200 s, input bytes / 20,000 B/s)) and stall limit (1,800 s) cover stages only; this
    rule's clock covers the whole attempt, download and upload included. Without this, a timed-out part would page
    only when it had failed twice (data_part_failed).

worker_no_event (page)
    Data-run workers. Each worker writes `worker.alive` with its `worker` id (`worker_beacon(id)`, at most once a
    minute). Fires once per worker that has written no event for `silent_s` (default 600 s), and, for each worker
    named in `expected` (the launcher's worker ids), when it has written none since the watch started. A worker that
    writes `worker.done` or `worker.stopped` is no longer watched (idle shutdown at the end of the run), until it
    writes a later event (`worker.alive`): worker ids are reused, so a restarted worker is watched again. Event times decide,
    not the order lines are read in (files are read in name order); an end at the same time as an alive wins. A paged
    worker re-arms when it writes again. node_lost ignores lines that carry `worker`, so the two rules never mix.

Watcher
    Reads new lines from metrics.jsonl and the events directory (whole lines only; a torn last line waits for the
    next read), runs the rows through `alarms.AlarmMonitor` (loss spike, NaN or Inf, tokens/s drop, ...) and then
    the two clock rules. The trainer writes expert_load only every --expert-load-every steps, so moe_routing counts
    snapshots (#2062): the gap between snapshots is --moe-gap, or else the step gap between the first two rows that
    carry expert_load (kept in --state), and the patience is --moe-patience-steps (default 1,000, the rule's 1,000
    steps) turned into snapshots at that gap (20 at a gap of 50). --bound and --indic-* reach AlarmMonitor as in
    `alarms.py --jsonl`, and a monitor rebuilt from --state keeps them. One bound is on by default (DEFAULT_BOUNDS):
    update_weight_ratio above 1e-2 warns, so private panel 24 has an alarm on the main run; a --bound for the same
    metric replaces it, and --no-default-bounds turns it off. Each alarm is printed as one JSON line in the shape `alarms.py` prints, so
    `clickhouse/load_run_events.py --alarms` loads it as it is, and is passed to `notify.Router`.

Usage:
    python -I r1_rules.py --metrics run/metrics.jsonl --events $V5_EVENTS_DIR --run-id <run> --dry-run
    python -I r1_rules.py --metrics run/metrics.jsonl --events $V5_EVENTS_DIR --run-id <run> > alarms.jsonl
    python -I r1_rules.py --metrics run/metrics.jsonl --once --dry-run   (one read and one check, then exit)
    python -I r1_rules.py --run-dir $V5_OUT_ROOT/<run> --state $V5_OUT_ROOT/<run>/r1_state.json --run-id <run>
        (main run: one metrics.jsonl per attempt, <job>.<restart>/train/; follows the newest attempt)
    python -I r1_rules.py --parts <store>/state --events $V5_EVENTS_DIR --expect-workers w0,w1 --dry-run   (data run)
"""
from __future__ import annotations

import hashlib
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
from alarms import AlarmMonitor, parse_bound  # noqa: E402

RULES = ("no_new_step", "node_lost", "data_part_failed", "part_overdue", "worker_no_event")
PART_IN_PROGRESS = ("downloading", "downloaded", "processed", "uploaded")
PART_LIMIT_S = 3600.0
STAGE_TIMEOUT_TEXT = ("ran past its deadline of", "made no progress for")   # stream_v1 StageTimeout messages
PART_FAILED_EVENTS = ("part.failed", "data.part.failed")
WORKER_END_EVENTS = ("worker.done", "worker.stopped")
FAIL_LIMIT = 2
SILENT_S = 600.0
EVENT_SCHEMA = "v5-event/1"
STALL_S = 600.0
LOST_S = 300.0
INTERVAL_S = 60.0
BEACON_S = 60.0
STATE_SCHEMA = "v5-r1-watch/1"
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
        self._index = {}      # host-only key -> node index shown in alarms
        self._host_nodes = {} # host -> set of known node indices on that host
        self._fired = set()

    def _node_int(self, rec):
        node = rec.get("node")
        if node is not None and not isinstance(node, bool):
            try:
                return int(node)
            except (TypeError, ValueError):
                pass
        return None

    def _name(self, key):
        if key[0] == "node":
            return key[1]
        if key not in self._index:
            used = {k[1] for k in self._last if k[0] == "node"} | set(self._index.values())
            idx = 0
            while idx in used:
                idx += 1
            self._index[key] = idx
        return self._index[key]

    def _record(self, key, t):
        self._name(key)
        if t > self._last.get(key, float("-inf")):
            self._last[key] = t
            self._fired.discard(key)

    def observe(self, rec, now=None):
        """One event line. Its own `time` counts; a line without one counts at `now`."""
        if rec.get("schema") != EVENT_SCHEMA or rec.get("worker") is not None:   # data workers: worker_no_event
            return
        t = _event_time(rec.get("time"))
        if t is None:
            if now is None:
                return
            t = now
        node = self._node_int(rec)
        host = str(rec["host"]) if rec.get("host") else None
        if node is not None:
            key = ("node", node)
            if host:
                self._host_nodes.setdefault(host, set()).add(node)
                host_key = ("host", host)
                if host_key in self._last:
                    prev_t = self._last.pop(host_key)
                    self._fired.discard(host_key)
                    self._index.pop(host_key, None)
                    t = max(t, prev_t)
            self._record(key, t)
        elif host:
            known = self._host_nodes.get(host)
            if known:
                for n in known:
                    self._record(("node", n), t)
            else:
                self._record(("host", host), t)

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


class PartFailedMonitor:
    """Page once per data part that has failed `fail_limit` times."""

    def __init__(self, fail_limit=FAIL_LIMIT):
        if fail_limit < 1:
            raise ValueError("fail_limit must be >= 1")
        self.fail_limit = int(fail_limit)
        self._fails = {}      # part -> failed attempts seen (attempt numbers, or event times)
        self._fired = set()

    def observe(self, rec):
        part = rec.get("part")
        if not isinstance(part, str) or not part:
            return []
        if rec.get("schema") == EVENT_SCHEMA:
            if rec.get("event") not in PART_FAILED_EVENTS:
                return []
            attempt = _step(rec.get("attempt"))
            self._fails.setdefault(part, set()).add(attempt if attempt is not None else ("t", rec.get("time")))
            count = len(self._fails[part])
        elif rec.get("status") == "failed":           # stream_v1 state/<part>.json
            attempt = _step(rec.get("attempt"))
            if attempt is None:
                return []
            self._fails.setdefault(part, set()).add(attempt)
            count = max(attempt, len(self._fails[part]))
        else:
            return []
        if count < self.fail_limit or part in self._fired:
            return []
        self._fired.add(part)
        error = str(rec.get("error") or "")[:120]
        return [{
            "step": None, "metric": part, "rule": "data_part_failed", "severity": "page", "value": count,
            "fail_limit": self.fail_limit,
            "detail": (f"data part {part} failed {count} times (limit {self.fail_limit})"
                       + (f": {error}" if error else "")),
        }]


class PartOverdueMonitor:
    """Page once per data part and attempt that has been in progress for part_limit_s or more."""

    def __init__(self, part_limit_s=PART_LIMIT_S):
        if part_limit_s <= 0:
            raise ValueError("part_limit_s must be > 0")
        self.part_limit_s = float(part_limit_s)
        self._running = {}    # part -> (attempt, started, stage)
        self._done = set()
        self._fired = set()   # (part, attempt)

    def observe(self, rec):
        """A stream_v1 state/<part>.json (status, attempt, started) or done/<part>.json (no status) record.
        Returns a hit when the state says stream_v1 ended a stage of this part for its time."""
        part = rec.get("part")
        if not isinstance(part, str) or not part:
            return []
        status = rec.get("status")
        if status is None and ("outputs" in rec or "counts" in rec or "at" in rec):   # a done marker
            self._done.add(part)
            self._running.pop(part, None)
            return []
        started = _event_time(rec.get("started"))
        if status in PART_IN_PROGRESS and started is not None and part not in self._done:
            self._running[part] = (_step(rec.get("attempt")), started, status)
            return []
        self._running.pop(part, None)                        # failed, or no usable start: not running
        error = str(rec.get("error") or "")
        attempt = _step(rec.get("attempt"))
        if status != "failed" or not any(t in error for t in STAGE_TIMEOUT_TEXT) or (part, attempt) in self._fired:
            return []
        self._fired.add((part, attempt))
        why = error.split(";")[0][:160]                      # "stage <name> ran past its deadline of N s"
        return [{
            "step": None, "metric": part, "rule": "part_overdue", "severity": "page", "value": None,
            "part_limit_s": self.part_limit_s, "attempt": attempt,
            "detail": f"data part {part} attempt {attempt} timed out in stream_v1: {why}",
        }]

    def check(self, now, step=None):
        out = []
        for part, (attempt, started, stage) in sorted(self._running.items()):
            age = now - started
            if age < self.part_limit_s or (part, attempt) in self._fired:
                continue
            self._fired.add((part, attempt))
            out.append({
                "step": step, "metric": part, "rule": "part_overdue", "severity": "page", "value": round(age, 1),
                "part_limit_s": self.part_limit_s, "attempt": attempt,
                "detail": (f"data part {part} attempt {attempt} has run for {age:.0f} s (limit "
                           f"{self.part_limit_s:.0f} s), last at stage {stage}"),
            })
        return out


class WorkerSilenceMonitor:
    """Page once per data worker that has written no event for silent_s."""

    def __init__(self, silent_s=SILENT_S, expected=()):
        if silent_s <= 0:
            raise ValueError("silent_s must be > 0")
        self.silent_s = float(silent_s)
        self.expected = [str(w) for w in expected]
        self._last = {}       # worker -> last event time
        self._end = {}        # worker -> time of its last worker.done / worker.stopped
        self._fired = set()
        self._start = None

    def observe(self, rec, now=None):
        worker = rec.get("worker")
        if rec.get("schema") != EVENT_SCHEMA or worker is None or isinstance(worker, bool):
            return
        worker = str(worker)
        t = _event_time(rec.get("time"))
        if t is None:
            if now is None:
                return
            t = now
        if rec.get("event") in WORKER_END_EVENTS:
            if t >= self._last.get(worker, float("-inf")):   # an end older than the newest line is an old run's
                self._end[worker] = t
        elif t > self._end.get(worker, float("inf")):
            del self._end[worker]          # a later event: the id runs again, so watch it again
        if t > self._last.get(worker, float("-inf")):
            self._last[worker] = t
            self._fired.discard(worker)

    def check(self, now, step=None):
        if self._start is None:
            self._start = now
        out = []
        for worker in sorted(set(self.expected) | set(self._last)):
            if worker in self._end or worker in self._fired:
                continue
            seen = worker in self._last
            age = now - (self._last[worker] if seen else self._start)
            if age < self.silent_s:
                continue
            self._fired.add(worker)
            what = (f"wrote no event for {age:.0f} s" if seen
                    else f"has written no event since the watch began, {age:.0f} s ago")
            out.append({
                "step": step, "metric": f"worker_{worker}", "rule": "worker_no_event", "severity": "page",
                "value": round(age, 1), "silent_s": self.silent_s, "worker": worker,
                "detail": f"worker {worker} {what} (limit {self.silent_s:.0f} s)",
            })
        return out


class JsonDirReader:
    """JSON files under a folder (a store's state/), each read again when its size or mtime changes."""

    def __init__(self, path):
        self.path = Path(path)
        self._seen = {}

    def read(self):
        out = []
        if not self.path.is_dir():
            return out
        for f in sorted(self.path.rglob("*.json")):
            try:
                st = f.stat()
            except OSError:
                continue
            sig = (st.st_size, st.st_mtime_ns)
            if self._seen.get(f) == sig:
                continue
            try:
                rec = json.loads(f.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue                               # a file being written: read it next time
            self._seen[f] = sig
            if isinstance(rec, dict):
                out.append(rec)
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


def attempt_key(name):
    """'<job>.<restart>' (the main run's per-attempt folder name) -> (job, restart) as numbers, else None."""
    job, dot, restart = str(name).partition(".")
    if dot and job.isdigit() and restart.isdigit():
        return int(job), int(restart)
    return None


KEEP_STEPS = 10_000     # fingerprints kept per run: far more than a restore goes back (one checkpoint interval)


def fingerprint(rec):
    return hashlib.blake2b(json.dumps(rec, sort_keys=True).encode("utf-8"), digest_size=8).hexdigest()


class RunDirTail:
    """Metrics rows of a run that writes a new metrics.jsonl on every attempt: <run_dir>/<job>.<restart>/train/.

    Follows the newest attempt that has a metrics.jsonl (by job, then restart, as numbers). A restored attempt trains
    the steps after its checkpoint again, so a step number already read is not a reason to skip a row: those rows are
    new training and go to the rules (TSAI's review of #1957). Only exact copies are skipped: at the start of a newly
    followed file, a row identical to one already read at that step (Team 07's drill files copy the rows up to the
    restore step). The first row that is not such a copy ends the copies for that file. A short fingerprint of each
    row read is kept for the last KEEP_STEPS steps and saved with --state, so a new watcher also knows the copies.
    A copy older than that is checked again: an alarm may repeat, none is missed.
    """

    def __init__(self, run_dir, last_step=None):
        self.run_dir = Path(run_dir)
        self.last_step = last_step
        self.attempt = None
        self._tail = None
        self._copying = False      # at the start of a newly followed file, until the first row that is not a copy
        self._seen = {}            # step -> fingerprints of the rows read at that step

    def _newest(self):
        best = None
        if not self.run_dir.is_dir():
            return None
        for d in self.run_dir.iterdir():
            key = attempt_key(d.name)
            if key and (d / "train" / "metrics.jsonl").is_file() and (best is None or key > best[0]):
                best = (key, d)
        return best[1] if best else None

    def _take(self, rows, out):
        for rec in rows:
            step = _step(rec.get("step"))
            mark = fingerprint(rec)
            if self._copying:
                if step is not None and mark in self._seen.get(step, ()):
                    continue                    # an exact copy of a row the rules already had
                self._copying = False
            out.append(rec)
            if step is not None:
                self._seen.setdefault(step, set()).add(mark)
                if self.last_step is None or step > self.last_step:
                    self.last_step = step
                if len(self._seen) > KEEP_STEPS + KEEP_STEPS // 10:
                    oldest = self.last_step - KEEP_STEPS
                    self._seen = {s: m for s, m in self._seen.items() if s > oldest}

    def seen_dict(self):
        return {str(s): sorted(m) for s, m in self._seen.items()}

    def load_seen(self, seen):
        self._seen = {}
        for s, marks in (seen or {}).items():
            step = _step(s)
            if step is not None and isinstance(marks, list):
                self._seen[step] = {str(m) for m in marks}

    def read(self):
        out = []
        newest = self._newest()
        if newest is not None and newest.name != self.attempt:
            if self._tail is not None:
                self._take(self._tail.read(), out)     # the old attempt's last whole lines first
            self.attempt = newest.name
            self._tail = JsonlTail(newest / "train" / "metrics.jsonl")
            self._copying = True
        if self._tail is not None:
            self._take(self._tail.read(), out)
        return out


# static_bound limits the watcher sets without a --bound flag. update_weight_ratio (||W_after - W_before|| / ||W_before||,
# written by Team 05's trainer on --expert-load-every steps, #2096) far above ~1e-3 per step is an early sign of unstable
# updates, before the loss spikes. Upper side only: during learning-rate warmup the ratio is near 0 by design, so a lower
# bound would fire at the start of every run. 1e-2 is the provisional value from the week 3 rotation
# (rotation_murthyap63-a11y.md); no run has measured it yet, so Team 08 may change it.
DEFAULT_BOUNDS = {"update_weight_ratio": (None, 1e-2)}
MOE_PATIENCE_STEPS = 1000   # alarms.py's moe_patience, which it documents in steps of an every-step log


def configure_moe(monitor, gap, patience_steps=MOE_PATIENCE_STEPS):
    """moe_routing for snapshots `gap` steps apart: two snapshots `gap` apart are consecutive, and the patience is
    `patience_steps` of training, ceil(patience_steps / gap) snapshots (#2062). Returns the patience in snapshots."""
    if int(gap) < 1:
        raise ValueError(f"the expert_load gap must be >= 1 step, got {gap}")
    monitor.moe_gap_steps = int(gap)
    monitor.moe_patience = max(1, math.ceil(patience_steps / int(gap)))
    return monitor.moe_patience


class Watcher:
    """Runs all R1 alarms over a run's files. `poll(now)` reads what is new, checks the clock rules, routes alarms."""

    def __init__(self, metrics=None, events=None, router=None, run_id="", stall_s=STALL_S, lost_s=LOST_S,
                 final_step=None, monitor=None, parts=None, fail_limit=FAIL_LIMIT, silent_s=SILENT_S,
                 expect_workers=(), run_dir=None, state=None, part_limit_s=PART_LIMIT_S, monitor_options=None,
                 moe_gap=None, moe_patience_steps=MOE_PATIENCE_STEPS, learn_moe_gap=None):
        if metrics and run_dir:
            raise ValueError("give metrics or run_dir, not both")
        self.metrics = JsonlTail(metrics) if metrics else (RunDirTail(run_dir) if run_dir else None)
        self.events = JsonlTail(events) if events else None
        self.parts = JsonDirReader(parts) if parts else None
        self.done = JsonDirReader(Path(parts).parent / "done") if parts else None   # the store's done markers
        self.part_failed = PartFailedMonitor(fail_limit)
        self.part_overdue = PartOverdueMonitor(part_limit_s)
        self.worker_silence = WorkerSilenceMonitor(silent_s, expect_workers)
        self.router = router
        self.run_id = run_id
        # monitor_options: AlarmMonitor's settings (--bound, --indic-*), kept so a monitor rebuilt from the state file has
        # them too. moe_routing counts the trainer's expert_load snapshots (#2062): with moe_gap the monitor is set now;
        # without it the gap is learned from the first two expert_load rows, by default only for a monitor the watcher
        # builds (a monitor passed in keeps its own settings), or as learn_moe_gap says. The gap is kept in the state.
        self.monitor_options = dict(monitor_options or {})
        self.monitor = monitor if monitor is not None else AlarmMonitor(**self.monitor_options)
        self.moe_patience_steps = moe_patience_steps
        self.moe_gap = None
        self._moe_first = None
        self._moe_auto = moe_gap is None and (monitor is None if learn_moe_gap is None else bool(learn_moe_gap))
        if moe_gap is not None:
            self._set_moe_gap(moe_gap)
        self.no_new_step = NoNewStepMonitor(stall_s, final_step)
        self.node_lost = NodeLostMonitor(lost_s)
        self.state = Path(state) if state else None
        if self.state is not None:
            self._load_state()

    def state_dict(self):
        """What a new watcher process needs to go on where this one stopped (row-rule memory, stall clock)."""
        nns = self.no_new_step
        return {"schema": STATE_SCHEMA, "monitor": self.monitor.state_dict(),
                "last_step": getattr(self.metrics, "last_step", None),
                "attempt": getattr(self.metrics, "attempt", None),
                "seen": self.metrics.seen_dict() if isinstance(self.metrics, RunDirTail) else {},
                "no_new_step": {"last_step": nns.last_step, "last_time": nns.last_time, "fired": nns._fired},
                # parts already paged by part_overdue: a restarted watcher re-reads every state/ file, and must not page
                # the same part and attempt again
                "part_overdue_fired": sorted([p, a] for p, a in self.part_overdue._fired),
                "moe": {"gap": self.moe_gap, "first": self._moe_first}}

    def _load_state(self):
        try:
            st = json.loads(self.state.read_text(encoding="utf-8"))
            if not isinstance(st, dict) or st.get("schema") != STATE_SCHEMA:
                raise ValueError("not a watcher state")
            monitor = AlarmMonitor(**self.monitor_options)
            monitor.load_state_dict(st["monitor"])
        except FileNotFoundError:
            return
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f"r1_rules: ignoring state file {self.state}: {exc}", file=sys.stderr)
            return
        self.monitor = monitor
        moe = st.get("moe") or {}
        if self.moe_gap is not None:                    # given, or learned before: the rebuilt monitor needs it again
            self._set_moe_gap(self.moe_gap)
        elif _step(moe.get("gap")):
            self._set_moe_gap(_step(moe.get("gap")))
        elif self._moe_auto and _step(moe.get("first")) is not None:
            self._moe_first = _step(moe.get("first"))
        if isinstance(self.metrics, RunDirTail):
            self.metrics.last_step = _step(st.get("last_step"))
            self.metrics.load_seen(st.get("seen"))
        nns = st.get("no_new_step") or {}
        self.no_new_step.last_step = _step(nns.get("last_step"))
        self.no_new_step.last_time = _finite(nns.get("last_time"))
        self.no_new_step._fired = bool(nns.get("fired")) and self.no_new_step.last_time is not None
        fired = st.get("part_overdue_fired") or []            # absent in state files written before part_overdue
        self.part_overdue._fired = {(p, _step(a)) for p, a in fired if isinstance(p, str)}

    def _save_state(self):
        tmp = self.state.with_name(self.state.name + ".tmp")
        try:
            self.state.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(json.dumps(self.state_dict()), encoding="utf-8")
            os.replace(tmp, self.state)
        except OSError as exc:                         # never stop watching because the state cannot be saved
            print(f"r1_rules: cannot save state {self.state}: {exc}", file=sys.stderr)

    def _set_moe_gap(self, gap):
        self.moe_gap = int(gap)
        self._moe_auto = False
        return configure_moe(self.monitor, self.moe_gap, self.moe_patience_steps)

    def _learn_moe_gap(self, step):
        """Before the second expert_load row reaches the monitor, set moe_routing's gap to the step gap between the
        first two, so that row continues the first one's streak."""
        if self._moe_first is None:
            self._moe_first = step
        elif step > self._moe_first:
            patience = self._set_moe_gap(step - self._moe_first)
            print(f"r1_rules: expert_load every {self.moe_gap} steps: moe_routing needs {patience} bad snapshots in a "
                  f"row ({self.moe_patience_steps} steps)", file=sys.stderr, flush=True)

    def poll(self, now=None):
        now = time.time() if now is None else now
        alarms = []
        if self.metrics:
            for row in self.metrics.read():
                step = _step(row.get("step"))
                if step is None:
                    continue
                metrics = {k: v for k, v in row.items() if k not in ("step", "time", "run_id")}
                if self._moe_auto and "expert_load" in metrics:
                    self._learn_moe_gap(step)
                alarms += self.monitor.step(step, **metrics)
                self.no_new_step.observe({**row, "step": step}, now)
        if self.events:
            for rec in self.events.read():
                self.node_lost.observe(rec, now)
                self.worker_silence.observe(rec, now)
                alarms += self.part_failed.observe(rec)
        if self.parts:
            for rec in self.done.read():                   # done markers first: a finished part is not overdue
                self.part_overdue.observe(rec)
            for rec in self.parts.read():
                alarms += self.part_failed.observe(rec)
                alarms += self.part_overdue.observe(rec)
        alarms += self.no_new_step.check(now)
        alarms += self.node_lost.check(now, step=self.no_new_step.last_step)
        if self.parts:
            alarms += self.part_overdue.check(now)
        if self.events or self.worker_silence.expected:
            alarms += self.worker_silence.check(now, step=self.no_new_step.last_step)
        if self.router is not None:
            for al in alarms:
                self.router.route(al, run_id=self.run_id)
        if self.state is not None:
            self._save_state()
        return alarms


def node_index():
    for name in NODE_ENV:
        val = os.environ.get(name)
        if val is not None and val.strip().lstrip("-").isdigit():
            return int(val)
    return None


_last_beacon = {}


def node_beacon(every_s=BEACON_S, events_dir=None, clock=time.time, **fields):
    """Write one `node.alive` event line, at most once per every_s. Call it once per step on each node.

    Same line as `common/events.py` emit() writes, to the same place: `$V5_EVENTS_DIR/<host>-<pid>.jsonl`. A no-op
    when V5_EVENTS_DIR is unset. Returns the record written, or None.
    """
    return _beacon("node.alive", {"node": node_index(), **fields}, every_s, events_dir, clock)


def worker_beacon(worker, every_s=BEACON_S, events_dir=None, clock=time.time, end=False):
    """Write one `worker.alive` line for a data worker, at most once per every_s; call it once per part step.
    end=True writes `worker.done` (always), so worker_no_event stops watching this worker."""
    if end:
        _last_beacon.pop("worker.alive", None)
        return _beacon("worker.done", {"worker": str(worker)}, 0, events_dir, clock)
    return _beacon("worker.alive", {"worker": str(worker)}, every_s, events_dir, clock)


def _beacon(event, fields, every_s, events_dir, clock):
    now = clock()
    last = _last_beacon.get(event)
    if last is not None and now - last < every_s:
        return None
    out_dir = events_dir or os.environ.get("V5_EVENTS_DIR")
    if not out_dir:
        return None
    _last_beacon[event] = now
    host = socket.gethostname()
    rec = {
        "schema": EVENT_SCHEMA,
        "time": datetime.fromtimestamp(now, timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
        "host": host,
        "run_id": os.environ.get("RUN_ID", ""),
        "job_id": os.environ.get("SLURM_JOB_ID", ""),
        "event": event,
        **fields,
    }
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"{host}-{os.getpid()}.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser(description="Watch a run's metrics.jsonl and event lines; print and route alarms.")
    ap.add_argument("--metrics", help="the run's metrics.jsonl")
    ap.add_argument("--run-dir", help="a main run's <out_root>/<run> folder: follows <job>.<restart>/train/metrics.jsonl")
    ap.add_argument("--state", help="JSON file that keeps alarm memory across watcher restarts")
    ap.add_argument("--events", help="the run's V5_EVENTS_DIR (event lines, one file per process)")
    ap.add_argument("--run-id", default="", help="shown in each message")
    ap.add_argument("--stall-s", type=float, default=STALL_S, help="no_new_step limit, seconds (default 600)")
    ap.add_argument("--lost-s", type=float, default=LOST_S, help="node_lost limit, seconds (default 300)")
    ap.add_argument("--final-step", type=int, help="the run's last step: no_new_step stays quiet after it")
    ap.add_argument("--parts", help="a data run's state/ folder (stream_v1 state/<part>.json files)")
    ap.add_argument("--fail-limit", type=int, default=FAIL_LIMIT, help="data_part_failed: failures (default 2)")
    ap.add_argument("--part-limit-s", type=float, default=PART_LIMIT_S,
                    help="part_overdue: longest a part attempt may run, seconds (default 3600)")
    ap.add_argument("--silent-s", type=float, default=SILENT_S, help="worker_no_event limit, seconds (default 600)")
    ap.add_argument("--expect-workers", default="", help="comma-separated worker ids that must write events")
    ap.add_argument("--interval", type=float, default=INTERVAL_S, help="seconds between checks (default 60)")
    ap.add_argument("--once", action="store_true", help="read and check once, then exit")
    ap.add_argument("--dry-run", action="store_true", help="print what each sender would send; send nothing")
    ap.add_argument("--rota", help="markdown file with the rota table (default: EVIDENCE_W5.md)")
    ap.add_argument("--no-notify", action="store_true", help="print alarms only; do not route them")
    ap.add_argument("--moe-gap", type=int, default=None, metavar="STEPS",
                    help="steps between expert_load rows (the trainer's --expert-load-every); default: the gap between "
                         "the first two rows that carry it")
    ap.add_argument("--moe-patience-steps", type=int, default=MOE_PATIENCE_STEPS, metavar="STEPS",
                    help="moe_routing fires after this many steps of bad expert_load snapshots (default 1,000)")
    ap.add_argument("--bound", action="append", type=parse_bound, default=None, metavar="NAME:LO:HI",
                    help="static bound for one metric, as in alarms.py; an empty side is open; repeat once per metric. "
                         "Replaces the default for that metric (default: update_weight_ratio::0.01)")
    ap.add_argument("--no-default-bounds", action="store_true",
                    help="do not add DEFAULT_BOUNDS (update_weight_ratio above 1e-2); --bound flags still apply")
    ap.add_argument("--indic-target", type=float, default=None, help="indic_share target (alarms.py default 0.08)")
    ap.add_argument("--indic-tolerance", type=float, default=None, help="indic_share tolerance (default 0.01)")
    ap.add_argument("--indic-window", type=int, default=None, help="indic_share rolling window in batches (default 50)")
    args = ap.parse_args(argv)
    if args.moe_gap is not None and args.moe_gap < 1:
        ap.error("--moe-gap must be >= 1")
    if args.moe_patience_steps < 1:
        ap.error("--moe-patience-steps must be >= 1")
    if not (args.metrics or args.run_dir or args.events or args.parts):
        ap.error("give --metrics (or --run-dir), --events, --parts or a mix")
    if args.metrics and args.run_dir:
        ap.error("give --metrics or --run-dir, not both")

    router = None
    if not args.no_notify:
        import notify
        router = notify.router_from_env(dry_run=args.dry_run, rota_path=args.rota)
    options = {k: v for k, v in dict(indic_target=args.indic_target, indic_tolerance=args.indic_tolerance,
                                     indic_window=args.indic_window).items() if v is not None}
    bounds = {} if args.no_default_bounds else dict(DEFAULT_BOUNDS)
    bounds.update(dict(args.bound or []))
    if bounds:
        options["bounds"] = bounds
    w = Watcher(args.metrics, args.events, router, args.run_id, args.stall_s, args.lost_s, args.final_step,
                parts=args.parts, fail_limit=args.fail_limit, silent_s=args.silent_s,
                expect_workers=[x.strip() for x in args.expect_workers.split(",") if x.strip()],
                run_dir=args.run_dir, state=args.state, part_limit_s=args.part_limit_s, monitor_options=options,
                moe_gap=args.moe_gap, moe_patience_steps=args.moe_patience_steps)
    while True:
        for al in w.poll():
            print(json.dumps(al, sort_keys=True), flush=True)
        if args.once:
            return 0
        time.sleep(args.interval)


if __name__ == "__main__":
    sys.exit(main())
