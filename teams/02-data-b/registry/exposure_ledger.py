"""Global exposure budget (V2-PK-007, V3-PK-005): the 10T counter that training updates must pass through.

State is a small SQLite database (<path>.db): one row of maintained totals plus one row per event id, updated in one transaction, so a record costs
O(log N) however many events came before (the old design replayed the whole file for every record). <path> itself is an append-only JSONL audit log of
every accepted event, checkpoint and rollback; `replay(path)` rebuilds the totals from it off the hot path and `verify()` compares them.

Unit (the proposed meter of TOKEN_BUDGET_AND_LANGUAGE_CONTRACT.md): native, non-padding input tokens a learner update attempt processed, before TST merging.
`contract` (any string: unit, stage shares, model/run id) is bound at creation; a ledger opened with another contract is refused.

Lineage assumes ONE training branch is writing at a time (a single pending set); parallel branches need separate ledgers. Two counters are kept apart:
  spent      every real attempt, monotonic, never reduced by a rollback (this is what the cap protects);
  accepted   the attempts inside the active checkpoint lineage: checkpoint(ckpt, parent) adds the pending attempts of the current branch to the parent's
             accepted total; rollback(ckpt) moves the frontier to an earlier checkpoint and abandons the pending attempts (they stay spent).
reserve(reservation_id, stage, tokens) holds allowance before work is dispatched; record(..., reservation_id=...) turns it into spent. A reservation
that would pass the cap (spent + reserved) is refused. tst_members and aux_targets are reported beside the meter and never added to it.

An event: {event_id, stage, source, language, attempt, loaded, processed, padding, supervised_targets, tst_members, aux_targets}.
  loaded == processed + padding; supervised_targets <= processed. The same event id with the same numbers is a no-op (telemetry delivered twice counts
  once); with other numbers it is refused; a rerun after a rollback has a new attempt id and counts again.
"""
import json
import os
import sqlite3
import fcntl
from collections import defaultdict
from pathlib import Path

FIELDS = ("loaded", "processed", "padding", "supervised_targets", "tst_members", "aux_targets")


class ExposureRefused(ValueError):
    pass


class ExposureLedger:
    def __init__(self, path, cap, stage_caps=None, contract=None):
        self.path, self.cap, self.stage_caps = Path(path), int(cap), dict(stage_caps or {})
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(self.path) + ".db", timeout=60, isolation_level=None)
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT);
            CREATE TABLE IF NOT EXISTS events (event_id TEXT PRIMARY KEY, stage TEXT, source TEXT, language TEXT, loaded INT, processed INT, padding INT,
                supervised_targets INT, tst_members INT, aux_targets INT, committed INT DEFAULT 0, pending INT DEFAULT 1, abandoned INT DEFAULT 0);
            CREATE TABLE IF NOT EXISTS dim (kind TEXT, name TEXT, processed INT, PRIMARY KEY (kind, name));
            CREATE TABLE IF NOT EXISTS reservations (rid TEXT PRIMARY KEY, stage TEXT, tokens INT);
            CREATE TABLE IF NOT EXISTS checkpoints (ckpt TEXT PRIMARY KEY, parent TEXT, accepted INT);
        """)
        fresh = self.db.execute("SELECT 1 FROM sqlite_master WHERE name='meta'").fetchone() is not None and self.db.execute("SELECT 1 FROM meta WHERE k='contract'").fetchone() is None
        with self._txn():
            if self.db.execute("SELECT 1 FROM meta WHERE k='contract'").fetchone() is None:
                self.db.execute("INSERT INTO meta VALUES ('contract', ?)", (contract or "",))
                for k in FIELDS + ("reserved", "events"):
                    self.db.execute("INSERT OR IGNORE INTO meta VALUES (?, '0')", (k,))
                self.db.execute("INSERT OR IGNORE INTO meta VALUES ('frontier', '')")
                if fresh and self.path.exists() and self.path.stat().st_size:
                    self._import_log()                # V3-PK-005 review: an older JSONL log is the history; never start from zero
            elif contract is not None and self._meta("contract") != contract:
                raise ExposureRefused(f"the budget was created with contract {self._meta('contract')!r}, not {contract!r}")

    # -- plumbing ------------------------------------------------------------------------------------------------
    def _txn(self):
        ledger = self

        class T:
            def __enter__(self):
                self.fd = os.open(str(ledger.path) + ".lock", os.O_CREAT | os.O_RDWR)
                try:
                    fcntl.flock(self.fd, fcntl.LOCK_EX)
                    ledger.db.execute("BEGIN IMMEDIATE")
                    ledger._pending_log = []
                except BaseException:
                    os.close(self.fd)                  # a failed BEGIN must not leak the lock
                    raise

            def __exit__(self, et, ev, tb):
                try:
                    ledger.db.execute("ROLLBACK" if et else "COMMIT")
                    if not et:
                        for obj in ledger._pending_log:   # the audit log is written only after the commit: a failed commit leaves no log line
                            ledger._write_log(obj)
                finally:
                    ledger._pending_log = []
                    os.close(self.fd)                  # also when COMMIT raised
        return T()

    def _meta(self, k):
        row = self.db.execute("SELECT v FROM meta WHERE k=?", (k,)).fetchone()
        return row[0] if row else None

    def _add(self, k, n):
        self.db.execute("UPDATE meta SET v = CAST(v AS INTEGER) + ? WHERE k=?", (n, k))

    def _log(self, obj):
        self._pending_log.append(obj)

    def _write_log(self, obj):
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(obj, sort_keys=True) + "\n")

    def _import_log(self):
        """Rebuild the state from an older JSONL log that has no database yet (events without the audit marker, and the old commit lines)."""
        committed = set()
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            e = json.loads(line)
            if "commit" in e:
                committed.update(e["commit"])
            elif "event_id" in e and self.db.execute("SELECT 1 FROM events WHERE event_id=?", (e["event_id"],)).fetchone() is None:
                self.db.execute("INSERT INTO events (event_id,stage,source,language,loaded,processed,padding,supervised_targets,tst_members,aux_targets,pending) VALUES (?,?,?,?,?,?,?,?,?,?,0)",
                                (e["event_id"], e["stage"], e["source"], e["language"]) + tuple(e.get(k, 0) for k in FIELDS))
                for k in FIELDS:
                    self._add(k, e.get(k, 0))
                self._add("events", 1)
                for kind in ("stage", "source", "language"):
                    self._dim(kind, e[kind], e.get("processed", 0))
        self.db.executemany("UPDATE events SET committed=1 WHERE event_id=?", [(i,) for i in committed])

    def _dim(self, kind, name, n):
        self.db.execute("INSERT INTO dim VALUES (?,?,?) ON CONFLICT(kind, name) DO UPDATE SET processed = processed + ?", (kind, name, n, n))

    # -- allowance -----------------------------------------------------------------------------------------------
    def _headroom(self, stage, extra):
        spent, reserved = int(self._meta("processed")), int(self._meta("reserved"))
        if spent + reserved + extra > self.cap:
            raise ExposureRefused(f"{extra:,} tokens on top of {spent:,} spent and {reserved:,} reserved pass the cap {self.cap:,}")
        sc = self.stage_caps.get(stage)
        if sc is not None:
            used = (self.db.execute("SELECT processed FROM dim WHERE kind='stage' AND name=?", (stage,)).fetchone() or (0,))[0]
            held = (self.db.execute("SELECT COALESCE(SUM(tokens),0) FROM reservations WHERE stage=?", (stage,)).fetchone() or (0,))[0]
            if used + held + extra > sc:
                raise ExposureRefused(f"stage {stage} would pass its ceiling {sc:,}")

    def reserve(self, reservation_id, stage, tokens):
        """Hold `tokens` of allowance before dispatching work. Idempotent per reservation id; refused when spent + reserved would pass the cap."""
        tokens = int(tokens)
        with self._txn():
            old = self.db.execute("SELECT stage, tokens FROM reservations WHERE rid=?", (reservation_id,)).fetchone()
            if old:
                if old == (stage, tokens):
                    return False
                raise ExposureRefused(f"reservation {reservation_id} came again with other numbers")
            self._headroom(stage, tokens)
            self.db.execute("INSERT INTO reservations VALUES (?,?,?)", (reservation_id, stage, tokens))
            self._add("reserved", tokens)
            return True

    def record(self, reservation_id=None, **ev):
        for k in FIELDS:
            ev.setdefault(k, 0)
            if not isinstance(ev[k], int) or ev[k] < 0:
                raise ExposureRefused(f"{k} must be a whole number >= 0, not {ev[k]!r}")
        for k in ("event_id", "stage", "source", "language"):
            if not ev.get(k):
                raise ExposureRefused(f"event has no {k}")
        if ev["loaded"] != ev["processed"] + ev["padding"]:
            raise ExposureRefused(f"event {ev['event_id']}: loaded {ev['loaded']} is not processed {ev['processed']} + padding {ev['padding']}")
        if ev["supervised_targets"] > ev["processed"]:
            raise ExposureRefused(f"event {ev['event_id']}: more supervised targets than processed tokens")
        with self._txn():
            old = self.db.execute("SELECT " + ",".join(FIELDS) + ",stage,source,language FROM events WHERE event_id=?", (ev["event_id"],)).fetchone()
            if old is not None:
                if dict(zip(FIELDS + ("stage", "source", "language"), old)) == {k: ev[k] for k in FIELDS + ("stage", "source", "language")}:
                    return False                     # the same event delivered twice: counted once
                raise ExposureRefused(f"event id {ev['event_id']} came again with other numbers")
            held = 0
            if reservation_id:
                r = self.db.execute("SELECT tokens FROM reservations WHERE rid=?", (reservation_id,)).fetchone()
                if r:
                    held = r[0]
                    self.db.execute("DELETE FROM reservations WHERE rid=?", (reservation_id,))
                    self._add("reserved", -held)
            self._headroom(ev["stage"], ev["processed"])
            self.db.execute("INSERT INTO events (event_id,stage,source,language,loaded,processed,padding,supervised_targets,tst_members,aux_targets) VALUES (?,?,?,?,?,?,?,?,?,?)",
                            (ev["event_id"], ev["stage"], ev["source"], ev["language"]) + tuple(ev[k] for k in FIELDS))
            for k in FIELDS:
                self._add(k, ev[k])
            self._add("events", 1)
            for kind in ("stage", "source", "language"):
                self._dim(kind, ev[kind], ev["processed"])
            self._log(dict(ev, event=True))
            return True

    # -- lineage -------------------------------------------------------------------------------------------------
    def commit(self, event_ids):
        """Mark events as committed (kept for the older call sites). The lineage counters are checkpoint() and rollback()."""
        with self._txn():
            unknown = [i for i in event_ids if self.db.execute("SELECT 1 FROM events WHERE event_id=?", (i,)).fetchone() is None]
            if unknown:
                raise ExposureRefused(f"commit of unknown event(s): {unknown[:3]}")
            self.db.executemany("UPDATE events SET committed=1 WHERE event_id=?", [(i,) for i in event_ids])
            self._log({"commit": sorted(event_ids)})

    def checkpoint(self, ckpt_id, parent=None):
        """An accepted checkpoint: the pending attempts of this branch join the parent's accepted total (parent defaults to the frontier)."""
        with self._txn():
            if self.db.execute("SELECT 1 FROM checkpoints WHERE ckpt=?", (ckpt_id,)).fetchone():
                return False
            parent = self._meta("frontier") if parent is None else parent
            base = 0
            if parent:
                row = self.db.execute("SELECT accepted FROM checkpoints WHERE ckpt=?", (parent,)).fetchone()
                if row is None:
                    raise ExposureRefused(f"checkpoint {ckpt_id}: unknown parent {parent}")
                base = row[0]
            pend = self.db.execute("SELECT COALESCE(SUM(processed),0) FROM events WHERE pending=1").fetchone()[0]
            self.db.execute("INSERT INTO checkpoints VALUES (?,?,?)", (ckpt_id, parent or None, base + pend))
            self.db.execute("UPDATE events SET pending=0 WHERE pending=1")
            self.db.execute("UPDATE meta SET v=? WHERE k='frontier'", (ckpt_id,))
            self._log({"checkpoint": ckpt_id, "parent": parent or None})
            return True

    def rollback(self, ckpt_id):
        """Move the frontier to an earlier accepted checkpoint. Attempts since then stay spent; they leave the accepted lineage."""
        with self._txn():
            if self.db.execute("SELECT 1 FROM checkpoints WHERE ckpt=?", (ckpt_id,)).fetchone() is None:
                raise ExposureRefused(f"rollback to unknown checkpoint {ckpt_id}")
            self.db.execute("UPDATE events SET pending=0, abandoned=1 WHERE pending=1")
            self.db.execute("UPDATE meta SET v=? WHERE k='frontier'", (ckpt_id,))
            self._log({"rollback": ckpt_id})

    # -- reports -------------------------------------------------------------------------------------------------
    def totals(self):
        """{"processed" (spent), "accepted_lineage", "committed", counters, "reserved", "by_stage", "by_source", "by_language", "cap", "events"}."""
        out = {k: int(self._meta(k)) for k in FIELDS}
        out["committed"] = self.db.execute("SELECT COALESCE(SUM(processed),0) FROM events WHERE committed=1 AND abandoned=0").fetchone()[0]
        fr = self._meta("frontier")
        out["accepted_lineage"] = (self.db.execute("SELECT accepted FROM checkpoints WHERE ckpt=?", (fr,)).fetchone() or (0,))[0] if fr else 0
        out["frontier"] = fr
        out["reserved"] = int(self._meta("reserved"))
        for kind in ("stage", "source", "language"):
            out["by_" + kind] = dict(sorted(self.db.execute("SELECT name, processed FROM dim WHERE kind=?", (kind,)).fetchall()))
        out["cap"] = self.cap
        out["events"] = int(self._meta("events"))
        return out

    def verify(self):
        """Replay the audit log off the hot path and compare it with the maintained totals: [] when they agree."""
        got, problems = replay(self.path), []
        want = self.totals()
        for k in FIELDS:
            if got[k] != want[k]:
                problems.append(f"{k}: log {got[k]}, state {want[k]}")
        if got["accepted_lineage"] != want["accepted_lineage"]:
            problems.append(f"accepted_lineage: log {got['accepted_lineage']}, state {want['accepted_lineage']}")
        return problems


def replay(path):
    """Totals from the JSONL audit log alone (no database): spent counters and the accepted lineage."""
    tot = defaultdict(int)
    seen, pending, ckpts, frontier = set(), [], {}, ""
    for line in Path(path).read_text(encoding="utf-8").splitlines() if Path(path).exists() else []:
        e = json.loads(line)
        if e.get("event") or ("event_id" in e and "commit" not in e):
            if e["event_id"] in seen:
                continue
            seen.add(e["event_id"])
            for k in FIELDS:
                tot[k] += e.get(k, 0)
            pending.append(e.get("processed", 0))
        elif "checkpoint" in e:
            parent = e["parent"] or ""
            ckpts[e["checkpoint"]] = (ckpts[parent] if parent else 0) + sum(pending)
            pending, frontier = [], e["checkpoint"]
        elif "rollback" in e:
            pending, frontier = [], e["rollback"]
    out = {k: tot[k] for k in FIELDS}
    out["accepted_lineage"] = ckpts.get(frontier, 0) if frontier else 0
    return out
