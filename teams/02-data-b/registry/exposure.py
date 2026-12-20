"""exposure.py - stage-to-source exposure reconciliation (review 92ed8006 4.6). Three authorities stay apart:

  physical   what was acquired, cleaned and tokenised (the inventory: immutable records and their native non-padding tokens);
  exposure   which record a stage may consume, how often, and what it actually consumed (request, assignment, commit);
  resource   how much a stage may spend (allocation.Ledger: balances, transfers, event-id charges).

A document stored once may be used by several stages: 10,000 physical tokens read in D1, D2 and D3 are 10,000 physical and 30,000 learner exposure. Neither number can stand in for the other.
SQLite (WAL, synchronous FULL) on one host. Tables: inventory(record), request(stage), assignment(stage, record, visit), commit_(event). Invariants enforced here:
  * a record is assigned only to a stage that requested its source and language, only if eligible (never a held-out or excluded id), and a parent problem is visited at most `parent_cap` times in total
    across ALL stages (a task and its variants share one parent);
  * a stage's assigned learner tokens never pass its requested tokens;
  * a commit is idempotent by event id (same payload: no-op; changed payload: refused), charges the stage ledger once, and records learner tokens (the whole non-padding record x passes) and
    supervised target tokens separately (targets are never added to the learner count);
  * reconcile() reports per stage and per source, per language shortfalls against the stage's obligations, and any committed exposure above physical supply x the source's reuse ceiling;
    a shortfall is reported as unfilled demand and is NEVER made up with more repeats.
"""
import json
import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS inventory(record TEXT PRIMARY KEY, source TEXT, parent TEXT, lang TEXT, tokens INTEGER, eligible INTEGER, reason TEXT);
CREATE TABLE IF NOT EXISTS request(stage TEXT PRIMARY KEY, tokens INTEGER, sources TEXT, langs TEXT, min_lang_tokens TEXT, source_reuse TEXT);
CREATE TABLE IF NOT EXISTS assignment(id INTEGER PRIMARY KEY AUTOINCREMENT, stage TEXT, record TEXT, visit INTEGER, passes INTEGER, UNIQUE(stage, record, visit));
CREATE TABLE IF NOT EXISTS commit_(event TEXT PRIMARY KEY, assignment INTEGER UNIQUE, learner INTEGER, targets INTEGER, status TEXT DEFAULT 'pending');
"""


class ExposureRefused(ValueError):
    pass


class Exposure:
    def __init__(self, path, charge=None, parent_cap=4, production=False):
        if production and charge is None:
            raise ExposureRefused("a production exposure ledger needs a funding authority (the allocation ledger's charge): exposure without a charge is offline planning only")
        self.db = sqlite3.connect(str(path), timeout=30, isolation_level=None)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self.charge, self.parent_cap = charge, parent_cap     # charge(stage, tokens, event_id): the allocation ledger's charge

    # ---- physical inventory (immutable) ----
    def add_record(self, record, source, parent, lang, tokens, eligible=True, reason=""):
        if not isinstance(tokens, int) or isinstance(tokens, bool) or tokens <= 0:
            raise ExposureRefused(f"{record}: tokens must be a positive integer")
        row = self.db.execute("SELECT * FROM inventory WHERE record=?", (record,)).fetchone()
        if row is not None:
            if (row["source"], row["parent"], row["lang"], row["tokens"]) != (source, parent, lang, tokens):
                raise ExposureRefused(f"record {record} is immutable: it was inventoried with other values")
            return False
        self.db.execute("INSERT INTO inventory VALUES(?,?,?,?,?,?,?)", (record, source, parent, lang, tokens, int(bool(eligible)), reason))
        return True

    def physical(self, source=None):
        q = "SELECT source, SUM(tokens) t FROM inventory WHERE eligible=1" + (" AND source=?" if source else "") + " GROUP BY source"
        return {r["source"]: r["t"] for r in self.db.execute(q, (source,) if source else ())}

    # ---- stage demand ----
    def request(self, stage, tokens, sources, langs=None, min_lang_tokens=None, source_reuse=None):
        if not isinstance(tokens, int) or isinstance(tokens, bool) or tokens < 0:
            raise ExposureRefused("a request's tokens must be a non-negative integer")
        for name, d in (("min_lang_tokens", min_lang_tokens), ("source_reuse", source_reuse)):
            for k_, v_ in (d or {}).items():
                if isinstance(v_, bool) or not isinstance(v_, (int, float)) or v_ < 0:
                    raise ExposureRefused(f"{name}[{k_}] must be a non-negative number")
        row = self.db.execute("SELECT * FROM request WHERE stage=?", (stage,)).fetchone()
        new = (tokens, json.dumps(sorted(sources)), json.dumps(sorted(langs or [])), json.dumps(min_lang_tokens or {}), json.dumps(source_reuse or {}))
        if row is not None and (row["tokens"], row["sources"], row["langs"], row["min_lang_tokens"], row["source_reuse"]) != new:
            if self.db.execute("SELECT 1 FROM assignment WHERE stage=?", (stage,)).fetchone():
                raise ExposureRefused(f"the request of stage {stage} is frozen: assignments already exist against it")
        self.db.execute("INSERT OR REPLACE INTO request VALUES(?,?,?,?,?,?)", (stage, tokens, json.dumps(sorted(sources)), json.dumps(sorted(langs or [])), json.dumps(min_lang_tokens or {}), json.dumps(source_reuse or {})))

    def _req(self, stage):
        r = self.db.execute("SELECT * FROM request WHERE stage=?", (stage,)).fetchone()
        if r is None:
            raise ExposureRefused(f"stage {stage!r} has no request: nothing may be assigned to it")
        return r

    # ---- assignment ----
    def assign(self, stage, record, passes=1):
        if type(passes) is not int or passes < 1:
            raise ExposureRefused("passes must be a positive integer")
        self.db.execute("BEGIN IMMEDIATE")                  # read, check and write are ONE transaction: two writers can never both pass the same check
        try:
            out = self._assign(stage, record, passes)
            self.db.execute("COMMIT")
            return out
        except BaseException:
            self.db.execute("ROLLBACK")
            raise

    def _assign(self, stage, record, passes):
        req = self._req(stage)
        rec = self.db.execute("SELECT * FROM inventory WHERE record=?", (record,)).fetchone()
        if rec is None:
            raise ExposureRefused(f"unknown record {record!r}")
        if not rec["eligible"]:
            raise ExposureRefused(f"{record} is not eligible ({rec['reason'] or 'excluded'})")
        if rec["source"] not in json.loads(req["sources"]):
            raise ExposureRefused(f"stage {stage} did not request source {rec['source']}")
        langs = json.loads(req["langs"])
        if langs and rec["lang"] not in langs:
            raise ExposureRefused(f"stage {stage} did not request language {rec['lang']}")
        visits = self.db.execute("SELECT COUNT(*) c FROM assignment a JOIN inventory i ON i.record=a.record WHERE i.parent=?", (rec["parent"],)).fetchone()["c"]
        if visits >= self.parent_cap:
            raise ExposureRefused(f"parent {rec['parent']} has been visited {visits} times: the cap is {self.parent_cap}")
        got = self.db.execute("SELECT COALESCE(SUM(i.tokens * a.passes), 0) s FROM assignment a JOIN inventory i ON i.record=a.record WHERE a.stage=?", (stage,)).fetchone()["s"]
        if got + rec["tokens"] * passes > req["tokens"]:
            raise ExposureRefused(f"stage {stage}: {got} + {rec['tokens'] * passes} learner tokens is over its request of {req['tokens']}")
        visit = self.db.execute("SELECT COUNT(*) c FROM assignment WHERE stage=? AND record=?", (stage, record)).fetchone()["c"] + 1
        cur = self.db.execute("INSERT INTO assignment(stage, record, visit, passes) VALUES(?,?,?,?)", (stage, record, visit, passes))
        return cur.lastrowid

    # ---- commit (actual durable exposure) ----
    def commit(self, event, assignment, learner_tokens, target_tokens):
        """Idempotent by event id and ONE commit per assignment. The row is written `pending` in its own transaction BEFORE the resource ledger is charged, then marked `charged`: a crash between
        the two is recovered by repeating the same call (the ledger charge is idempotent by event id), and a different event for the same assignment is refused while one is pending."""
        for name, v in (("learner_tokens", learner_tokens), ("target_tokens", target_tokens)):
            if type(v) is not int or v < 0:
                raise ExposureRefused(f"{name} must be a non-negative integer")
        if not event or not isinstance(event, str):
            raise ExposureRefused("a commit needs an event id")
        self.db.execute("BEGIN IMMEDIATE")
        try:
            row = self.db.execute("SELECT a.*, i.tokens FROM assignment a JOIN inventory i ON i.record=a.record WHERE a.id=?", (assignment,)).fetchone()
            if row is None:
                raise ExposureRefused(f"unknown assignment {assignment}")
            if learner_tokens != row["tokens"] * row["passes"] or target_tokens > learner_tokens:
                raise ExposureRefused(f"commit {event}: learner tokens must be the whole record x passes ({row['tokens'] * row['passes']}) and targets cannot exceed them")
            old = self.db.execute("SELECT * FROM commit_ WHERE event=?", (event,)).fetchone()
            if old is not None and (old["assignment"], old["learner"], old["targets"]) != (assignment, learner_tokens, target_tokens):
                raise ExposureRefused(f"event {event} was used for another commit")
            if old is None:
                if self.db.execute("SELECT 1 FROM commit_ WHERE assignment=?", (assignment,)).fetchone():
                    raise ExposureRefused(f"assignment {assignment} is already committed (or pending) under another event: no double charge")
                self.db.execute("INSERT INTO commit_(event, assignment, learner, targets, status) VALUES(?,?,?,?, 'pending')", (event, assignment, learner_tokens, target_tokens))
            self.db.execute("COMMIT")
        except BaseException:
            self.db.execute("ROLLBACK")
            raise
        if old is not None and old["status"] == "charged":
            return False
        if self.charge is not None:
            self.charge(row["stage"], learner_tokens, event)          # the resource authority: balance, reserve and money stop are enforced there; supervised targets are NOT charged on top
        self.db.execute("UPDATE commit_ SET status='charged' WHERE event=?", (event,))
        return old is None

    def recover(self):
        """Re-apply every pending commit (a crash between the pending row and the charge). The ledger charge is idempotent by event id, so this never double-charges."""
        n = 0
        for r in self.db.execute("SELECT c.*, a.stage FROM commit_ c JOIN assignment a ON a.id=c.assignment WHERE c.status='pending'").fetchall():
            if self.charge is not None:
                self.charge(r["stage"], r["learner"], r["event"])
            self.db.execute("UPDATE commit_ SET status='charged' WHERE event=?", (r["event"],))
            n += 1
        return n

    # ---- reconciliation ----
    def reconcile(self):
        problems, stages, sources = [], {}, {}
        for req in self.db.execute("SELECT * FROM request"):
            st = req["stage"]
            q = self.db.execute("SELECT i.source, i.lang, a.passes, i.tokens, c.event IS NOT NULL committed, c.learner, c.targets FROM assignment a JOIN inventory i ON i.record=a.record LEFT JOIN commit_ c ON c.assignment=a.id WHERE a.stage=?", (st,)).fetchall()
            assigned = sum(r["tokens"] * r["passes"] for r in q)
            committed = sum(r["learner"] or 0 for r in q)
            by_lang = {}
            for r in q:
                if r["committed"]:
                    by_lang[r["lang"]] = by_lang.get(r["lang"], 0) + r["learner"]
            for lang, need in json.loads(req["min_lang_tokens"]).items():
                if by_lang.get(lang, 0) < need:
                    problems.append(f"{st}: language {lang} has {by_lang.get(lang, 0)} committed learner tokens, the obligation is {need}")
            pending = self.db.execute("SELECT COUNT(*) c FROM commit_ c JOIN assignment a ON a.id=c.assignment WHERE a.stage=? AND c.status='pending'", (st,)).fetchone()["c"]
            if pending:
                problems.append(f"{st}: {pending} commit(s) are pending (written, not yet charged): run recover()")
            if committed > req["tokens"]:
                problems.append(f"{st}: committed {committed} learner tokens, over its request of {req['tokens']} (overfill {committed - req['tokens']})")
            stages[st] = {"requested": req["tokens"], "assigned": assigned, "committed": committed, "targets": sum(r["targets"] or 0 for r in q), "unfilled": max(0, req["tokens"] - committed), "by_language": by_lang}
            for r in q:
                if r["committed"]:
                    sources[r["source"]] = sources.get(r["source"], 0) + r["learner"]
        physical = self.physical()
        for src, exp in sorted(sources.items()):
            ceiling = None
            for req in self.db.execute("SELECT source_reuse FROM request"):
                ceiling = json.loads(req["source_reuse"]).get(src, ceiling)
            if ceiling is not None and exp > physical.get(src, 0) * ceiling:
                problems.append(f"source {src}: exposure {exp} is over its physical supply {physical.get(src, 0)} x reuse ceiling {ceiling}")
        return {"stages": stages, "exposure_by_source": sources, "physical_by_source": physical, "problems": problems}
