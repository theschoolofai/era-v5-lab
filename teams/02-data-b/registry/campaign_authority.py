"""The one spending authority of the 10T campaign (V7-PK-004).

A ledger path is a local file; the same campaign label on two paths is two budgets. The authority is a small SQLite store that GRANTS each ledger
(by its own id, written into the ledger when it is made) a bounded allowance. The grants of all ledgers add up to at most the campaign total, so
two paid jobs that use different ledger files can never hold 10T each. A paid launch must hold a grant that covers its cap.

    python3 campaign_authority.py --authority AUTH.db grant --ledger LEDGER_PATH --stage pretrain --allowance 8300000000000
    python3 campaign_authority.py --authority AUTH.db show
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONTRACT = HERE / "campaign_contract_v1.json"


class AuthorityRefused(ValueError):
    pass


def load_contract(path=CONTRACT) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


class CampaignAuthority:
    def __init__(self, path, contract_file=CONTRACT):
        c = load_contract(contract_file)
        self.contract, self.total_cap = c["contract"], int(c["total_cap"])
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(self.path), timeout=60, isolation_level=None)
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT);
            CREATE TABLE IF NOT EXISTS grants (ledger_id TEXT PRIMARY KEY, stage TEXT NOT NULL, allowance INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS watermarks (ledger_id TEXT PRIMARY KEY, high_water INTEGER NOT NULL);
        """)
        self.db.execute("BEGIN IMMEDIATE")
        try:
            row = self.db.execute("SELECT v FROM meta WHERE k='contract'").fetchone()
            if row is None:
                self.db.execute("INSERT INTO meta VALUES ('contract', ?)", (self.contract,))
                self.db.execute("INSERT INTO meta VALUES ('total_cap', ?)", (str(self.total_cap),))
            elif row[0] != self.contract or int(self.db.execute("SELECT v FROM meta WHERE k='total_cap'").fetchone()[0]) != self.total_cap:
                raise AuthorityRefused(f"{self.path} belongs to another contract or total cap")
            self.db.execute("COMMIT")
        except BaseException:
            self.db.execute("ROLLBACK")
            raise

    def granted(self) -> int:
        return int(self.db.execute("SELECT COALESCE(SUM(allowance),0) FROM grants").fetchone()[0])

    def grant(self, ledger_id: str, stage: str, allowance: int) -> int:
        """Give a ledger an allowance. The same grant twice is a no-op; a different allowance for the same ledger, or a total above the campaign cap, is refused."""
        if isinstance(allowance, bool) or not isinstance(allowance, int) or allowance <= 0:
            raise AuthorityRefused(f"allowance must be a whole number > 0, not {allowance!r}")
        self.db.execute("BEGIN IMMEDIATE")
        try:
            row = self.db.execute("SELECT stage, allowance FROM grants WHERE ledger_id=?", (ledger_id,)).fetchone()
            if row is not None:
                if row != (stage, allowance):
                    raise AuthorityRefused(f"ledger {ledger_id[:12]} already holds {row[1]:,} for stage {row[0]!r}; a grant is never changed")
            else:
                if self.granted() + allowance > self.total_cap:
                    raise AuthorityRefused(f"granting {allowance:,} would put the grants at {self.granted() + allowance:,}, above the campaign total {self.total_cap:,}")
                self.db.execute("INSERT INTO grants VALUES (?,?,?)", (ledger_id, stage, allowance))
            self.db.execute("COMMIT")
        except BaseException:
            self.db.execute("ROLLBACK")
            raise
        return allowance

    def allowance_of(self, ledger_id: str):
        row = self.db.execute("SELECT allowance FROM grants WHERE ledger_id=?", (ledger_id,)).fetchone()
        return None if row is None else int(row[0])

    def require(self, ledger_id: str, cap: int) -> int:
        """The allowance of a ledger that wants to spend up to `cap`; refused when it holds no grant or the grant is smaller than the cap."""
        a = self.allowance_of(ledger_id)
        if a is None:
            raise AuthorityRefused(f"ledger {ledger_id[:12]} holds no grant from the campaign authority {self.path.name}")
        if cap > a:
            raise AuthorityRefused(f"ledger {ledger_id[:12]} is granted {a:,} and asks for a cap of {cap:,}")
        return a


    # -- V8-PK-001: spending is monotonic across a restore ---------------------------------------------------------------------------------------
    def watermark(self, ledger_id: str) -> int:
        """The most this authority has ever seen a ledger hold (spent plus open reservations). It never goes down."""
        row = self.db.execute("SELECT high_water FROM watermarks WHERE ledger_id=?", (ledger_id,)).fetchone()
        return 0 if row is None else int(row[0])

    def check_resume(self, ledger_id: str, committed: int) -> None:
        """Refuse a ledger that shows LESS committed work than this authority has seen for it: it was restored from an older snapshot (or a second copy of an
        older incarnation is running). Letting it run would spend the same allowance again. Reconcile it first (`reconcile`), which burns the difference."""
        seen = self.watermark(ledger_id)
        if committed < seen:
            raise AuthorityRefused(f"ledger {ledger_id[:12]} shows {committed:,} committed tokens but the authority has seen {seen:,}: it is an older snapshot or an older copy. "
                                   f"Run `campaign_authority.py reconcile` on it (the difference is burned, never refunded)")

    def note(self, ledger_id: str, committed: int, reserved: int = 0) -> None:
        """Record that the ledger has SPENT `committed` tokens (spent never goes down; an open reservation is not spent and may shrink when it is recorded) and holds
        `reserved` more. A ledger BEHIND the watermark is refused; the watermark only rises; spent plus reserved may not pass the grant."""
        self.db.execute("BEGIN IMMEDIATE")
        try:
            seen = self.watermark(ledger_id)
            if committed < seen:
                raise AuthorityRefused(f"ledger {ledger_id[:12]} shows {committed:,} committed tokens but the authority has seen {seen:,}: a stale incarnation is refused")
            allowance = self.allowance_of(ledger_id)
            if allowance is not None and committed + reserved > allowance:
                raise AuthorityRefused(f"ledger {ledger_id[:12]} holds {committed + reserved:,} tokens, above its grant of {allowance:,}")
            if committed > seen:
                self.db.execute("INSERT INTO watermarks VALUES (?,?) ON CONFLICT(ledger_id) DO UPDATE SET high_water=excluded.high_water", (ledger_id, committed))
            self.db.execute("COMMIT")
        except BaseException:
            self.db.execute("ROLLBACK")
            raise


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--authority", required=True, type=Path)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("grant")
    g.add_argument("--ledger", required=True, type=Path)
    g.add_argument("--stage", required=True)
    g.add_argument("--allowance", required=True, type=int)
    r = sub.add_parser("reconcile", help="burn the difference between the authority's watermark and a restored ledger, so it cannot spend the same allowance again")
    r.add_argument("--ledger", required=True, type=Path)
    sub.add_parser("show")
    a = ap.parse_args(argv)
    auth = CampaignAuthority(a.authority)
    if a.cmd == "show":
        print(json.dumps({"total_cap": auth.total_cap, "granted": auth.granted()}))
        return 0
    sys.path.insert(0, str(HERE))
    import exposure_ledger as el
    if a.cmd == "grant":
        if isinstance(a.allowance, bool) or a.allowance <= 0 or a.allowance > auth.total_cap:
            sys.exit(f"refused: allowance must be between 1 and the campaign total {auth.total_cap:,}")
    if a.cmd == "grant":
        # the ledger is made with the authority's own contract and the allowance as its immutable cap (V8-PK-002); a ledger that already exists must match
        try:
            led = el.ExposureLedger(a.ledger, a.allowance, None, auth.contract)
            auth.grant(led.ledger_id, a.stage, a.allowance)
        except (AuthorityRefused, el.ExposureRefused) as e:
            sys.exit(f"refused: {e}")
        print(json.dumps({"ledger_id": led.ledger_id, "stage": a.stage, "allowance": a.allowance, "granted": auth.granted(), "contract": auth.contract}))
        return 0
    # reconcile
    try:
        import sqlite3
        db = sqlite3.connect(str(a.ledger) + ".db")
        row = db.execute("SELECT v FROM meta WHERE k='ledger_id'").fetchone()
        db.close()
        if row is None:
            sys.exit("refused: that is not an exposure ledger")
        lid = row[0]
        allowance = auth.allowance_of(lid)
        if allowance is None:
            sys.exit(f"refused: ledger {lid[:12]} holds no grant")
        led = el.ExposureLedger(a.ledger, allowance, None, auth.contract)
        t = led.totals()
        committed = int(t["processed"])
        seen = auth.watermark(lid)
        burn = max(0, seen - committed)
        if burn:
            led.record(event_id=f"reconcile:{lid[:12]}:{seen}", stage="reconcile", source="burn", language="n/a", loaded=burn, processed=burn)
        auth.note(lid, committed + burn, int(t["reserved"]))
    except (AuthorityRefused, el.ExposureRefused) as e:
        sys.exit(f"refused: {e}")
    print(json.dumps({"ledger_id": lid, "burned": burn, "committed": committed + burn}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
