"""The trainers' door to the global exposure budget (V3-PK-005): teams/02-data-b/registry/exposure_ledger.py behind a config block that is OFF by default.

Block (`train.exposure_budget` in the RL trainer, `--exposure-budget FILE.json` in the SFT job):
    {ledger_path, cap, contract, stage, source, language[, stage_caps]}
Absent or empty: no guard, nothing changes. Present: the trainer reserves the tokens of a step before dispatching it, records what the update really
processed, checkpoints the ledger with its own saved state (the checkpoint id is stored in that state), and rolls the ledger back to the last
checkpoint when a step fails (the attempt stays spent). A restart opens the same ledger path: the spent total, the open reservations and an older JSONL log are
read back, so a restart never resets the budget. A refused reservation raises ExposureRefused before any work is dispatched.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

TEAM = Path(__file__).resolve().parents[1]
_LEDGER = None
KEYS = {"ledger_path", "cap", "contract", "stage", "source", "language", "stage_caps"}
REQUIRED = ("ledger_path", "cap", "contract", "stage", "source", "language")


def _ledger_module():
    global _LEDGER
    if _LEDGER is None:
        spec = importlib.util.spec_from_file_location("g10_exposure_ledger", TEAM.parent / "02-data-b" / "registry" / "exposure_ledger.py")
        _LEDGER = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_LEDGER)
    return _LEDGER


class ExposureConfigError(ValueError):
    pass


def __getattr__(name):           # ExposureRefused is the ledger's own class (one identity for the trainer and its tests)
    if name == "ExposureRefused":
        return _ledger_module().ExposureRefused
    raise AttributeError(name)


def _check(block: dict) -> dict:
    unknown = set(block) - KEYS
    if unknown:
        raise ExposureConfigError(f"unknown exposure_budget keys {sorted(unknown)}")
    for k in REQUIRED:
        if block.get(k) in (None, ""):
            raise ExposureConfigError(f"exposure_budget.{k} is required")
    cap = block["cap"]
    if isinstance(cap, bool) or not isinstance(cap, int) or cap <= 0:
        raise ExposureConfigError("exposure_budget.cap must be a positive integer")
    for k in ("contract", "stage", "source", "language", "ledger_path"):
        if not isinstance(block[k], str):
            raise ExposureConfigError(f"exposure_budget.{k} must be a string")
    return block


def identity_of(block: dict) -> dict:
    """The budget declaration a saved state must agree on (part of the resume identity); the ledger path is a place, not an identity."""
    b = _check(dict(block))
    return {"contract": b["contract"], "cap": b["cap"], "stage": b["stage"], "source": b["source"], "language": b["language"],
            "stage_caps": dict(sorted((b.get("stage_caps") or {}).items()))}


def from_config(block, run_id: str):
    """None when the block is absent or empty (the budget is off)."""
    if not block:
        return None
    return ExposureGuard(_check(dict(block)), run_id)


class ExposureGuard:
    def __init__(self, block: dict, run_id: str):
        self.block, self.run_id = block, run_id
        self.ledger = _ledger_module().ExposureLedger(block["ledger_path"], block["cap"], block.get("stage_caps"), block["contract"])
        self._open = None            # (reservation id, event id) of the step in flight
        self._last_ckpt = None
        row = self.ledger.db.execute("SELECT v FROM meta WHERE k='frontier'").fetchone()
        self._last_ckpt = row[0] if row and row[0] else None

    # -- one step ------------------------------------------------------------------------------------------------
    def _attempt(self, step: int) -> int:
        like = f"{self.run_id}:step{step}:a%"
        n = self.ledger.db.execute("SELECT COUNT(*) FROM events WHERE event_id LIKE ?", (like,)).fetchone()[0]
        return n + self.ledger.db.execute("SELECT COUNT(*) FROM reservations WHERE rid LIKE ?", (like,)).fetchone()[0]

    def reserve(self, step: int, tokens: int) -> str:
        """Hold `tokens` before the step is dispatched; raises ExposureRefused when the cap would be passed (nothing is held then)."""
        if self._open is not None:
            raise RuntimeError("a step is already in flight: record() or fail() it first")
        rid = f"{self.run_id}:step{step}:a{self._attempt(step)}"
        self.ledger.reserve(rid, self.block["stage"], int(tokens))
        self._open = (rid, rid)
        return rid

    def record(self, processed: int, padding: int = 0, supervised: int = 0) -> None:
        rid, eid = self._open
        self.ledger.record(reservation_id=rid, event_id=eid, stage=self.block["stage"], source=self.block["source"], language=self.block["language"],
                           attempt=int(eid.rsplit(":a", 1)[1]), loaded=int(processed) + int(padding), processed=int(processed), padding=int(padding),
                           supervised_targets=int(supervised))
        self._open = None

    def fail(self) -> None:
        """A step failed: free the in-flight hold (a zero-token event, so the attempt is visible) and roll the ledger back to the last checkpoint:
        attempts since then leave the accepted lineage but stay spent."""
        if self._open is not None:
            rid, eid = self._open
            self.ledger.record(reservation_id=rid, event_id=eid, stage=self.block["stage"], source=self.block["source"], language=self.block["language"],
                               attempt=int(eid.rsplit(":a", 1)[1]), loaded=0, processed=0, padding=0, supervised_targets=0)
            self._open = None
        if self._last_ckpt:
            self.ledger.rollback(self._last_ckpt)

    # -- with the trainer's state ----------------------------------------------------------------------------------
    def checkpoint(self, tag: str) -> bool:
        ck = f"{self.run_id}:{tag}"
        made = self.ledger.checkpoint(ck, self._last_ckpt)
        self._last_ckpt = ck
        return made

    def state(self) -> dict:
        """Goes into the trainer's saved state next to the model: which ledger checkpoint this state belongs to."""
        return {"checkpoint": self._last_ckpt}

    def restore(self, state: dict | None) -> None:
        """A state was loaded: move the ledger's accepted lineage to the checkpoint that state belongs to. Spent never goes down."""
        ck = (state or {}).get("checkpoint")
        if ck:
            self.ledger.rollback(ck)
            self._last_ckpt = ck

    def identity(self) -> dict:
        return identity_of(self.block)

    def totals(self) -> dict:
        return self.ledger.totals()

    def summary(self) -> dict:
        t = self.totals()
        return {"spent": t["processed"], "reserved": t["reserved"], "accepted_lineage": t["accepted_lineage"], "cap": t["cap"], "events": t["events"]}
