"""Global exposure ledger (V2-PK-007): the 10T counter that training updates must pass through.

One append-only JSONL file under an exclusive file lock. Every event carries a unique id; the state is the replay of the file,
so a restart, a retry or a stage change cannot reset it. Unit (the proposed meter of TOKEN_BUDGET_AND_LANGUAGE_CONTRACT.md):
native, non-padding input tokens a learner update attempt processed, counted before TST merging.

An event: {event_id, stage, source, language, attempt, loaded, processed, padding, supervised_targets, tst_members, aux_targets}.
  loaded == processed + padding is required (loaded is what the loader handed over, padding is not exposure);
  supervised_targets <= processed; tst_members and aux_targets are reported beside the meter and never added to it.
`commit(event_ids)` binds events to the accepted checkpoint lineage (processed stays; committed is a second counter).
`record` refuses (ExposureRefused) an event that would pass the global cap or its stage's cap, and an event id that comes again
with different numbers; the same id with the same numbers is a no-op (telemetry delivered twice counts once, a rerun after a
rollback has a new attempt id and counts again).
"""
import contextlib
import fcntl
import json
import os
from collections import defaultdict
from pathlib import Path

FIELDS = ("loaded", "processed", "padding", "supervised_targets", "tst_members", "aux_targets")


class ExposureRefused(ValueError):
    pass


class ExposureLedger:
    def __init__(self, path, cap, stage_caps=None):
        self.path, self.cap, self.stage_caps = Path(path), int(cap), dict(stage_caps or {})

    @contextlib.contextmanager
    def _locked(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(self.path) + ".lock", os.O_CREAT | os.O_RDWR)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            os.close(fd)

    def _events(self):
        if not self.path.exists():
            return []
        return [json.loads(l) for l in self.path.read_text(encoding="utf-8").splitlines() if l.strip()]

    @staticmethod
    def _state(events):
        seen, committed = {}, set()
        for e in events:
            if e.get("commit"):
                committed.update(e["commit"])
            else:
                seen[e["event_id"]] = e
        return seen, committed

    def record(self, **ev):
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
        with self._locked():
            seen, _ = self._state(self._events())
            old = seen.get(ev["event_id"])
            if old is not None:
                if {k: old.get(k) for k in ev} == ev:
                    return False                     # the same event delivered twice: counted once
                raise ExposureRefused(f"event id {ev['event_id']} came again with other numbers")
            total = sum(e["processed"] for e in seen.values())
            stage = sum(e["processed"] for e in seen.values() if e["stage"] == ev["stage"])
            if total + ev["processed"] > self.cap:
                raise ExposureRefused(f"event {ev['event_id']}: {ev['processed']:,} tokens on top of {total:,} pass the cap {self.cap:,}")
            sc = self.stage_caps.get(ev["stage"])
            if sc is not None and stage + ev["processed"] > sc:
                raise ExposureRefused(f"event {ev['event_id']}: stage {ev['stage']} would pass its ceiling {sc:,}")
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(ev, sort_keys=True) + "\n")
            return True

    def commit(self, event_ids):
        with self._locked():
            seen, _ = self._state(self._events())
            unknown = [i for i in event_ids if i not in seen]
            if unknown:
                raise ExposureRefused(f"commit of unknown event(s): {unknown[:3]}")
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"commit": sorted(event_ids)}) + "\n")

    def totals(self):
        """{"processed", "committed", counters, "by_stage", "by_source", "by_language", "cap"}."""
        seen, committed = self._state(self._events())
        out = {k: sum(e[k] for e in seen.values()) for k in FIELDS}
        out["committed"] = sum(e["processed"] for i, e in seen.items() if i in committed)
        for dim in ("stage", "source", "language"):
            d = defaultdict(int)
            for e in seen.values():
                d[e[dim]] += e["processed"]
            out["by_" + dim] = dict(sorted(d.items()))
        out["cap"] = self.cap
        out["events"] = len(seen)
        return out
