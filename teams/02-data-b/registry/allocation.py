"""allocation.py - stage allocation profiles, reserve transfers and the separate accounting counters (review a91c74fc, 02_AGENT_DIRECTIVE_SCALING.md).

Three independent limits, never mixed:
  source plan   the p1536 planning units and the exact selected source bytes (run_manifest.py, caps files);
  learner plan  a hard ceiling of NATIVE non-padding learner passes over every stage (this file, the proposed profile);
  resource plan GPU-hours, CPU-hours and money, each a separate funded grant (a money stop overrides remaining tokens).

load(path)            validate a profile file; the approved one (era-stage-allocation/1, p1536 trillions) and the proposed one (/2, native passes) both load, each in its own unit
Ledger(path)          the durable, serialized transfer and charge ledger of a /2 profile: transfers are idempotent by id and never add to the ceiling, spent work only grows,
                      two concurrent requests that together exceed the balance cannot both commit, and reopening with another unit or ceiling is refused
Counters              the sixteen accounting counters, each its own number (RL generation, discard, update and verifier cost are recorded separately)
artifact_identity / allocation_identity   an artifact is identified by its inputs and transformation, an allocation by its budget: a budget change reuses artifacts, a transformation change invalidates them
reconcile_exposure    a stage-to-source table check: reuse across D1/D2/D3 does not multiply physical supply and a shortfall is reported, never filled by extra epochs
"""
import contextlib
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path

METERS = ("native_learner_passes",)
MANDATORY_STAGES = ("D1", "D2", "D3", "SFT", "preference", "RL", "unassigned_reserve")
COUNTERS = ("planned_p1536_tokens", "source_bytes_selected", "source_bytes_downloaded", "native_tokens_retained", "native_tokens_processed", "sft_supervised_tokens",
            "preference_prompt_tokens", "preference_branch_tokens", "rl_generated_tokens", "rl_discarded_tokens", "rl_update_tokens", "rl_search_flops", "rl_learning_flops",
            "verifier_cpu_seconds", "gpu_hours", "monetary_spend")
LEARNER_COUNTERS = ("rl_prompt_tokens", "rl_learner_tokens", "rl_unknown_usage_attempts", "rl_tool_observation_tokens")   # added 18 Dec; the profile keeps its sixteen
APPROVED_CEILING_TOKENS = 10_000_000_000_000


class AllocationRefused(ValueError):
    pass


def _no_dup_nan(pairs):
    d = {}
    for k, v in pairs:
        if k in d:
            raise AllocationRefused(f"duplicate key {k!r}")
        d[k] = v
    return d


def _loads(text):
    return json.loads(text, object_pairs_hook=_no_dup_nan, parse_constant=lambda c: (_ for _ in ()).throw(AllocationRefused(f"{c} is not a number")))


def digest(profile):
    body = {k: v for k, v in profile.items() if k not in ("sha256", "digest")}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _int(x, what):
    if isinstance(x, bool) or not isinstance(x, int) or x < 0:
        raise AllocationRefused(f"{what} must be an exact non-negative integer, got {x!r}")
    return x


def load(path):
    p = _loads(Path(path).read_text(encoding="utf-8"))
    if p.get("schema") == "era-stage-allocation/1":
        st = p.get("stages_t") or {}
        if not st or abs(sum(st.values()) - p["total_t"]) > 1e-6:
            raise AllocationRefused(f"{path}: the stage ceilings do not add up to the total")
        return dict(p, digest=digest(p))
    if p.get("schema") != "era-stage-allocation/2":
        raise AllocationRefused(f"{path}: not an era-stage-allocation/1 or /2")
    if p.get("meter") not in METERS:
        raise AllocationRefused(f"{path}: unsupported meter {p.get('meter')!r}")
    st = p.get("stages_tokens")
    if not isinstance(st, dict) or set(st) != set(MANDATORY_STAGES):
        raise AllocationRefused(f"{path}: stages must be exactly {MANDATORY_STAGES}")
    for k, v in st.items():
        _int(v, f"stage {k}")
    if _int(p.get("ceiling_tokens"), "ceiling_tokens") != APPROVED_CEILING_TOKENS:
        raise AllocationRefused(f"{path}: the ceiling is not the approved {APPROVED_CEILING_TOKENS}")
    if sum(st.values()) != p["ceiling_tokens"]:
        raise AllocationRefused(f"{path}: stages add up to {sum(st.values())}, not the ceiling {p['ceiling_tokens']}")
    unknown = set(p.get("counters") or ()) - set(COUNTERS)
    if unknown or set(COUNTERS) - set(p.get("counters") or ()):
        raise AllocationRefused(f"{path}: counters must be exactly the sixteen known ones (unknown: {sorted(unknown)})")
    rp = p.get("resource_policy") or {}
    if not 0 <= rp.get("rl_planning_share_of_modeled_compute", -1) <= 1:
        raise AllocationRefused(f"{path}: RL planning share must be between 0 and 1")
    return dict(p, digest=digest(p))


@contextlib.contextmanager
def _locked(path):
    lock = Path(str(path) + ".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    with open(lock, "a+") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lf, fcntl.LOCK_UN)


class Ledger:
    """Durable state of one /2 profile: balances per stage, applied transfer ids, spent per stage and the parent plan digest."""

    def __init__(self, path, profile=None):
        self.path = Path(path)
        with _locked(self.path):
            if self.path.exists():
                self.s = _loads(self.path.read_text(encoding="utf-8"))
                if profile is not None and (self.s["meter"] != profile["meter"] or self.s["ceiling_tokens"] != profile["ceiling_tokens"] or self.s["plan_digest"] != profile["digest"]):
                    raise AllocationRefused("the ledger was opened with another meter, ceiling or plan: a unit or ceiling is never changed on reopen")
            else:
                if profile is None or profile.get("schema") != "era-stage-allocation/2":
                    raise AllocationRefused("a new ledger needs a validated era-stage-allocation/2 profile")
                self.s = {"meter": profile["meter"], "ceiling_tokens": profile["ceiling_tokens"], "plan_digest": profile["digest"], "balance": dict(profile["stages_tokens"]),
                          "spent": {k: 0 for k in profile["stages_tokens"]}, "transfers": {}, "events": {}, "money_stop": None}
                self._save()

    def _save(self):
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(self.s, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        with open(tmp, "rb") as f:
            os.fsync(f.fileno())
        os.replace(tmp, self.path)

    def _reload(self):
        self.s = _loads(self.path.read_text(encoding="utf-8"))

    def total(self):
        return sum(self.s["balance"].values())

    def transfer(self, transfer_id, src, dst, amount):
        """Debit `src`, credit `dst` by the same amount. Idempotent by id (a replay has no effect). Only unspent allowance can move: spent work is never re-issued."""
        _int(amount, "amount")
        with _locked(self.path):
            self._reload()
            if transfer_id in self.s["transfers"]:
                t = self.s["transfers"][transfer_id]
                if (t["src"], t["dst"], t["amount"]) != (src, dst, amount):
                    raise AllocationRefused(f"transfer id {transfer_id} was used for another transfer")
                return False
            if src not in self.s["balance"] or dst not in self.s["balance"] or src == dst:
                raise AllocationRefused(f"unknown or equal stages {src!r} {dst!r}")
            if self.s["balance"][src] - self.s["spent"][src] < amount:
                raise AllocationRefused(f"{src} has {self.s['balance'][src] - self.s['spent'][src]} unspent tokens, {amount} requested")
            before = self.total()
            self.s["balance"][src] -= amount
            self.s["balance"][dst] += amount
            self.s["transfers"][transfer_id] = {"src": src, "dst": dst, "amount": amount}
            if self.total() != before or self.total() != self.s["ceiling_tokens"]:
                raise AllocationRefused("a transfer changed the total")
            self._save()
            return True

    def charge(self, stage, tokens, event_id, money_ok=True):
        """Record work done, once per `event_id`. Monotone; never above the stage's balance; refused once a money stop is set. The unassigned reserve is never charged: tokens must be
        transferred to a stage first. An identical replay (same id, stage, tokens) is a no-op and returns False; the same id with another payload is refused."""
        _int(tokens, "tokens")
        if not isinstance(event_id, str) or not event_id.strip():
            raise AllocationRefused("a charge needs a non-empty event id")
        if stage == "unassigned_reserve":
            raise AllocationRefused("the unassigned reserve cannot be charged: transfer it to a stage first")
        with _locked(self.path):
            self._reload()
            ev = self.s.setdefault("events", {})
            if event_id in ev:
                if (ev[event_id]["stage"], ev[event_id]["tokens"]) != (stage, tokens):
                    raise AllocationRefused(f"event id {event_id} was used for another charge")
                return False
            if self.s["money_stop"] or not money_ok:
                raise AllocationRefused(f"money stop: {self.s['money_stop'] or 'the funded grant is used'}")
            if stage not in self.s["spent"]:
                raise AllocationRefused(f"unknown stage {stage!r}")
            if self.s["spent"][stage] + tokens > self.s["balance"][stage]:
                raise AllocationRefused(f"{stage}: {self.s['spent'][stage]} + {tokens} is over its balance {self.s['balance'][stage]}")
            self.s["spent"][stage] += tokens
            ev[event_id] = {"stage": stage, "tokens": tokens, "payload_sha256": hashlib.sha256(f"{stage}\t{tokens}".encode()).hexdigest()}
            self._save()
            return True

    def stop_money(self, reason):
        with _locked(self.path):
            self._reload()
            self.s["money_stop"] = reason
            self._save()


class Counters:
    """The sixteen accounting counters, each a separate number. RL: every generated token is recorded once per attempt; what is kept for learning is counted again per optimisation pass."""

    def __init__(self):
        self.c = {k: 0 for k in COUNTERS + LEARNER_COUNTERS}

    def add(self, name, n):
        if name not in self.c:
            raise AllocationRefused(f"unknown counter {name!r}")
        if isinstance(n, bool) or not isinstance(n, (int, float)) or (isinstance(n, float) and not math.isfinite(n)) or n < 0:
            raise AllocationRefused(f"counter {name}: {n!r} is not a finite non-negative number")
        self.c[name] += n

    def rl_attempt(self, generated_tokens, retained, passes, failed=False, retried_tokens=0, prompt_tokens=None, tool_observation_tokens=0):
        """One attempt: its generated tokens (all of them, rejects too), whether it is kept, and how many optimisation passes the kept sequence gets. Failed or retried compute is charged.
        The learner meter is the NON-PADDING learner input per committed pass: (prompt + retained completion + tool observations) x passes. `rl_update_tokens` stays the completion-target count
        (generated x passes) and is a different number. An attempt whose prompt length is unknown (prompt_tokens=None) is counted in rl_unknown_usage_attempts and adds no learner tokens until reconciled."""
        self.add("rl_generated_tokens", generated_tokens + retried_tokens)
        if failed or not retained:
            self.add("rl_discarded_tokens", generated_tokens)
            return
        self.add("rl_update_tokens", generated_tokens * passes)
        if prompt_tokens is None:
            self.add("rl_unknown_usage_attempts", 1)
            return
        self.add("rl_prompt_tokens", prompt_tokens)
        self.add("rl_tool_observation_tokens", tool_observation_tokens)
        self.add("rl_learner_tokens", (prompt_tokens + generated_tokens + tool_observation_tokens) * passes)


def artifact_identity(inputs):
    """Identity of an artifact: source bytes and selected records, cleaner, tokenizer/codec, transformation policy, split and shard format. A BUDGET is not in it."""
    keys = ("selection", "source_sha256", "cleaner_sha256", "tokenizer_sha256", "transformation", "split", "shard_format")
    return hashlib.sha256(json.dumps({k: inputs.get(k) for k in keys}, sort_keys=True).encode()).hexdigest()


def allocation_identity(profile, ledger_state=None, artifacts=()):
    """Identity of an allocation revision: the profile, the reserve transfers so far and the (immutable) artifacts it references."""
    return hashlib.sha256(json.dumps({"profile": profile["digest"], "transfers": sorted((ledger_state or {}).get("transfers", {}).items()), "artifacts": sorted(artifacts)}, sort_keys=True).encode()).hexdigest()


def reconcile_exposure(rows, physical_tokens):
    """rows: [{source, stage, requested, repeats}] and physical_tokens {source: unique native tokens}. Returns (problems, unfilled). A source used by several stages reads its physical supply once;
    the sum of requested/repeats over stages may not exceed supply x the per-source reuse ceiling; a shortfall is reported as unfilled demand and is never made up with more epochs."""
    problems, unfilled, per = [], {}, {}
    for r in rows:
        per.setdefault(r["source"], []).append(r)
    for src, rs in per.items():
        supply = physical_tokens.get(src, 0)
        for r in rs:
            if r.get("repeats", 1) > r.get("reuse_ceiling", 4):
                problems.append(f"{src}/{r['stage']}: {r['repeats']} repeats is over its ceiling {r.get('reuse_ceiling', 4)}")
        want = sum(r["requested"] / max(1, r.get("repeats", 1)) for r in rs)
        if want > supply:
            unfilled[src] = int(want - supply)
    return problems, unfilled
