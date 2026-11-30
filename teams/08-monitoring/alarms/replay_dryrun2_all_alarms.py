#!/usr/bin/env python3
"""Unified Week 5 alarm replay on real Dry Run 2 (`dryrun2-1234`, #869).

Demonstrates every Team 08 alarm rule (all 8 rules in `alarms.py` plus
`EvalLagMonitor.check()` in `eval_lag.py`) firing cleanly on a replay of
`teams/05-architecture/results/dryrun2-1234/metrics.jsonl`:

- Natural firings on unmodified `dryrun2-1234` (with `dryrun2_composition.py`, default settings):
  `indic_share`, `throughput_drop`, `spike_score`.
- Natural firings on unmodified `dryrun2-1234` with opt-in settings:
  `ema_z` (`ema_z_threshold=5.0`), `val_regression` (`val_regression_frac=0.02, val_patience=1`).
- Single-fault injected firings on isolated copies of `dryrun2-1234` for rules
  whose failure modes did not occur in the unmodified run (verified 0 firings unmodified):
  `non_finite`, `moe_routing`, `static_bound`, and `eval_lag` (via `EvalLagMonitor.check()`).

Usage:
    python -I teams/08-monitoring/alarms/replay_dryrun2_all_alarms.py
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
MONITORING = HERE.parent
REPO = MONITORING.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(MONITORING / "metrics_logger") not in sys.path:
    sys.path.insert(0, str(MONITORING / "metrics_logger"))

from alarms import AlarmMonitor
import eval_lag
from dryrun2_composition import add_composition

DEFAULT_METRICS = REPO / "teams/05-architecture/results/dryrun2-1234/metrics.jsonl"
DEFAULT_COMMITS = REPO / "teams/05-architecture/results/dryrun2-1234/commits.jsonl"

OPTIN_THRESHOLDS = {
    "ema_z_threshold": 5.0,
    "val_regression_frac": 0.02,
    "val_patience": 1,
    "moe_patience_injected": 3,
    "static_bound_gpu_alloc_gb": (0.0, 20.0),
    "eval_lag_interval_s": 600.0,
    "eval_lag_intervals": 2.0,
}

ALL_RULES = (
    "indic_share",
    "throughput_drop",
    "spike_score",
    "ema_z",
    "val_regression",
    "non_finite",
    "moe_routing",
    "static_bound",
    "eval_lag",
)


class _StubbedEvalLagMonitor(eval_lag.EvalLagMonitor):
    """Runs the real `EvalLagMonitor.check()` logic against in-memory batch/eval state."""

    def __init__(self, run_id: str, *, interval_s: float = 600.0, intervals: float = 2.0) -> None:
        super().__init__(
            lambda _sql: "",
            interval_s=interval_s,
            intervals=intervals,
            label="tier-a",
            runs={run_id: run_id},
            write=False,
        )
        self._run_id = run_id
        self.batches: list[eval_lag.Batch] = []
        self.eval_step: int | None = None
        self.eval_loaded_ms: int | None = None

    def _newest_batches(self) -> dict[str, tuple[int, int]]:
        if not self.batches:
            return {}
        last = self.batches[-1]
        return {self._run_id: (last.seen_ms, last.last_step)}

    def _newest_scores(self) -> dict[str, tuple[int, int]]:
        if self.eval_step is None or self.eval_loaded_ms is None:
            return {}
        return {self._run_id: (self.eval_step, self.eval_loaded_ms)}

    def _batches(self, to_read: dict[str, tuple[tuple[str, ...], int]]) -> dict[str, list[eval_lag.Batch]]:
        out: dict[str, list[eval_lag.Batch]] = {}
        for run, (_members, low_step) in to_read.items():
            out[run] = [b for b in self.batches if b.last_step >= low_step]
        return out


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_enriched(metrics_path: Path) -> list[dict]:
    with metrics_path.open("r", encoding="utf-8") as f:
        return list(add_composition(f))


def _replay(rows: list[dict], monitor: AlarmMonitor) -> list[dict]:
    fired: list[dict] = []
    for row in rows:
        step = int(row["step"])
        payload = {k: v for k, v in row.items() if k != "step"}
        if "val/bpb" in payload and "validation_bpb" not in payload:
            payload["validation_bpb"] = payload["val/bpb"]
        fired.extend(monitor.step(step, **payload))
    return fired


def _replay_eval_lag(
    rows: list[dict],
    commits: list[dict],
    *,
    stall_after_step: int | None,
) -> list[dict]:
    """Replay real `dryrun2-1234` step wall-times through `EvalLagMonitor.check()`.

    Uses only observed `perf/step_ms` values (step 0 has no `perf/step_ms` and adds 0 ms).
    When `stall_after_step` is None, Tier A scores every commit in `commits.jsonl` on arrival.
    When `stall_after_step` is set, Tier A stops advancing after that commit step.
    """
    commit_steps = sorted({int(c["step"]) for c in commits})
    commit_set = set(commit_steps)
    monitor = _StubbedEvalLagMonitor(
        "dryrun2-1234",
        interval_s=OPTIN_THRESHOLDS["eval_lag_interval_s"],
        intervals=OPTIN_THRESHOLDS["eval_lag_intervals"],
    )
    t_ms = 1_795_800_000_000  # deterministic base epoch ms
    paged_events: list[dict] = []

    for row in rows:
        step = int(row["step"])
        raw_step_ms = row.get("perf/step_ms")
        if raw_step_ms is not None:
            t_ms += max(int(round(float(raw_step_ms))), 1)
        elif step > 0:
            raise ValueError(f"missing perf/step_ms on training step {step}")

        monitor.batches.append(eval_lag.Batch(seen_ms=t_ms, first_step=step, last_step=step))

        if step in commit_set:
            if stall_after_step is None or step <= stall_after_step:
                monitor.eval_step = step
                monitor.eval_loaded_ms = t_ms

        for chk in monitor.check(now_ms=t_ms):
            if chk.paged:
                paged_events.append(chk.event())

    return paged_events


def run_all_replays(
    metrics_path: Path = DEFAULT_METRICS,
    commits_path: Path = DEFAULT_COMMITS,
) -> dict:
    """Run natural + single-fault-injected replays across all 9 Team 08 alarm rules."""
    rows = _load_enriched(metrics_path)
    commits = [json.loads(ln) for ln in commits_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    events_by_rule: dict[str, dict] = {}
    unmodified_injected_counts: dict[str, int] = {}

    # 1) Natural replay on unmodified dryrun2-1234 (default settings + composition enrichment)
    natural_events = _replay(rows, AlarmMonitor())
    for ev in natural_events:
        events_by_rule.setdefault(ev["rule"], {**ev, "source": "natural_dryrun2"})

    # 2) Natural opt-in ema_z on unmodified dryrun2-1234
    ema_events = [
        e for e in _replay(rows, AlarmMonitor(ema_z_threshold=OPTIN_THRESHOLDS["ema_z_threshold"]))
        if e["rule"] == "ema_z"
    ]
    if ema_events:
        events_by_rule["ema_z"] = {**ema_events[0], "source": "natural_dryrun2_optin"}

    # 3) Natural opt-in val_regression on unmodified dryrun2-1234
    vr_events = [
        e for e in _replay(
            rows,
            AlarmMonitor(
                val_regression_frac=OPTIN_THRESHOLDS["val_regression_frac"],
                val_patience=OPTIN_THRESHOLDS["val_patience"],
            ),
        )
        if e["rule"] == "val_regression"
    ]
    if vr_events:
        events_by_rule["val_regression"] = {**vr_events[0], "source": "natural_dryrun2_optin"}

    # 4) non_finite: verify 0 firings unmodified, then inject 1 NaN loss_ntp at step 1221
    unmodified_injected_counts["non_finite"] = sum(1 for e in natural_events if e["rule"] == "non_finite")
    nf_rows = copy.deepcopy(rows)
    nf_rows[-1]["loss_ntp"] = float("nan")
    nf_events = [e for e in _replay(nf_rows, AlarmMonitor()) if e["rule"] == "non_finite"]
    if nf_events:
        events_by_rule["non_finite"] = {**nf_events[0], "source": "injected_1step_nan"}

    # 5) moe_routing: verify 0 firings unmodified (moe_patience=3), then inject dead expert at steps 1219..1221
    unmodified_injected_counts["moe_routing"] = sum(
        1 for e in _replay(rows, AlarmMonitor(moe_patience=OPTIN_THRESHOLDS["moe_patience_injected"]))
        if e["rule"] == "moe_routing"
    )
    moe_rows = copy.deepcopy(rows)
    sample_el = next(r["expert_load"] for r in moe_rows if "expert_load" in r)
    n_experts = (
        len(sample_el[0])
        if isinstance(sample_el, list) and sample_el and isinstance(sample_el[0], list)
        else len(sample_el)
    )
    dead_layer = [0.0] + [1.0 / (n_experts - 1)] * (n_experts - 1)
    for idx in range(len(moe_rows) - 3, len(moe_rows)):
        moe_rows[idx]["expert_load"] = {"layer_0": list(dead_layer)}
    moe_events = [
        e for e in _replay(moe_rows, AlarmMonitor(moe_patience=OPTIN_THRESHOLDS["moe_patience_injected"]))
        if e["rule"] == "moe_routing"
    ]
    if moe_events:
        events_by_rule["moe_routing"] = {**moe_events[0], "source": "injected_dead_expert"}

    # 6) static_bound: verify 0 firings unmodified, then inject gpu_alloc_gb > 20.0 GiB at step 1221
    bound = OPTIN_THRESHOLDS["static_bound_gpu_alloc_gb"]
    unmodified_injected_counts["static_bound"] = sum(
        1 for e in _replay(rows, AlarmMonitor(bounds={"gpu_alloc_gb": bound}))
        if e["rule"] == "static_bound"
    )
    sb_rows = copy.deepcopy(rows)
    sb_rows[-1]["gpu_alloc_gb"] = 24.5
    sb_events = [
        e for e in _replay(sb_rows, AlarmMonitor(bounds={"gpu_alloc_gb": bound}))
        if e["rule"] == "static_bound"
    ]
    if sb_events:
        events_by_rule["static_bound"] = {**sb_events[0], "source": "injected_bound_breach"}

    # 7) eval_lag via real EvalLagMonitor.check(): verify 0 pages unmodified, then stall Tier A after first commit > 0
    unmodified_injected_counts["eval_lag"] = len(_replay_eval_lag(rows, commits, stall_after_step=None))
    first_commit = next((int(c["step"]) for c in commits if int(c["step"]) > 0), 155)
    lag_events = _replay_eval_lag(rows, commits, stall_after_step=first_commit)
    if lag_events:
        events_by_rule["eval_lag"] = {**lag_events[0], "source": "injected_tier_a_stall"}

    return {
        "metrics_file": str(metrics_path.relative_to(REPO)),
        "metrics_sha256": _sha256(metrics_path),
        "steps": len(rows),
        "natural_count": len(natural_events),
        "unmodified_injected_counts": unmodified_injected_counts,
        "eval_lag_episode_pages": len(lag_events),
        "events_by_rule": events_by_rule,
    }


def main() -> int:
    res = run_all_replays()
    print("# Unified Week 5 alarm replay on real dryrun2-1234 (#869)")
    print(f"# input: {res['metrics_file']} ({res['steps']} rows, sha256={res['metrics_sha256']})")
    print("# command: python -I teams/08-monitoring/alarms/replay_dryrun2_all_alarms.py")
    print(
        "# opt-in / replay settings: "
        f"ema_z_threshold={OPTIN_THRESHOLDS['ema_z_threshold']}, "
        f"val_regression_frac={OPTIN_THRESHOLDS['val_regression_frac']}, "
        f"val_patience={OPTIN_THRESHOLDS['val_patience']}, "
        f"moe_patience_injected={OPTIN_THRESHOLDS['moe_patience_injected']}, "
        f"static_bound_gpu_alloc_gb={OPTIN_THRESHOLDS['static_bound_gpu_alloc_gb']}, "
        f"eval_lag_interval_s={OPTIN_THRESHOLDS['eval_lag_interval_s']} "
        f"x {OPTIN_THRESHOLDS['eval_lag_intervals']}"
    )
    print(f"# natural default alarms on unmodified dryrun2-1234 (+composition): {res['natural_count']}")
    print(f"# unmodified firings for injected rules: {json.dumps(res['unmodified_injected_counts'], sort_keys=True)}")
    print(f"# total distinct alarm rules fired: {len(res['events_by_rule'])}/{len(ALL_RULES)}")
    for rule in ALL_RULES:
        ev = res["events_by_rule"][rule]
        print(json.dumps(ev, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
