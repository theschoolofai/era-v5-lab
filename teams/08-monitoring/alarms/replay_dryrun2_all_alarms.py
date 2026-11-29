#!/usr/bin/env python3
"""Unified Week 5 alarm replay on real Dry Run 2 (`dryrun2-1234`, #869).

Demonstrates every Team 08 alarm rule (all 8 rules in `alarms.py` plus
`eval_lag` in `eval_lag.py`) firing cleanly on a replay of
`teams/05-architecture/results/dryrun2-1234/metrics.jsonl`:

- Natural firings on unmodified `dryrun2-1234` (with `dryrun2_composition.py`):
  `indic_share`, `throughput_drop`, `spike_score`, and opt-in `ema_z`.
- Single-fault injected firings on isolated copies of `dryrun2-1234` for rules
  whose failure modes did not occur in the healthy run:
  `non_finite`, `moe_routing`, `static_bound`, `val_regression`, and `eval_lag`.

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

ALL_RULES = (
    "indic_share",
    "throughput_drop",
    "spike_score",
    "ema_z",
    "non_finite",
    "moe_routing",
    "static_bound",
    "val_regression",
    "eval_lag",
)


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


def run_all_replays(
    metrics_path: Path = DEFAULT_METRICS,
    commits_path: Path = DEFAULT_COMMITS,
) -> dict:
    """Run natural + single-fault-injected replays across all 9 Team 08 alarm rules."""
    rows = _load_enriched(metrics_path)
    events_by_rule: dict[str, dict] = {}

    # 1) Natural replay on unmodified dryrun2-1234 (with composition enrichment)
    natural_events = _replay(rows, AlarmMonitor())
    for ev in natural_events:
        events_by_rule.setdefault(ev["rule"], {**ev, "source": "natural_dryrun2"})

    # 2) Opt-in ema_z on unmodified dryrun2-1234 (threshold 5.0)
    ema_events = [e for e in _replay(rows, AlarmMonitor(ema_z_threshold=5.0)) if e["rule"] == "ema_z"]
    if ema_events:
        events_by_rule["ema_z"] = {**ema_events[0], "source": "natural_dryrun2_optin"}

    # 3) non_finite: inject 1 NaN loss_ntp at the final step (1221)
    nf_rows = copy.deepcopy(rows)
    nf_rows[-1]["loss_ntp"] = float("nan")
    nf_events = [e for e in _replay(nf_rows, AlarmMonitor()) if e["rule"] == "non_finite"]
    if nf_events:
        events_by_rule["non_finite"] = {**nf_events[0], "source": "injected_1step_nan"}

    # 4) moe_routing: inject 1 dead expert across 3 consecutive steps (1219..1221, moe_patience=3)
    moe_rows = copy.deepcopy(rows)
    sample_el = next(r["expert_load"] for r in moe_rows if "expert_load" in r)
    n_experts = len(sample_el[0]) if isinstance(sample_el, list) and sample_el and isinstance(sample_el[0], list) else len(sample_el)
    dead_layer = [0.0] + [1.0 / (n_experts - 1)] * (n_experts - 1)
    for idx in range(len(moe_rows) - 3, len(moe_rows)):
        moe_rows[idx]["expert_load"] = {"layer_0": list(dead_layer)}
    moe_events = [e for e in _replay(moe_rows, AlarmMonitor(moe_patience=3)) if e["rule"] == "moe_routing"]
    if moe_events:
        events_by_rule["moe_routing"] = {**moe_events[0], "source": "injected_dead_expert"}

    # 5) static_bound: inject 1 gpu_alloc_gb bound breach (> 20.0 GiB) at final step
    sb_rows = copy.deepcopy(rows)
    sb_rows[-1]["gpu_alloc_gb"] = 24.5
    sb_events = [
        e for e in _replay(sb_rows, AlarmMonitor(bounds={"gpu_alloc_gb": (0.0, 20.0)}))
        if e["rule"] == "static_bound"
    ]
    if sb_events:
        events_by_rule["static_bound"] = {**sb_events[0], "source": "injected_bound_breach"}

    # 6) val_regression: opt-in val_regression_frac=0.02 on unmodified dryrun2-1234 (fires naturally at step 50)
    vr_events = [
        e for e in _replay(rows, AlarmMonitor(val_regression_frac=0.02, val_patience=1))
        if e["rule"] == "val_regression"
    ]
    if vr_events:
        events_by_rule["val_regression"] = {**vr_events[0], "source": "natural_dryrun2_optin"}

    # 7) eval_lag: real dryrun2-1234 step wall-times into eval_lag.active_lag_ms with Tier A stalled at first commit > 0
    commits = [json.loads(ln) for ln in commits_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    eval_step = next((int(c["step"]) for c in commits if int(c["step"]) > 0), 155)
    t_ms = 1_795_800_000_000  # deterministic base epoch ms
    batches: list[eval_lag.Batch] = []
    threshold_ms = 2 * 600 * 1000  # 1,200 s at 600 s checkpoint interval
    pause_ms = 300 * 1000
    fired_lag = None
    for row in rows:
        step = int(row["step"])
        step_ms = int(round(float(row.get("perf/step_ms") or 3900.0)))
        t_ms += max(step_ms, 1)
        batches.append(eval_lag.Batch(seen_ms=t_ms, first_step=step, last_step=step))
        if step > eval_step:
            lag_ms = eval_lag.active_lag_ms(batches, eval_step=eval_step, pause_ms=pause_ms)
            if lag_ms > threshold_ms:
                fired_lag = {
                    "step": step,
                    "metric": "eval_lag_s",
                    "rule": "eval_lag",
                    "severity": "page",
                    "run_id": "dryrun2-1234",
                    "eval_step": eval_step,
                    "lag_s": round(lag_ms / 1000.0, 2),
                    "threshold_s": 1200.0,
                    "detail": (
                        f"Tier A eval_mini at step {eval_step} lags training step {step} "
                        f"by {lag_ms / 1000.0:.1f}s (> 1200.0s, 2x 600s checkpoint interval)"
                    ),
                    "source": "injected_tier_a_stall",
                }
                break
    if fired_lag is not None:
        events_by_rule["eval_lag"] = fired_lag

    return {
        "metrics_file": str(metrics_path.relative_to(REPO)),
        "metrics_sha256": _sha256(metrics_path),
        "steps": len(rows),
        "natural_count": len(natural_events),
        "events_by_rule": events_by_rule,
    }


def main() -> int:
    res = run_all_replays()
    print(f"# Unified Week 5 alarm replay on real dryrun2-1234 (#869)")
    print(f"# input: {res['metrics_file']} ({res['steps']} rows, sha256={res['metrics_sha256']})")
    print(f"# command: python -I teams/08-monitoring/alarms/replay_dryrun2_all_alarms.py")
    print(f"# natural alarms on unmodified dryrun2-1234 (+composition): {res['natural_count']}")
    print(f"# total distinct alarm rules fired: {len(res['events_by_rule'])}/{len(ALL_RULES)}")
    for rule in ALL_RULES:
        ev = res["events_by_rule"][rule]
        print(json.dumps(ev, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
