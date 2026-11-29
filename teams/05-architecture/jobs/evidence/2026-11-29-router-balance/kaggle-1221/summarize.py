"""Recompute every number in test-log.md section 7 from the metrics files in this folder (Kaggle, full 1,221 steps).

    python teams/05-architecture/jobs/evidence/2026-11-29-router-balance/kaggle-1221/summarize.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
LINE, LOAD_EVERY, IDLE_STEPS = 31.25, 5, 50  # TSAI's line (5 x 1/16); load logged every 5 steps; idle = 50+ steps at zero


def busiest(row):
    return max(max(c) / sum(c) for c in row["expert_load"] if sum(c)) * 100


def idle_runs(seen, lo):
    """Every (layer, expert) at zero for IDLE_STEPS or more from step lo: (layer, expert, first, last, back in use)."""
    late = [r for r in seen if r["step"] >= lo]
    out = []
    for l in range(len(late[0]["expert_load"])):
        for e in range(len(late[0]["expert_load"][l])):
            start = None
            for i, r in enumerate(late + [None]):
                zero = r is not None and r["expert_load"][l][e] == 0
                if zero and start is None:
                    start = r["step"]
                if not zero and start is not None:
                    end = late[i - 1]["step"]
                    if end - start + LOAD_EVERY >= IDLE_STEPS:
                        out.append((l + 1, e, start, end, r is not None))
                    start = None
    return out


def mean_ntp(rows, lo, hi):
    v = [r["loss_ntp"] for r in rows if lo < r["step"] <= hi and "loss_ntp" in r]
    return round(sum(v) / len(v), 4) if v else None


arms = sorted(p.name for p in HERE.iterdir() if (p / "metrics.jsonl").exists())
for arm in arms:
    rows = [json.loads(l) for l in open(HERE / arm / "metrics.jsonl", encoding="utf-8") if l.strip()]
    seen = [r for r in rows if "expert_load" in r]
    trace = [(r["step"], busiest(r)) for r in seen]
    from25 = [(s, b) for s, b in trace if s >= 25]
    peak = max(from25, key=lambda t: t[1])
    above = [s for s, b in from25 if b > LINE]
    evals = {r["step"]: round(r["val/bpb"], 4) for r in rows if "val/bpb" in r}
    print("%s: reached step %d" % (arm, trace[-1][0]))
    print("  busiest share, highest from step 25: %.1f%% (step %d); last logged step above %.2f%%: %s"
          % (peak[1], peak[0], LINE, above[-1] if above else "none"))
    print("  busiest share every 100 steps:", {s: round(b, 1) for s, b in trace if s % 100 == 0 or s == trace[-1][0]})
    runs = idle_runs(seen, 300)
    print("  idle experts from step 300 (%d+ steps at zero): %d" % (IDLE_STEPS, len(runs)))
    for l, e, a, b, rec in runs:
        print("    layer %d, expert %d: zero from step %d to %d (%d steps), %s"
              % (l, e, a, b, b - a + LOAD_EVERY, "then back in use" if rec else "to the end"))
    print("  held-out bpb:", evals)
    print("  training loss (mean), steps 781-800: %s, 1201-1221: %s" % (mean_ntp(rows, 780, 800), mean_ntp(rows, 1200, 1221)))
