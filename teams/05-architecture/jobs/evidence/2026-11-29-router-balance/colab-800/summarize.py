"""Recompute every number in test-log.md section 6 from the metrics files in this folder.

    python teams/05-architecture/jobs/evidence/2026-11-29-router-balance/colab-800/summarize.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
LINE, LOAD_EVERY, IDLE_STEPS = 31.25, 5, 50  # TSAI's line (5 x 1/16); load logged every 5 steps; idle = 50+ steps at zero


def busiest(row):
    return max(max(c) / sum(c) for c in row["expert_load"] if sum(c)) * 100


def idle(seen, lo, hi):
    late = [r for r in seen if lo <= r["step"] <= hi]
    count = longest = 0
    for l in range(len(late[0]["expert_load"])):
        for e in range(len(late[0]["expert_load"][l])):
            run = best = 0
            for r in late:
                run = run + 1 if r["expert_load"][l][e] == 0 else 0
                best = max(best, run)
            longest = max(longest, best * LOAD_EVERY)
            count += best * LOAD_EVERY >= IDLE_STEPS
    return count, longest


def mean_ntp(rows, lo, hi):
    v = [r["loss_ntp"] for r in rows if lo < r["step"] <= hi and "loss_ntp" in r]
    return round(sum(v) / len(v), 4) if v else None


for arm in ("A0", "A4b", "A6", "A7"):
    rows = [json.loads(l) for l in open(HERE / arm / "metrics.jsonl", encoding="utf-8") if l.strip()]
    seen = [r for r in rows if "expert_load" in r]
    trace = [(r["step"], busiest(r)) for r in seen]
    last = trace[-1][0]
    above = [s for s, b in trace if s >= 25 and b > LINE]
    print(f"{arm}: steps 0 to {last}")
    print(f"  busiest share, highest from step 25: {max(b for s, b in trace if s >= 25):.1f}%; from step 300: "
          f"{max(b for s, b in trace if s >= 300):.1f}%; last logged step above {LINE}%: {max(above) if above else None}")
    print(f"  idle experts (>= {IDLE_STEPS} steps at zero), steps 300 to {min(last, 630)}: {idle(seen, 300, 630)}"
          + (f"; steps 300 to 800: {idle(seen, 300, 800)}" if last >= 800 else "") + "  (count, longest run in steps)")
    print(f"  held-out bpb: {({r['step']: round(r['val/bpb'], 4) for r in rows if 'val/bpb' in r})}")
    print(f"  training loss (next-token) mean, steps 611-630: {mean_ntp(rows, 610, 630)}"
          + (f"; steps 781-800: {mean_ntp(rows, 780, 800)}" if last >= 800 else ""))
    print("  busiest share every 50 steps: " + " ".join(f"{s}:{b:.1f}" for s, b in trace if s % 50 == 0))
