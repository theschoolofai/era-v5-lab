"""T3 (#892): how often did an expert get 0, 1, 2 or a few tokens in a step, per Kaggle run? (30 Nov)

Why: A7 and Sourav Dhar's A7x differ in the routers only where a router row has a tiny but nonzero gradient. A7's
1e-6 threshold can then freeze it; A7x masks exactly-zero rows only. For an expert's router row, that happens when the
expert got very few tokens (Sourav's a7x/moe_rows.py: a 1-token expert's row was 2.0e-6 to 1.2e-4 of the largest row,
against A7's 1e-6 line). So the count of 1- and 2-token experts bounds how often A7's threshold could act on a live
router row. It says nothing about the other matrices A7 also masks, or about a token with p = 1.0 on one expert.

    python teams/05-architecture/jobs/evidence/2026-11-29-router-balance/kaggle-1221/low_load_counts.py

Reads <arm>/metrics.jsonl next to this file (expert_load logged every 5 steps, one optimizer step each).
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BINS = (("0", 0, 0), ("1", 1, 1), ("2", 2, 2), ("3-10", 3, 10), ("11-50", 11, 50))

for arm in ("A4b+A7", "A7", "A0", "A6"):
    rows = [json.loads(l) for l in open(HERE / arm / "metrics.jsonl", encoding="utf-8") if l.strip()]
    logged = [r for r in rows if "expert_load" in r]
    cells = sum(len(r["expert_load"]) * len(r["expert_load"][0]) for r in logged)
    print(f"{arm}: {len(logged)} logged steps ({logged[0]['step']} to {logged[-1]['step']}), {cells} expert-steps")
    for name, lo, hi in BINS:
        n = sum(lo <= c <= hi for r in logged for layer in r["expert_load"] for c in layer)
        print(f"   load {name:>5}: {n:5d} expert-steps ({n / cells:.3%})")
    if arm == "A4b+A7":
        for r in logged:
            for li, layer in enumerate(r["expert_load"]):
                for e, c in enumerate(layer):
                    if c <= 2:
                        print(f"      step {r['step']}, layer {li + 1}, expert {e}: {c} tokens")
