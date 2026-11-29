"""python idle_counts.py > idle_counts.txt

How many experts are idle for a whole optimizer step (for Team 6's design task 5, the zero-gradient row)? The trainer's
expert_load at a sampled step counts each expert's tokens over all of that step's micro-batches, so a 0 means the expert
got no token in the step: its matrices have an exactly-zero gradient and #919's guard skips their Newton-Schulz.

Inputs: dry run 2's record (teams/05-architecture/results/dryrun2-1234/metrics.jsonl, #869, every 50 steps) and arm A0 of
the full-length Kaggle run (../kaggle-1221/A0/metrics.jsonl, the same recipe in fp32 on a T4, every 5 steps).
"""
import json
import statistics
from pathlib import Path

TEAM = Path(__file__).resolve().parents[4]
RUNS = {
    "dry run 2 (#869, every 50 steps)": TEAM / "results/dryrun2-1234/metrics.jsonl",
    "Kaggle A0 (#892, every 5 steps)": Path(__file__).resolve().parents[1] / "kaggle-1221/A0/metrics.jsonl",
}
SPANS = [("all sampled steps from 1", 1, 10**9), ("steps 25-299", 25, 300), ("steps 300-799", 300, 800),
         ("steps 800-1,221", 800, 10**9)]

for name, path in RUNS.items():
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    sampled = [(r["step"], r["expert_load"]) for r in rows if "expert_load" in r]
    layers, experts = len(sampled[0][1]), len(sampled[0][1][0])
    idle = [(step, sum(c == 0 for layer in load for c in layer)) for step, load in sampled]
    print(f"{name}: {len(sampled)} sampled steps, {layers} layers x {experts} experts = {layers * experts}")
    for label, lo, hi in SPANS:
        v = [n for step, n in idle if lo <= step < hi]
        if v:
            print(f"  {label}: {len(v)} samples, idle experts per step mean {statistics.mean(v):.2f} "
                  f"({100 * statistics.mean(v) / (layers * experts):.1f}% of experts), max {max(v)}, "
                  f"steps with at least one idle {sum(n > 0 for n in v)}")
