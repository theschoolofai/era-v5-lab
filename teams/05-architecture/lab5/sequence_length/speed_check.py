"""T2 (#891), the speed check (D15): read the two runs' metrics and print R2, R4, the slowdown and what it decides.

    python teams/05-architecture/lab5/sequence_length/speed_check.py <run at 2,048>/metrics.jsonl <run at 4,096>/metrics.jsonl

Real tokens per second (Revant's method, #825 step 2): sum(train/scored_tokens) / sum(perf/step_ms) / 1000, over the
steps after the warm-up (default: from step 21), so start-up and the first compilations do not count. The slowdown is
compared with seq_numbers.slowdown() for dry run 2's model: inside or below that range means the cost estimate holds,
and its range for design A1 (+7% to +14%) is the one the length plan uses.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import seq_numbers  # noqa: E402

LINE = 0.15  # D12: 4,096 from the start if a token at 4,096 is at most about 15% slower (the plan's proposal)


def rate(path, first_step):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    steps = [r for r in rows if r.get("step", 0) >= first_step and "perf/step_ms" in r and "train/scored_tokens" in r]
    if not steps:
        raise SystemExit(f"{path}: no training rows from step {first_step}")
    return sum(r["train/scored_tokens"] for r in steps) / (sum(r["perf/step_ms"] for r in steps) / 1000), len(steps)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("metrics_2048")
    p.add_argument("metrics_4096")
    p.add_argument("--from-step", type=int, default=21)
    a = p.parse_args(argv)
    r2, n2 = rate(a.metrics_2048, a.from_step)
    r4, n4 = rate(a.metrics_4096, a.from_step)
    slow = r2 / r4 - 1
    lo, hi = seq_numbers.slowdown(*seq_numbers.MODELS["dry run 2's model (176.4M)"][:3])
    a1_lo, a1_hi = seq_numbers.slowdown(*seq_numbers.MODELS["design A1 (#906)"][:3])
    print(f"R2 (2,048): {r2:,.0f} real tokens/s over {n2} steps; R4 (4,096): {r4:,.0f} over {n4} steps")
    print(f"a token at 4,096 is {slow:+.1%} slower; the estimate for this model: +{lo:.1%} to +{hi:.1%}")
    if slow <= hi:
        print(f"the estimate holds: design A1 at +{a1_lo:.1%} to +{a1_hi:.1%}, under the {LINE:.0%} line: 4,096 from the start")
    else:
        scaled = a1_hi * slow / hi
        verdict = "4,096 from the start" if scaled <= LINE else "the fallback: 2,048 then 4,096"
        print(f"the estimate is low by {slow / hi:.2f}x; A1 scaled the same way: +{scaled:.1%}: {verdict}")


if __name__ == "__main__":
    main()
