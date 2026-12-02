"""Per-slice heldout_v1 bits per byte for the two screen arms, from their metrics.jsonl (screen.py output).

    python teams/04-ke2/src/units/screen_slices.py --a0 screen/A0/metrics.jsonl --a1 screen/A1/metrics.jsonl

For every slice and each evaluation point (10M, 20M, 30M p1536-token equivalents, as screen.py sets them), prints A0's
and A1's bits per byte, A1 - A0, and p1536 tokens per 262k token on that slice (scored tokens, A0 / A1).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def evals(path):
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf8").splitlines() if line.strip()]
    return [r for r in rows if "val/bpb" in r and r.get("step", 0) > 0]


def table(a0, a1):
    e0, e1 = evals(a0), evals(a1)
    points = min(len(e0), len(e1))
    if points == 0:
        raise SystemExit("no evaluation rows after step 0 in one of the files")
    if e0[0]["val/encoded_utf8_bytes"] != e1[0]["val/encoded_utf8_bytes"]:
        raise SystemExit("the two arms scored different held-out bytes")
    names = sorted({k.split("/")[2] for k in e0[0] if k.startswith("val/slices/")})
    head = ["slice", "bytes"]
    for k in range(points):
        m = f"{(k + 1) * 10}M"
        head += [f"A0 {m}", f"A1 {m}", f"A1-A0 {m}"]
    head.append("p1536/262k tokens")
    lines = ["| " + " | ".join(head) + " |", "|---|" + "---:|" * (len(head) - 1)]
    for key, label in [("val", "all")] + [(f"val/slices/{n}", n) for n in names]:
        size = e0[points - 1]["val/encoded_utf8_bytes" if key == "val" else f"{key}/utf8_bytes"]
        cells = [label, f"{size:,}"]
        for k in range(points):
            b0, b1 = e0[k][f"{key}/bpb"], e1[k][f"{key}/bpb"]
            cells += [f"{b0:.4f}", f"{b1:.4f}", f"{b1 - b0:+.4f}"]
        t0, t1 = e0[points - 1][f"{key}/scored_tokens"], e1[points - 1][f"{key}/scored_tokens"]
        cells.append(f"{t0 / t1:.2f}")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--a0", type=Path, required=True, help="A0 (p1536) metrics.jsonl")
    p.add_argument("--a1", type=Path, required=True, help="A1 (262k) metrics.jsonl")
    a = p.parse_args(argv)
    print(table(a.a0, a.a1))


if __name__ == "__main__":
    main()
