"""Average weights-only snapshots (T4 checkpoint averaging, #893).

Snapshots come from train_week2.py --weight-snapshots START:END:EVERY (OUT/snapshots/step-NNNNN.pt).
Floating-point tensors are averaged with equal weight; other tensors (integer tables such as the
embedding rows) must be equal in every snapshot and are copied. Keys, shapes and dtypes must match.

Score the result with the trainer's step-0 held-out evaluation:
    train_week2.py ... --smoke --init-weights avg.pt --stop-after 1 --no-checkpoint   (read val/bpb at step 0)

Usage:
    python average_weights.py --out avg.pt step-01100.pt step-01125.pt ...
    python average_weights.py --out avg.pt --dir OUT/snapshots --from-step 1100 --to-step 1221
"""
import argparse
from pathlib import Path
import re

import torch


def average(states):
    if not states:
        raise ValueError("no snapshots to average")
    first = states[0]
    for i, s in enumerate(states[1:], 1):
        if s.keys() != first.keys():
            raise ValueError(f"snapshot {i} has different keys: {sorted(set(s) ^ set(first))[:5]}")
        for k, v in s.items():
            if v.shape != first[k].shape or v.dtype != first[k].dtype:
                raise ValueError(f"snapshot {i}: {k} is {tuple(v.shape)} {v.dtype}, not {tuple(first[k].shape)} {first[k].dtype}")
    out = {}
    for k, v in first.items():
        if v.is_floating_point():
            acc = torch.zeros_like(v, dtype=torch.float64)
            for s in states:
                acc += s[k].to(torch.float64)
            out[k] = (acc / len(states)).to(v.dtype)
        else:
            for i, s in enumerate(states[1:], 1):
                if not torch.equal(s[k], v):
                    raise ValueError(f"non-float tensor {k} differs in snapshot {i}; it cannot be averaged")
            out[k] = v.clone()
    return out


def pick(directory, lo, hi):
    files = []
    for f in sorted(Path(directory).glob("step-*.pt")):
        step = int(re.match(r"step-(\d+)\.pt", f.name).group(1))
        if lo <= step <= hi:
            files.append(f)
    return files


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("snapshots", nargs="*", type=Path)
    p.add_argument("--dir", type=Path, help="pick snapshots from this folder by step range")
    p.add_argument("--from-step", type=int, default=0)
    p.add_argument("--to-step", type=int, default=10**9)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    files = list(a.snapshots) + (pick(a.dir, a.from_step, a.to_step) if a.dir else [])
    if not files:
        p.error("no snapshots given or found")
    states = [torch.load(f, map_location="cpu", weights_only=True) for f in files]
    torch.save(average(states), a.out)
    print(f"averaged {len(files)} snapshots ({files[0].name} to {files[-1].name}) into {a.out}")


if __name__ == "__main__":
    main()
