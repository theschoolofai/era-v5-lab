#!/usr/bin/env python3
"""Check bits-per-byte inputs in a training run."""

import argparse
import json
import math
from pathlib import Path
from statistics import median


def bpb(nll, byte_count):
    """Return BPB when both inputs are finite and bytes are positive."""
    if nll is None or byte_count is None:
        return None
    if not math.isfinite(nll) or not math.isfinite(byte_count) or byte_count <= 0:
        return None
    return nll / (math.log(2) * byte_count)


def training_bpb(row):
    """Compute training BPB from the mean NLL and scored-token count."""
    loss = row.get("train/ce_loss")
    tokens = row.get("train/scored_tokens")
    if loss is None or tokens is None or not math.isfinite(loss) or not math.isfinite(tokens):
        return None
    return bpb(loss * tokens, row.get("train/utf8_bytes"))


def main():
    """Print run statistics and verify the final per-slice BPB values."""
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--step", type=int, default=1221)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.path.read_text(encoding="utf-8").splitlines() if line.strip()]
    training = [(row["step"], value) for row in rows if (value := training_bpb(row)) is not None]
    if not training:
        raise ValueError("No valid training BPB records")
    print(f"training BPB: first step {training[0][0]} = {training[0][1]:.6f}; last step {training[-1][0]} = {training[-1][1]:.6f}; count = {len(training)}")
    for label, numerator, denominator in (
        ("row fill", "train/scored_tokens", "train/input_positions"),
        ("bytes/scored token", "train/utf8_bytes", "train/scored_tokens"),
    ):
        values = [r[numerator] / r[denominator] for r in rows if r.get(numerator) is not None and r.get(denominator) is not None and r[denominator] > 0]
        if not values:
            raise ValueError(f"No values for {label}")
        print(f"{label}: median = {median(values):.6f}; min = {min(values):.6f}; max = {max(values):.6f}; count = {len(values)}")
    matches = [r for r in rows if r.get("step") == args.step]
    if len(matches) != 1:
        raise ValueError(f"Expected one row at step {args.step}, got {len(matches)}")
    row = matches[0]
    slices = sorted(k.split("/")[2] for k in row if k.startswith("val/slices/") and k.endswith("/bpb"))
    if not slices:
        raise ValueError("No validation slices found")
    failed = False
    for name in slices:
        prefix = f"val/slices/{name}/"
        actual = bpb(row.get(prefix + "nll_nats"), row.get(prefix + "utf8_bytes"))
        stored = row[prefix + "bpb"]
        if actual is None or stored is None or not math.isfinite(stored):
            print(f"{name}: missing or invalid BPB inputs")
            failed = True
            continue
        delta = abs(actual - stored)
        print(f"{name}: calculated = {actual:.6f}; stored = {stored:.6f}; difference = {delta:.8f}")
        failed |= delta > 1e-4
    indic_names = ("hi", "bn", "ta", "te", "kn", "ml", "mr", "gu", "pa", "or", "as")
    try:
        english = row["val/slices/en/bpb"]
        code = row["val/slices/code/bpb"]
        indic_mean = sum(row[f"val/slices/{name}/bpb"] for name in indic_names) / len(indic_names)
        groups = {
            "val/groups/english_bpb": english,
            "val/groups/code_bpb": code,
            "val/groups/indic_mean_bpb": indic_mean,
            "val/three_group_bpb": (english + code + indic_mean) / 3,
        }
        for key, actual in groups.items():
            stored = row[key]
            if not math.isfinite(actual) or not math.isfinite(stored):
                raise ValueError(f"Non-finite group value for {key}")
            delta = abs(actual - stored)
            print(f"{key}: calculated = {actual:.6f}; stored = {stored:.6f}; difference = {delta:.8f}")
            failed |= delta > 1e-4
    except (KeyError, TypeError, ValueError) as exc:
        print(f"Group check failed: {exc}")
        failed = True
    if failed:
        raise SystemExit(1)
    print(f"validation: {len(slices)} slices match within 1e-4 at step {args.step}")


if __name__ == "__main__":
    main()
