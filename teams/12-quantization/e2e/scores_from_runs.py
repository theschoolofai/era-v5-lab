#!/usr/bin/env python3
"""Compact scores for chain.json from the rollout-mismatch runs (PyTorch bf16 reference), for `chain.py attach`.

    python scores_from_runs.py --torch-json <torch_reference.json> --formats vllm_fp16 vllm_W8A16 --out w8a16_scores.json [--note "..."]

Keeps, per format, only the numbers of the results tables: tokens outside [1 - eps, 1 + eps], k3 (the mean of r - log r - 1),
top-1 agreement, each with its prompt-clustered 95% interval, and the run's settings. Nothing is recomputed.
"""
import argparse, json, sys
from pathlib import Path


def compact(torch_ref: dict, formats: list[str], note: str | None) -> dict:
    by = {f["format"]: f for f in torch_ref["formats"]}
    missing = [f for f in formats if f not in by]
    if missing:
        sys.exit(f"formats not in the file: {missing}; it has {sorted(by)}")
    rows = {}
    for name in formats:
        f = by[name]; ci = f["ci95_by_prompt"]
        rows[name] = {"outside": f["outside"], "outside_ci95": ci["outside"], "k3": f["k3"], "k3_ci95": ci["k3"],
                      "top1_agreement": f["top1_agreement"], "top1_ci95": ci["top1_agreement"]}
    out = {"reference": torch_ref["reference"], "reference_dtype": torch_ref["dtype"], "eps": torch_ref["eps"], "limit_k3": 0.05, "formats": rows}
    if note:
        out["note"] = note
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--torch-json", required=True, type=Path); ap.add_argument("--formats", nargs="+", required=True)
    ap.add_argument("--out", required=True, type=Path); ap.add_argument("--note")
    a = ap.parse_args()
    a.out.write_text(json.dumps(compact(json.loads(a.torch_json.read_text()), a.formats, a.note), indent=1) + "\n")
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
