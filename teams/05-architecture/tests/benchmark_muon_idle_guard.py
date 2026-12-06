"""Time #919's parameter-selection guard on gradients from the real fused MoE.

Run from the repository root with --device cpu or --device cuda. This measures
only selection/masking, not backward, Newton-Schulz, or training throughput.
"""
import argparse
import json
from pathlib import Path
import statistics
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "harness"))
from week2.model import MoE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(0)
    device = torch.device(args.device)
    model = MoE({"n_embd": 32, "moe": {"ffn_hidden": 48, "top_k": 2,
        "num_experts": 16, "num_shared": 1, "bias": False,
        "bias_gamma": 0.001}}).to(device)
    with torch.no_grad():
        model.router_bias[3] = -100
    x = torch.randn(1, 64, 32, device=device)
    model(x, torch.ones(1, 64, dtype=torch.bool, device=device)).square().mean().backward()
    params = list(model.parameters())
    assert all(p.grad is not None for p in model.experts[3].parameters())
    assert all(p.grad.count_nonzero() == 0 for p in model.experts[3].parameters())
    zeros = sum(int(p.grad.count_nonzero() == 0) for p in params if p.grad is not None)

    def select(guard):
        selected = []
        for p in params:
            if p.grad is None or (guard and not p.grad.is_sparse and p.grad.count_nonzero() == 0):
                continue
            selected.append(p)
        return selected

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize()

    results = {False: [], True: []}
    for guard in (False, True):
        for _ in range(10):
            select(guard)
    # Alternate order across repeats to reduce timing-order bias.
    for repeat in range(args.repeats):
        for guard in ((False, True) if repeat % 2 == 0 else (True, False)):
            sync()
            start = time.perf_counter()
            for _ in range(args.iterations):
                select(guard)
            sync()
            results[guard].append((time.perf_counter() - start) * 1e6 / args.iterations)
    baseline, guarded = (statistics.median(results[g]) for g in (False, True))
    print(json.dumps({"torch": torch.__version__, "device": str(device),
        "hardware": torch.cuda.get_device_name() if device.type == "cuda" else "CPU",
        "threads": torch.get_num_threads(), "parameters": len(params), "zero_gradients": zeros,
        "iterations": args.iterations, "repeats": args.repeats,
        "baseline_selection_us": baseline, "guarded_selection_us": guarded,
        "incremental_us": guarded - baseline, "samples_us": {str(g): v for g, v in results.items()},
        "scope": "host wall-clock per selection pass; CUDA synchronized at timing boundaries"}, indent=2))


if __name__ == "__main__":
    main()
