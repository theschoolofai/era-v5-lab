#!/usr/bin/env python3
"""Shape-level native-BF16 comparison for the experimental symmetric NS path.

This deliberately calls ``symmetric_ns._iterate`` directly. The normal callback
continues to select Team 5's stock implementation on native-BF16 CUDA devices.
No vocabulary table, model checkpoint, Triton, or trainer patch is required.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
import sys

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "05-architecture/harness"))
from week2 import optim
import symmetric_ns as ns


def _native_bf16() -> bool:
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:  # Compatibility with PyTorch releases predating the keyword.
        return torch.cuda.get_device_capability()[0] >= 8


def _metrics(actual: torch.Tensor, reference: torch.Tensor) -> dict:
    diff = actual.float() - reference.float()
    denom = reference.float().square().sum().item()
    return {
        "bit_equal": bool(torch.equal(actual, reference)),
        "max_abs": float(diff.abs().max().item()),
        "relative_l2": float((diff.square().sum().item() / max(denom, 1e-30)) ** 0.5),
    }


def _candidate(G: torch.Tensor, steps: int, eps: float) -> torch.Tensor:
    parts = ns._PARTS.get(tuple(G.shape))
    if parts is None:
        raise ValueError(f"shape is not one of the tested candidate shapes: {tuple(G.shape)}")
    return ns._iterate(G, parts, optim.NS_COEFFS, steps, eps)


@torch.no_grad()
def _one_muon_update(G: torch.Tensor, lr: float, *, candidate: bool) -> torch.Tensor:
    params = [torch.nn.Parameter(torch.zeros_like(G[i])) for i in range(G.shape[0])]
    for i, param in enumerate(params):
        param.grad = G[i].clone()
    optimizer = optim.Muon(params, lr=lr, **optim.MUON, weight_decay=0.0)
    if candidate:
        import unittest.mock

        def forced_candidate(stacked, steps=5, eps=1e-7):
            return _candidate(stacked, steps, eps)

        with unittest.mock.patch.object(optim, "zeropower_batched", forced_candidate):
            optimizer.step()
    else:
        optimizer.step()
    return torch.stack([param.detach() for param in params])


@torch.no_grad()
def _paired_timings(arms: dict, warmup: int, repeats: int, offset: int) -> dict:
    names = list(arms)
    for i in range(warmup):
        order = names if (i + offset) % 2 == 0 else list(reversed(names))
        for name in order:
            arms[name]()
            torch.cuda.synchronize()
    samples = {name: [] for name in names}
    for i in range(repeats):
        order = names if (i + offset) % 2 == 0 else list(reversed(names))
        for name in order:
            torch.cuda.synchronize()
            start = time.perf_counter()
            arms[name]()
            torch.cuda.synchronize()
            samples[name].append((time.perf_counter() - start) * 1000.0)
    return samples


@torch.no_grad()
def run(args: argparse.Namespace) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this native-BF16 probe")
    if not _native_bf16():
        raise RuntimeError("The active CUDA device does not report native BF16 support")

    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda", torch.cuda.current_device())
    capability = torch.cuda.get_device_capability(device)
    rows = {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device_type": "CUDA GPU",
        "compute_capability": f"{capability[0]}.{capability[1]}",
        "native_bf16": True,
        "triton_required": False,
        "seed": args.seed,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "muon_lr": args.muon_lr,
        "dtype": "bfloat16",
        "tf32": False,
        "shapes": {},
    }

    for index, (shape, parts) in enumerate(ns._PARTS.items()):
        torch.manual_seed(args.seed + index)
        G = torch.randn(shape, device=device, dtype=torch.bfloat16)
        stock = optim.zeropower_batched(G, optim.MUON["ns_steps"])
        candidate = _candidate(G, optim.MUON["ns_steps"], 1e-7)
        direction_metrics = _metrics(candidate, stock)
        direction_metrics["candidate_repeat_bit_equal"] = bool(
            torch.equal(candidate, _candidate(G, optim.MUON["ns_steps"], 1e-7))
        )

        stock_update = _one_muon_update(G, args.muon_lr, candidate=False)
        candidate_update = _one_muon_update(G, args.muon_lr, candidate=True)
        update_metrics = _metrics(candidate_update, stock_update)

        arms = {
            "stock": lambda: optim.zeropower_batched(G, optim.MUON["ns_steps"]),
            "symmetric_blocks": lambda: _candidate(G, optim.MUON["ns_steps"], 1e-7),
        }
        samples = _paired_timings(arms, args.warmup, args.repeats, index)
        medians = {name: statistics.median(values) for name, values in samples.items()}
        rows["shapes"]["x".join(map(str, shape))] = {
            "parts_per_axis": parts,
            "direction": direction_metrics,
            "muon_first_step_update": update_metrics,
            "stock_median_ms": medians["stock"],
            "candidate_median_ms": medians["symmetric_blocks"],
            "speedup": medians["stock"] / medians["symmetric_blocks"],
            "stock_samples_ms": samples["stock"],
            "candidate_samples_ms": samples["symmetric_blocks"],
        }
        del G, stock, candidate, stock_update, candidate_update
        torch.cuda.empty_cache()

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--warmup", type=int, default=15)
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--muon-lr", type=float, default=0.006)
    args = parser.parse_args()
    if args.warmup < 1 or args.repeats < 3 or args.muon_lr <= 0:
        parser.error("warmup must be >=1, repeats >=3, and muon-lr >0")
    result = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
