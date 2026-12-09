"""Audit lab Muon numerics and effective NS-GEMM throughput; all run values are required.

Run --help for the explicit shape/device/seed/iteration inputs. Small fixtures
prove the tool works; only a matched training-box run can support a launch plan.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import torch

PERF = Path(__file__).resolve().parents[1]
ROOT = PERF.parents[1]
sys.path.insert(0, str(PERF))

from perfkit.muon_numerics import audit_case


def parse_shape(value):
    try:
        shape = tuple(int(v) for v in value.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError("shape must be rowsxcols or batchxrowsxcols") from None
    if len(shape) not in (2, 3) or min(shape) < 1:
        raise argparse.ArgumentTypeError("shape must have two or three positive dimensions")
    return shape


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", type=parse_shape, action="append", required=True)
    parser.add_argument("--kind", nargs="+", choices=("classic", "polar"), required=True)
    parser.add_argument("--impl", nargs="+", choices=("loop", "batched"), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--warmup", type=int, required=True)
    parser.add_argument("--repeats", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.steps < 1 or args.warmup < 0 or args.repeats < 1:
        parser.error("steps/repeats must be positive and warmup nonnegative")
    if "polar" in args.kind and args.steps > 5:
        parser.error("Polar Express has five coefficient triplets")
    if args.device == "cuda" and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        parser.error("CUDA with BF16 support is required; no CPU timing fallback")
    device = torch.device(args.device)
    generator = torch.Generator().manual_seed(args.seed)
    rows = []
    for shape in args.shape:
        # FP32 caller, BF16-representable values: isolates arithmetic from input
        # quantization and feeds the identical values to the fp64 reference.
        g = torch.randn(shape, generator=generator).bfloat16().float().to(device)
        for kind in args.kind:
            for impl in args.impl:
                rows.append(audit_case(g, kind=kind, impl=impl, steps=args.steps,
                                       warmup=args.warmup, repeats=args.repeats))
    paths = [
        "models/optim.py", "perfkit/muon_numerics.py", "jobs/run_muon_numerics.py",
        "correctness/test_muon_numerics.py",
    ]
    report = dict(
        schema_version=1, seed=args.seed, torch=torch.__version__,
        input_values="CPU-seeded BF16-rounded values, presented as FP32 to both paths",
        cuda_runtime=torch.version.cuda, cpu_threads=torch.get_num_threads(),
        scope="lab optimizer audit; synthetic fixtures, not matched production performance",
        flops_convention="GEMMs only, two FLOPs per multiply-add; steps*batch*(4*m*m*n+2*m^3)",
        source_hash_basis="SHA256 of LF-normalized working-tree bytes; source may be uncommitted",
        source_sha256={p: hashlib.sha256((PERF / p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                       for p in paths},
        git_revision=subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
        working_tree_changes=bool(subprocess.check_output(
            ["git", "-C", str(ROOT), "status", "--porcelain"], text=True).strip()),
        cases=rows,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(dict(cases=len(rows), device=args.device, git_revision=report["git_revision"])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
