"""CPU KAS input export benchmark. Run each arm in a fresh process on the same synthetic rows."""

import argparse
import hashlib
import json
import statistics
import subprocess
import sys
import time


def measure(args):
    import resource

    import export_hf
    import torch

    torch.set_num_threads(1)
    sys.path.insert(0, str(export_hf.HARNESS))
    from week2.kas_v2 import KASInput

    gen = torch.Generator().manual_seed(args.seed)
    rows = torch.randint(256, (args.rows, 32), dtype=torch.uint8, generator=gen)
    lengths = torch.randint(1, 33, (args.rows,), generator=gen)
    weight = torch.randn(args.width, 2048, generator=gen)
    state = {
        "embedding.rows": rows,
        "embedding.lengths": lengths,
        "embedding.projection.weight": weight,
    }

    def fold():
        if args.arm == "reuse":
            return export_hf.fold_kas_input(state, args.width, args.chunk)
        # Reproduce the pre-change fold via the unmodified Team 5 harness.
        inp = KASInput(rows, lengths, args.width, export_hf.kas_codec(state)).double()
        inp.projection.weight.copy_(weight)
        return export_hf.fill_rows(
            args.rows,
            args.width,
            torch.float32,
            lambda i, j: inp(torch.arange(i, j)),
            args.chunk,
        )

    with torch.no_grad():
        start = time.perf_counter()
        result = fold()
        seconds = time.perf_counter() - start
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    mib = peak / (2**20 if sys.platform == "darwin" else 1024)
    return {
        "seconds": seconds,
        "peak_rss_mib": mib,
        "sha256": hashlib.sha256(result.numpy()).hexdigest(),
        "torch": str(torch.__version__),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("rows", "width", "chunk", "seed", "runs"):
        parser.add_argument("--" + name, type=int, required=True)
    parser.add_argument("--arm", choices=("harness", "reuse"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.rows, args.width, args.chunk, args.runs) < 1:
        parser.error("rows, width, chunk and runs must be positive")
    if args.arm:
        print(json.dumps(measure(args)))
        return
    samples = {"harness": [], "reuse": []}
    for run in range(args.runs):
        order = ("harness", "reuse") if run % 2 == 0 else ("reuse", "harness")
        for arm in order:
            cmd = [sys.executable, __file__, *sys.argv[1:], "--arm", arm]
            samples[arm].append(json.loads(subprocess.check_output(cmd)))
    if len({s["sha256"] for group in samples.values() for s in group}) != 1:
        raise RuntimeError("Folded table hashes differ")
    summary = {
        arm: {
            "median_seconds": statistics.median(s["seconds"] for s in group),
            "max_rss_mib": max(s["peak_rss_mib"] for s in group),
        }
        for arm, group in samples.items()
    }
    print(
        json.dumps(
            {"config": vars(args), "summary": summary, "samples": samples}, indent=2
        )
    )


if __name__ == "__main__":
    main()
