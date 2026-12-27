"""Local entry point for the original Study 24 training procedure."""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import time


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-dir", type=Path, required=True, help="pinned historical study runtime")
    parser.add_argument("--inputs", type=Path, required=True, help="authorized, pinned rl-code-v1 input directory")
    parser.add_argument("--weights", type=Path, required=True, help="local checkpoint at the revision in the README")
    parser.add_argument("--run-dir", type=Path, required=True, help="separate output directory for this arm selection")
    parser.add_argument("--arm", metavar="NAME", help="one named arm; omit to run all five and pair their results")
    parser.add_argument("--hourly-usd", type=float, required=True, help="actual hourly rate of the allocated GPU")
    parser.add_argument("--reserve-usd", type=float, required=True, help="allocation overhead reserved against the study cap")
    args = parser.parse_args()

    runtime = args.runtime_dir.resolve()
    scorer = runtime / "verify_s19.py"
    if not scorer.is_file():
        parser.error("--runtime-dir must contain the original verifier and its study runtime")
    for path in (args.inputs, args.weights):
        if not path.is_dir():
            parser.error(f"missing input directory: {path}")
    if not math.isfinite(args.hourly_usd) or args.hourly_usd <= 0:
        parser.error("--hourly-usd must be positive and finite")
    if not math.isfinite(args.reserve_usd) or args.reserve_usd < 0:
        parser.error("--reserve-usd must be nonnegative and finite")

    sys.path.append(str(runtime))
    import torch

    from muon_learner_s24 import ho
    from train_s24 import ARMS, CAP_USD, SOFT_STOP_SECONDS, execute

    if args.arm is not None and args.arm not in ARMS:
        parser.error(f"unknown arm {args.arm!r}; choose one of {', '.join(ARMS)}")
    if not hasattr(ho, "_active_muon_params"):
        parser.error("the historical hybrid_optim from PR #1716 is required on PYTHONPATH")
    if not torch.cuda.is_available():
        parser.error("training reproduction requires a CUDA device")
    if SOFT_STOP_SECONDS * args.hourly_usd / 3600 + args.reserve_usd > CAP_USD:
        parser.error("the allocation plus reserved overhead exceeds the study cost cap")

    out = args.run_dir.resolve()
    # Keep report names and checkpoints scoped to one invocation. The historical
    # restore path still reloads each saved learner before its held-out evaluation.
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    result = execute(
        out, args.inputs.resolve(), args.weights.resolve(), scorer, lambda: None,
        time.monotonic(), args.hourly_usd, args.reserve_usd,
        arms=(args.arm,) if args.arm else ARMS,
    )
    return 0 if result["phase"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
