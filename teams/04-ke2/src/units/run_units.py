"""Train Team 5's week-2 model on a unit list, with one of the unseen-unit methods (design task 1, task 000).

Usage: the unit options below, then ``--`` and the usual ``train_week2.py`` arguments, unchanged:

    python teams/04-ke2/src/units/run_units.py --units-tokenizer U.json --base-tokenizer p1536.json \
        --counts counts_U.json --method bytes_only_rare --min-count 1 -- \
        --config teams/05-architecture/configs/arms/ke2_units/u49m.yaml --tokenizer U.json --byte-table U.npz ...

``--tokenizer-release units`` is added for you. The trainer, its checks, its data path and its evaluation are
Team 5's; this file only installs the unit handling (``methods.install``) and records it in the run's artifacts.
The p1536 baseline runs through the same path (unit list = base), so every arm gets the same prior policy.

One process runs one arm. ``methods.install`` replaces module globals of Team 5's harness (``kas_v2.KASHead``,
``kas_v2.initialize_prior``, ``artifacts.Artifacts``, and ``train_week2``'s ``Artifacts``, ``TOKENIZER_RELEASES`` and
``load_runtime``) for the life of the process. Do not train two arms, or a unit arm and an unpatched run, in one
Python process; start a new process per arm, as the job request does.
"""

from __future__ import annotations

import argparse
import atexit
import json
import signal
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
HARNESS = Path(__file__).resolve().parents[3] / "05-architecture" / "harness"
for p in (SRC, HARNESS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from units.methods import METHODS, UnitSettings, install  # noqa: E402


def parse(argv):
    if "--" not in argv:
        raise SystemExit("Give the unit options, then --, then the train_week2.py arguments")
    split = argv.index("--")
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--units-tokenizer", type=Path, required=True)
    p.add_argument("--base-tokenizer", type=Path, required=True)
    p.add_argument("--counts", type=Path, required=True, help="counts.py output on the same training text")
    p.add_argument("--method", choices=METHODS, default="plain")
    p.add_argument("--min-count", type=int, default=1)
    p.add_argument("--holdout-frac", type=float, default=0.0, help="share of new units kept out of training")
    p.add_argument("--holdout-seed", type=int, default=0)
    p.add_argument("--memory-out", type=Path,
                   help="write the process's peak GPU memory (torch.cuda.max_memory_allocated/reserved) here at exit")
    unit_args = p.parse_args(argv[:split])
    rest = argv[split + 1 :]
    if "--tokenizer-release" not in rest:
        rest += ["--tokenizer-release", "units"]
    return unit_args, rest


def write_memory(path):
    """Peak GPU memory of this process, written at exit, including a stop by SIGTERM (see main)."""
    import torch

    data = {"device": "cpu"}
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        data = {
            "device": torch.cuda.get_device_name(),
            "max_allocated_gb": torch.cuda.max_memory_allocated() / 1024**3,
            "max_reserved_gb": torch.cuda.max_memory_reserved() / 1024**3,
        }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")


def main(argv=None):
    unit_args, rest = parse(list(sys.argv[1:] if argv is None else argv))
    settings = UnitSettings(unit_args.units_tokenizer, unit_args.base_tokenizer, unit_args.counts,
                            method=unit_args.method, min_count=unit_args.min_count,
                            holdout_frac=unit_args.holdout_frac, holdout_seed=unit_args.holdout_seed)
    if unit_args.memory_out is not None:
        atexit.register(write_memory, unit_args.memory_out)
        # Without a Team 7 store the trainer leaves SIGTERM at its default, which skips atexit. Exit through
        # SystemExit instead, so a run stopped by screen.py's kill rule still records its peak memory. With a store
        # the trainer installs its own handler (stop at the next step boundary), which replaces this one.
        signal.signal(signal.SIGTERM, lambda signum, _frame: sys.exit(128 + signum))
    import train_week2

    install(settings, train_module=train_week2)
    sys.argv = [str(HARNESS / "train_week2.py"), *rest]
    return train_week2.main()


if __name__ == "__main__":
    raise SystemExit(main())
