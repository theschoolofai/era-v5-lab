"""Train one design-task-4 arm with Team 5's trainer.

    python teams/04-ke2/src/arch49m/run_arch.py --arm drop10 [--head fold|gather] -- <train_week2.py arguments>

Everything after ``--`` goes to ``teams/05-architecture/harness/train_week2.py`` unchanged (it must include ``--out``).
Before training, ``<out>/arch_arm.json`` records the arm, the head, and the sha256 of this package and of the fold
head; once the model is built it adds the parameter count and the optimizer groups. ``<out>/optim_time.jsonl`` holds
the optimizer time of every step. One process trains one arm (``install`` patches module globals).
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from arch49m.arms import ARMS  # noqa: E402
from arch49m.install import FOLD_DIR, HARNESS, HEADS, install  # noqa: E402

CLAIMED = 3   # exit code: another session has this arm:seed (arch49m/elsewhere.txt)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_hashes() -> dict:
    files = [*sorted((SRC / "arch49m").glob("*.py")), FOLD_DIR / "kas_fold.py"]
    return {str(f.relative_to(SRC.parents[1])): sha256(f) for f in files}


def parse(argv):
    if "--" not in argv:
        raise SystemExit("Give the arm options, then --, then the train_week2.py arguments")
    split = argv.index("--")
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--arm", required=True, choices=sorted(ARMS))
    p.add_argument("--head", default="fold", choices=HEADS)
    a = p.parse_args(argv[:split])
    rest = argv[split + 1:]
    if "--out" not in rest:
        raise SystemExit("the train_week2.py arguments must include --out")
    return a, rest, Path(rest[rest.index("--out") + 1])


def main(argv=None):
    a, rest, out = parse(sys.argv[1:] if argv is None else argv)
    arm = ARMS[a.arm]
    seed = int(rest[rest.index("--seed") + 1]) if "--seed" in rest else None
    if os.environ.get("ARCH_SCREEN_EXPLICIT") != "1":
        from arch49m.screen_arch import claimed_elsewhere

        if (a.arm, seed) in claimed_elsewhere():
            print(f"{a.arm}:{seed} is claimed by another session (arch49m/elsewhere.txt); not training it", flush=True)
            return CLAIMED
    # train_week2 refuses an existing --out, so the record is written once the model is built (the trainer has made
    # the directory by then), never before.
    record = {"arm": dataclasses.asdict(arm), "head": a.head, "src_sha256": source_hashes()}

    def on_build(model, optimizer):
        groups = {name: sum(len(g["params"]) for g in o.param_groups) for name, o in getattr(optimizer, "named", [])}
        record.update(param_count=sum(p.numel() for p in model.parameters()), optimizer_groups=groups,
                      head_class=type(model.head).__name__)
        out.mkdir(parents=True, exist_ok=True)
        (out / "arch_arm.json").write_text(json.dumps(record, indent=2) + "\n")

    if str(HARNESS) not in sys.path:
        sys.path.insert(0, str(HARNESS))
    import train_week2

    restore = install(arm, train_week2, head=a.head, out_dir=out, on_build=on_build)
    argv_before = sys.argv
    sys.argv = [str(HARNESS / "train_week2.py"), *rest]
    try:
        return train_week2.main()
    finally:
        sys.argv = argv_before
        restore()


if __name__ == "__main__":
    sys.exit(main())
