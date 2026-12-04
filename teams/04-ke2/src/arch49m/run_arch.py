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
import time
from datetime import datetime, timezone
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from arch49m.arms import ARMS  # noqa: E402
from arch49m.install import FOLD_DIR, HARNESS, HEADS, install  # noqa: E402

CLAIMED = 3   # exit code: another session has this arm:seed (arch49m/elsewhere.txt)
NO_TIME = 4   # exit code: the Kaggle session ends before this run could finish
# Kaggle stops a session at 12 h, and a stopped version may not keep /kaggle/working. A run that cannot finish inside
# SESSION_HOURS of the session is declined, so the queue drains and the notebook ends on its own with its outputs saved.
SESSION_HOURS = float(os.environ.get("ARCH_SESSION_HOURS", "11.75"))
END_MARGIN_MIN = 20   # minutes kept free at the session end for the run's last evaluation and the notebook's own end
# one cloud GPU: about 2.4 h of training plus held-out evaluations; mtp scores three heads per step
EXPECTED_HOURS = {"mtp": 3.6}


def expected_hours(arm: str) -> float:
    return EXPECTED_HOURS.get(arm, 2.75)


def session_hours_left(run_out: Path):
    """Hours left in a Kaggle session, from the first line of <OUT>/kaggle_screen.log ("== <UTC time> commit ...");
    None off Kaggle (no kaggle_screen.log: local_screen.sh writes local_screen.log), where there is no cap."""
    log = Path(run_out).parent.parent / "kaggle_screen.log"
    if not log.is_file():
        return None
    first = log.read_text(encoding="utf8").splitlines()[0].split()
    started = datetime.strptime(first[1], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()
    return SESSION_HOURS - (time.time() - started) / 3600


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
    left = session_hours_left(out)
    if left is not None and left < expected_hours(a.arm):
        print(f"{a.arm}:{seed} needs about {expected_hours(a.arm):.1f} h, the Kaggle session has {max(left, 0):.1f} h left; "
              "not starting it", flush=True)
        return NO_TIME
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
    if left is not None:
        # The trainer stops itself cleanly at run.max_time_min (summary "timed_out", metrics kept). Lower it to the session
        # time left, so a run slower than expected still ends before Kaggle's cap and the notebook keeps its outputs.
        cap_min = max(1.0, left * 60 - END_MARGIN_MIN)
        original_resolve = train_week2.resolve_run_config

        def resolve_run_config(cfg, *args, **kwargs):
            cfg = original_resolve(cfg, *args, **kwargs)
            cfg["run"]["max_time_min"] = min(cfg["run"]["max_time_min"], cap_min)
            record["max_time_min"] = cfg["run"]["max_time_min"]
            return cfg

        train_week2.resolve_run_config = resolve_run_config
        undo_resolve = lambda: setattr(train_week2, "resolve_run_config", original_resolve)  # noqa: E731
    else:
        undo_resolve = lambda: None  # noqa: E731
    argv_before = sys.argv
    sys.argv = [str(HARNESS / "train_week2.py"), *rest]
    try:
        return train_week2.main()
    finally:
        sys.argv = argv_before
        undo_resolve()
        restore()


if __name__ == "__main__":
    sys.exit(main())
