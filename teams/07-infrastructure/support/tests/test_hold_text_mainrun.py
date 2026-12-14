"""#1943: the hold text of EnvMismatchError names steps the main run accepts.

On the main run (V5_TRAINER=week2) slurm/mainrun.sbatch holds a job with TRAIN_EXTRA and lists --allow-env-change
as unsupported, and Team 05's train_week2.py refuses --allow-env-change and accepts --resume-allow-change only with
--smoke. So the main run has no override for a changed environment. The hold text told the operator to resubmit
with TRAIN_EXTRA=--allow-env-change. It now names the two steps that work (go back to the checkpoint's image, code
and config, or a new RUN_ID from step 0), says the main run has no override, and leaves the approval question to
TSAI (#1943).

    python -m pytest teams/07-infrastructure/support/tests/test_hold_text_mainrun.py -q
"""
from pathlib import Path
import re
import sys

TEAM7 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TEAM7))
from common.reasons import CAUSES  # noqa: E402

MAINRUN = (TEAM7 / "slurm" / "mainrun.sbatch").read_text()
TEXT = CAUSES["EnvMismatchError"]["you_do"]


def test_the_main_run_refuses_the_override():  # the premise: if the launcher changes, this text changes with it
    unsupported = re.search(r"^unsupported=\(([^)]*)\)", MAINRUN, re.M).group(1).split()
    assert "--allow-env-change" in unsupported
    assert "TRAIN_EXTRA is simulation-only" in MAINRUN


def test_the_hold_text_names_the_steps_the_main_run_accepts():
    assert "go back to the image, code and config" in TEXT and "new RUN_ID from step 0" in TEXT
    assert "main run has no override" in TEXT and "#1943" in TEXT


def test_the_hold_text_does_not_send_the_main_run_to_the_override():
    # the override is named only for Team 7's test trainer, after the main-run steps
    assert not TEXT.startswith("if the change is intended and approved, resubmit with TRAIN_EXTRA")
    assert TEXT.index("TRAIN_EXTRA=--allow-env-change") > TEXT.index("new RUN_ID from step 0")
    assert "test trainer" in TEXT[TEXT.index("TRAIN_EXTRA=--allow-env-change") - 60:]
