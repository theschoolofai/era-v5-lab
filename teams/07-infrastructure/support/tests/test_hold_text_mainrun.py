"""#1943: the hold texts name steps the main run accepts.

On the main run (V5_TRAINER=week2) slurm/mainrun.sbatch holds a job with TRAIN_EXTRA, and the argument file may not
set --allow-env-change, --skip or --branch. So the old texts sent the operator to a step the main run refuses:
"resubmit with TRAIN_EXTRA=--allow-env-change" for a changed environment, and "TRAIN_EXTRA=--from-step ... --skip
... --branch ..." for a rollback. A held run now continues only through a reviewed record (common/approval.py):
V5_CHANGE_APPROVAL for a change, V5_ROLLBACK for a rollback. The texts name those, and name TRAIN_EXTRA only for
Team 7's test trainer.

    python -m pytest teams/07-infrastructure/support/tests/test_hold_text_mainrun.py -q
"""
from pathlib import Path
import re
import sys

TEAM7 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TEAM7))
from common.reasons import CAUSES, ROLLBACK  # noqa: E402

MAINRUN = (TEAM7 / "slurm" / "mainrun.sbatch").read_text()
ENV = CAUSES["EnvMismatchError"]["you_do"]


def test_the_main_run_refuses_the_flags_and_reads_the_records():
    # the premise: if the launcher changes, these texts change with it
    unsupported = re.search(r"^unsupported=\(([^)]*)\)", MAINRUN, re.M).group(1).split()
    assert {"--allow-env-change", "--skip", "--branch"} <= set(unsupported)
    assert "TRAIN_EXTRA is simulation-only" in MAINRUN
    assert "V5_CHANGE_APPROVAL" in MAINRUN and "V5_ROLLBACK" in MAINRUN


def test_the_environment_text_names_the_steps_the_main_run_accepts():
    assert "go back to the image, code and config" in ENV and "new RUN_ID from step 0" in ENV
    assert "V5_CHANGE_APPROVAL=<record>" in ENV and "tensors still load strictly" in ENV


def test_the_environment_text_does_not_send_the_main_run_to_the_override():
    # the override is named only for Team 7's test trainer, after the main-run steps
    assert not ENV.startswith("if the change is intended and approved, resubmit with TRAIN_EXTRA")
    assert ENV.index("TRAIN_EXTRA=--allow-env-change") > ENV.index("V5_CHANGE_APPROVAL")
    assert "test trainer" in ENV[ENV.index("TRAIN_EXTRA=--allow-env-change") - 60:]


def test_the_rollback_text_names_the_record_and_keeps_train_extra_for_the_test_trainer():
    for cause in ("nonfinite", "loss_spike"):
        text = CAUSES[cause]["you_do"]
        assert text.startswith(ROLLBACK)
        assert "V5_ROLLBACK=<record>" in text and "scancel" in text
        assert text.index("TRAIN_EXTRA") > text.index("V5_ROLLBACK") and "test trainer takes TRAIN_EXTRA" in text
    assert not ROLLBACK.startswith("roll back: sbatch --export=ALL,TRAIN_EXTRA")


def test_a_frozen_tensor_fix_continues_through_a_change_record_not_a_rollback():
    # the fix changes the code, and a rollback restores with strict identity (D4); the last checkpoint is good
    text = CAUSES["FrozenChangedError"]["you_do"]
    assert "V5_CHANGE_APPROVAL" in text and "last checkpoint is still good" in text
    assert "V5_ROLLBACK" not in text and "TRAIN_EXTRA" not in text
