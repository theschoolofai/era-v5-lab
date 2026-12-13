"""Under Slurm, a step that hangs on every attempt is requeued without end: the main run's wrapper has no hang hold.

The main run starts the trainer through queue/job_queue.py run (slurm/mainrun.sbatch:210). When the step watchdog
ends a hang, the trainer writes an exit note with cause hang_watchdog and exits 75 (week2/watchdog.py). The wrapper
passes every 75 on as a retry (job_queue.py:419-422) and Slurm requeues the job (RequeueExit=75). Nothing counts the
hangs: crash_loop counts only crashes (an exit code other than 0, 75 and 78). #1107 added this hold to
ckpt/supervisor.py (HANGLOOP_N hang exits in a row while latest.json stays at the same step: exit 78), but the main
run does not go through the supervisor.

One way to reach it: the step watchdog (--watchdog-s 600, mainrun.sbatch:213) also covers the initial evaluation and
the step-0 save, which waits for the upload, the check and the commit (train_week2.py:1237-1305; Team 5's
test_recovery_step_zero_wait_remains_watchdog_protected keeps that wait under the watchdog). If they take more than
600 s at full size, every attempt of the fresh run ends the same way with nothing committed, and the job is
requeued until a person acts on alert H-14.

The test runs the real wrapper three times as one requeued job (SLURM_JOB_ID 7, SLURM_RESTART_COUNT 0, 1 and 2), with
a fake srun that writes the trainer's hang_watchdog note and exits 75. With no commit between the attempts, the third
must hold the job (78) with a cause that common/reasons.py lists, as the supervisor does. The control commits a new
step before each attempt: that run is making progress and must still be requeued (75, 75, 75). The runs and the setup
check (the wrapper read each hang note) are in setUpClass, so a broken setup is reported as an error, not as the
expected failure.

Expected to fail on main 0863fad3: the wrapper exits 75 on all three attempts. Remove @unittest.expectedFailure with
the fix; until then a pass is an unexpected success.

  cd teams/07-infrastructure/support/tests && python -m pytest test_queue_hang_loop.py -q
"""

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

TEAM7 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TEAM7))
from common.reasons import CAUSES  # noqa: E402

RUN_ID, JOB_ID, ATTEMPTS = "hang-loop", "7", 3

# The trainer as the wrapper sees it after a watchdog exit: one hang_watchdog note for this attempt, then exit 75.
FAKE_SRUN = """#!{python}
import os, sys
sys.path.insert(0, {team7!r})
from common.reasons import write_exit_note
step = int(os.environ["FAKE_HANG_STEP"])
write_exit_note(75, "hang_watchdog", step, "No optimizer step completed for 600.00s after step %d" % step)
sys.exit(75)
"""


def commit(store, step):
    """What a commit leaves for the wrapper to read: the MANIFEST, latest.json and the commit line."""
    run, rel = store / RUN_ID, f"main/step_{step:08d}"
    (run / rel).mkdir(parents=True, exist_ok=True)
    (run / rel / "MANIFEST.json").write_text(json.dumps({"step": step}))
    (run / "latest.json").write_text(json.dumps({"step": step, "branch": "main", "path": rel, "epoch": 1}))
    with open(run / "commits.jsonl", "a") as f:
        f.write(json.dumps({"step": step, "branch": "main", "path": rel, "reason": "interval", "epoch": 1}) + "\n")


def requeued_job(commit_steps=None):
    """Run one job's attempts through the real wrapper. commit_steps: the step committed before each attempt
    (None: nothing is ever committed, and every attempt hangs at step 0). Returns the wrapper's exit codes and
    the job.ended and job.held events."""
    with TemporaryDirectory() as temp:
        root = Path(temp)
        bin_dir, store = root / "bin", root / "store"
        bin_dir.mkdir()
        store.mkdir()
        srun = bin_dir / "srun"
        srun.write_text(FAKE_SRUN.format(python=sys.executable, team7=str(TEAM7)))
        srun.chmod(0o755)
        codes = []
        for restart in range(ATTEMPTS):
            step = 0
            if commit_steps is not None:
                step = commit_steps[restart]
                commit(store, step)
            env = {k: v for k, v in os.environ.items() if not k.startswith("SLURM_")}
            env.update(PATH=f"{bin_dir}{os.pathsep}{os.environ['PATH']}", RUN_ID=RUN_ID, SLURM_JOB_ID=JOB_ID,
                       SLURM_RESTART_COUNT=str(restart), V5_EVENTS_DIR=str(root / "events"),
                       V5_RUNS_DIR=str(root / "runs"), V5_REMOTE_ROOT=str(store),
                       V5_TRAIN_SCRIPT=str(root / "train_week2.py"), FAKE_HANG_STEP=str(step))
            done = subprocess.run(
                [sys.executable, str(TEAM7 / "queue" / "job_queue.py"), "run", "--", "--ntasks-per-node=1", "--",
                 "--run-id", RUN_ID],
                env=env, capture_output=True, text=True, timeout=60)
            codes.append(done.returncode)
        events = [json.loads(line) for p in sorted((root / "events").glob("*.jsonl"))
                  for line in p.read_text().splitlines() if line.strip()]
    ended = [e for e in events if e.get("event") == "job.ended"]
    held = [e for e in events if e.get("event") == "job.held"]
    return codes, ended, held


class HangLoopHoldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.codes, cls.ended, cls.held = requeued_job()
        cls.control = requeued_job(commit_steps=[600, 1200, 1800])
        first = [(e.get("trainer_exit"), e.get("cause")) for e in cls.ended[:ATTEMPTS - 1]]
        if len(cls.ended) != ATTEMPTS or first != [(75, "hang_watchdog")] * (ATTEMPTS - 1):
            raise AssertionError(f"setup: the wrapper did not read the fake trainer's hang notes: {cls.ended}")

    @unittest.expectedFailure
    def test_hangs_with_no_new_commit_hold_the_job(self):
        self.assertEqual(self.codes, [75, 75, 78],
                         f"{ATTEMPTS} hang_watchdog exits in a row with nothing committed; the wrapper requeued "
                         "every one, so Slurm keeps restarting a step that hangs")
        held, = self.held
        self.assertIn(held["cause"], CAUSES, f"the hold's cause {held['cause']!r} is not in common/reasons.py")

    def test_control_hangs_with_a_new_commit_between_them_are_requeued(self):
        codes, ended, held = self.control
        self.assertEqual(codes, [75, 75, 75])
        self.assertEqual([e.get("cause") for e in ended], ["hang_watchdog"] * ATTEMPTS)
        self.assertEqual(held, [])


if __name__ == "__main__":
    unittest.main()
