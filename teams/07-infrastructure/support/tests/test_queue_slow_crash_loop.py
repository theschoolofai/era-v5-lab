"""Under Slurm, a crash that comes back on every attempt is held, however far apart the attempts are (#1971, fixed by
#1975).

On main 0863fad3 the main run's wrapper counted crashes by time only (the line numbers here are from 0863fad3). The
main run starts the trainer through queue/job_queue.py run (slurm/mainrun.sbatch:210). The wrapper retried any exit
other than 0, 75 and 78 as a crash (job_queue.py:419-425) and held the job (78, crash_loop) only when 3 crashes fell
within 1800 s (CRASHLOOP_N, CRASHLOOP_WINDOW_S, job_queue.py:54-55; crash_loop, job_queue.py:135-155). If each attempt
took more than 900 s, 3 crashes never fit in the window, and every crash was requeued. ckpt/supervisor.py also caps
crashes in total (--max-restarts, default 10, supervisor.py:401); the wrapper had no such cap. #1941 counts hangs by
progress (no new commit), not crashes.

One way to reach it: a crash at the same step on every attempt (out of memory on one long batch, a CUDA error, a bad
batch). Each attempt restores the last commit and dies before the next one. An attempt is the requeue (run 11 measured
90 s, adr/0002-job-queue-slurm.md:220), the start-up at full size (not measured; restore was measured at 2.5 to 72 s
per GB, docs/checkpoint_interval.md:33-34) and the training since the last commit (up to the 600 s interval,
mainrun.sbatch:213). With a start-up above about 210 s, a crash just before the next commit was never held. A plain
crash has no alert (common/reasons.py:79). CK-01 does not see the loop: it is built from train.step events, which
train_week2.py does not emit, and its clock restarts at each restore (metrics/evaluate.py:127-137). Q-05 counts the
wrapper's restarts as a rate over the whole run and pages at 10 a day (metrics/evaluate.py:175-176), so on a long run
many restarts pass before anyone is paged.

The test runs the real wrapper three times as one requeued job (SLURM_JOB_ID 7, SLURM_RESTART_COUNT 0, 1 and 2), with
a fake srun that exits 1 and writes no exit note, as an uncaught error does. Step 600 is committed before the first
attempt. The wrapper's clock (time.time) is moved forward between attempts; the test changes nothing in the store.
  - 16 minutes apart, with no new commit, the third crash must hold the job (78) with a cause that common/reasons.py
    lists. On main 0863fad3 the wrapper exited 75 three times.
  - Control: 1 minute apart, the time cap holds the third crash as crash_loop (75, 75, 78).
  - Control: 16 minutes apart, with a new step committed before each attempt, the run is making progress and must
    still be requeued (75, 75, 75).
The runs and the setup checks (the wrapper saw exit 1 on every attempt, and its crash ledger shows the moved clock)
are in setUpClass, so a broken setup is reported as an error.

On main 0863fad3 the wrapper exited 75 on all three slow attempts. Release's #1975 added the hold (CRASHLOOP_N crashes
in a row while latest.json points at the same commit), and the test passes on main now.

  cd teams/07-infrastructure/support/tests && python -m pytest test_queue_slow_crash_loop.py -q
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

RUN_ID, JOB_ID, ATTEMPTS = "slow-crash-loop", "7", 3
SLOW_S, FAST_S = 960, 60   # seconds between attempts on the wrapper's clock: 16 minutes (over 1800 / 2) and 1 minute

# The trainer as the wrapper sees it after an uncaught error: exit 1, no exit note.
FAKE_SRUN = """#!{python}
import sys
print("RuntimeError: the same batch fails on every attempt", file=sys.stderr)
sys.exit(1)
"""

# Runs the real job_queue.py with time.time() moved forward by FAKE_CLOCK_OFFSET_S, as if the earlier attempts had
# taken that long. Only the wrapper's clock moves; its code and the store are not changed.
LAUNCHER = """
import os, runpy, sys, time
real_time, offset = time.time, float(os.environ["FAKE_CLOCK_OFFSET_S"])
time.time = lambda: real_time() + offset
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""


def commit(store, step):
    """What a commit leaves for the wrapper to read: the MANIFEST, latest.json and the commit line."""
    run, rel = store / RUN_ID, f"main/step_{step:08d}"
    (run / rel).mkdir(parents=True, exist_ok=True)
    (run / rel / "MANIFEST.json").write_text(json.dumps({"step": step}))
    (run / "latest.json").write_text(json.dumps({"step": step, "branch": "main", "path": rel, "epoch": 1}))
    with open(run / "commits.jsonl", "a") as f:
        f.write(json.dumps({"step": step, "branch": "main", "path": rel, "reason": "interval", "epoch": 1}) + "\n")


def requeued_job(gap_s, commit_steps):
    """Run one job's attempts through the real wrapper, gap_s seconds apart on the wrapper's clock. commit_steps: the
    step committed before each attempt (None: nothing new). Returns the wrapper's exit codes, the job.ended and
    job.held events, and the times in the wrapper's crash ledger (crashes.json) after the last attempt."""
    with TemporaryDirectory() as temp:
        root = Path(temp)
        bin_dir, store = root / "bin", root / "store"
        bin_dir.mkdir()
        store.mkdir()
        srun = bin_dir / "srun"
        srun.write_text(FAKE_SRUN.format(python=sys.executable))
        srun.chmod(0o755)
        codes = []
        for restart in range(ATTEMPTS):
            if commit_steps[restart] is not None:
                commit(store, commit_steps[restart])
            env = {k: v for k, v in os.environ.items() if not k.startswith(("SLURM_", "CRASHLOOP_"))}
            env.update(PATH=f"{bin_dir}{os.pathsep}{os.environ['PATH']}", RUN_ID=RUN_ID, SLURM_JOB_ID=JOB_ID,
                       SLURM_RESTART_COUNT=str(restart), V5_EVENTS_DIR=str(root / "events"),
                       V5_RUNS_DIR=str(root / "runs"), V5_REMOTE_ROOT=str(store),
                       V5_TRAIN_SCRIPT=str(root / "train_week2.py"),
                       CRASHLOOP_N="3", CRASHLOOP_WINDOW_S="1800",   # the defaults; mainrun.sbatch does not set them
                       FAKE_CLOCK_OFFSET_S=str(restart * gap_s))
            done = subprocess.run(
                [sys.executable, "-c", LAUNCHER, str(TEAM7 / "queue" / "job_queue.py"), "run", "--",
                 "--ntasks-per-node=1", "--", "--run-id", RUN_ID],
                cwd=root, env=env, capture_output=True, text=True, timeout=60)
            codes.append(done.returncode)
        ledger = store / RUN_ID / "crashes.json"
        times = [r["time"] for r in json.loads(ledger.read_text())] if ledger.exists() else []
        events = [json.loads(line) for p in sorted((root / "events").glob("*.jsonl"))
                  for line in p.read_text().splitlines() if line.strip()]
    ended = [e for e in events if e.get("event") == "job.ended"]
    held = [e for e in events if e.get("event") == "job.held"]
    return codes, ended, held, times


class SlowCrashLoopHoldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.slow = requeued_job(SLOW_S, [600, None, None])
        cls.fast = requeued_job(FAST_S, [600, None, None])
        cls.progress = requeued_job(SLOW_S, [600, 1200, 1800])
        for name, run in (("slow", cls.slow), ("fast", cls.fast), ("progress", cls.progress)):
            exits = [e.get("trainer_exit") for e in run[1]]
            if exits != [1] * ATTEMPTS:
                raise RuntimeError(f"setup ({name}): the wrapper did not see the fake trainer's exit 1 on every "
                                   f"attempt: {run[1]}")
        for name, gap, run in (("slow", SLOW_S, cls.slow), ("fast", FAST_S, cls.fast)):
            times = run[3]
            gaps = [b - a for a, b in zip(times, times[1:])]
            if not gaps or not all(gap <= g < gap + 60 for g in gaps):
                raise RuntimeError(f"setup ({name}): the crash ledger does not show crashes {gap} s apart on the "
                                   f"wrapper's clock: {times}")

    def test_crashes_with_no_new_commit_hold_the_job_however_far_apart(self):
        codes, _, held, _ = self.slow
        self.assertEqual(codes, [75, 75, 78],
                         f"{ATTEMPTS} crashes in a row, {SLOW_S} s apart, with latest.json at step 600 throughout; "
                         "the wrapper requeued every one, so Slurm keeps restarting a crash that comes back on "
                         "every attempt")
        held, = held
        self.assertIn(held["cause"], CAUSES, f"the hold's cause {held['cause']!r} is not in common/reasons.py")

    def test_control_crashes_close_together_are_held_as_crash_loop(self):
        codes, ended, held, _ = self.fast
        self.assertEqual(codes, [75, 75, 78])
        self.assertEqual([e.get("cause") for e in ended], ["crash", "crash", "crash_loop"])
        self.assertEqual([e.get("cause") for e in held], ["crash_loop"])

    def test_control_crashes_with_a_new_commit_between_them_are_requeued(self):
        codes, _, held, _ = self.progress
        self.assertEqual(codes, [75, 75, 75])
        self.assertEqual(held, [])


if __name__ == "__main__":
    unittest.main()
