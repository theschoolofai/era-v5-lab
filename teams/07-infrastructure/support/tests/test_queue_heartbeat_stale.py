"""The main run's job wrapper kills a frozen trainer from outside, through the heartbeat (#2048).

On the official launch path (launch.sh -> slurm/mainrun.sbatch -> queue/job_queue.py run -> srun -> train_week2.py)
nothing outside the trainer watched for a frozen one: the trainer's heartbeat (common/heartbeat.py beat()) is a no-op
without V5_HEARTBEAT_FILE, and only ckpt/supervisor.py set it, which mainrun.sbatch does not run. The step watchdog is a
thread inside the trainer, so a stopped process, a GPU fault in D-state or native code holding the GIL hang the node
until a person kills the job. run() now sets the heartbeat file for the trainers and watches it, with the supervisor's
rule (armed at a rank's first beat; "final" ends the watch; older than V5_HEARTBEAT_S is a hang).

The wrapper runs for real, with a fake srun (a #! script) that plays the trainer: it beats through common/heartbeat.py
and then freezes, keeps beating, never beats, or beats "final". V5_HEARTBEAT_S is 2 s, so a freeze ends in seconds.
POSIX only (the fake srun is a #! script).

  cd teams/07-infrastructure/support/tests && python -m pytest test_queue_heartbeat_stale.py -q
"""

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import unittest

TEAM7 = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(TEAM7), str(TEAM7 / "queue")]
from common.reasons import CAUSES  # noqa: E402
import job_queue  # noqa: E402

FAKE_SRUN = """#!{python}
import os, sys, time
sys.path.insert(0, {team7!r})
from common.heartbeat import beat
mode = os.environ["FAKE_MODE"]
if mode == "freeze":            # one step, then frozen: no more beats, no exit
    beat(); time.sleep(120)
elif mode == "beating":         # a healthy trainer: a beat every 0.5 s for 4 s, then done
    for _ in range(8):
        beat(); time.sleep(0.5)
elif mode == "never":           # a slow restore: no beat at all for 4 s, then done
    time.sleep(4)
elif mode == "final":           # the last step, then a long final save: beat(final=True) ends the watch
    beat(); beat(final=True); time.sleep(4)
sys.exit(0)
"""


def wrapper(mode, heartbeat_s="2"):
    """Run job_queue.py run once with the fake trainer; return (exit code, seconds, job.ended events, notes, files)."""
    with TemporaryDirectory() as temp:
        root = Path(temp)
        bin_dir = root / "bin"
        bin_dir.mkdir()
        srun = bin_dir / "srun"
        srun.write_text(FAKE_SRUN.format(python=sys.executable, team7=str(TEAM7)))
        srun.chmod(0o755)
        env = {k: v for k, v in os.environ.items() if not k.startswith(("SLURM_", "V5_HEARTBEAT"))}
        env.update(PATH=f"{bin_dir}{os.pathsep}{os.environ['PATH']}", RUN_ID="beat", SLURM_JOB_ID="7",
                   SLURM_RESTART_COUNT="0", V5_EVENTS_DIR=str(root / "events"), V5_RUNS_DIR=str(root / "runs"),
                   V5_REMOTE_ROOT=str(root / "store"), V5_TRAIN_SCRIPT=str(root / "train_week2.py"),
                   V5_HEARTBEAT_S=heartbeat_s, FAKE_MODE=mode)
        started = time.monotonic()
        done = subprocess.run([sys.executable, str(TEAM7 / "queue" / "job_queue.py"), "run", "--", "--", "--run-id", "beat"],
                              env=env, capture_output=True, text=True, timeout=90)
        took = time.monotonic() - started
        events = [json.loads(line) for p in sorted((root / "events").glob("*.jsonl"))
                  for line in p.read_text().splitlines() if line.strip()]
        notes = [json.loads(p.read_text()) for p in (root / "runs").rglob("exit-*.json")]
        files = sorted(p.name for p in (root / "runs").rglob("heartbeat-*"))
    return done.returncode, took, [e for e in events if e.get("event") == "job.ended"], notes, files, done.stderr


@unittest.skipIf(os.name == "nt", "the fake srun is a #! script; run these on Linux or macOS")
class HeartbeatStaleTests(unittest.TestCase):
    def test_a_frozen_trainer_is_killed_and_ends_as_a_hang(self):
        code, took, ended, notes, files, err = wrapper("freeze")
        self.assertEqual(code, 75, err)                        # requeued as a hang, as hang_watchdog is
        self.assertLess(took, 30)                             # not the fake trainer's 120 s
        end, = ended
        self.assertEqual((end.get("trainer_exit"), end.get("cause")), (75, "heartbeat_stale"))
        note, = notes
        self.assertEqual((note["code"], note["cause"]), (75, "heartbeat_stale"))
        self.assertIn("heartbeat_stale", CAUSES)
        self.assertEqual(files, ["heartbeat-7-0.rank0"])      # the trainer got the file, in the runs folder

    def test_a_trainer_that_keeps_beating_is_left_alone(self):
        code, _, ended, notes, _, err = wrapper("beating")
        self.assertEqual(code, 0, err)
        self.assertEqual([e.get("cause") for e in ended], ["done"])
        self.assertEqual(notes, [])

    def test_a_trainer_that_has_not_beaten_yet_is_not_a_hang(self):
        code, _, _, notes, _, err = wrapper("never")
        self.assertEqual((code, notes), (0, []), err)

    def test_after_a_final_beat_the_final_save_is_not_watched(self):
        code, _, _, notes, _, err = wrapper("final")
        self.assertEqual((code, notes), (0, []), err)


class WaitUnitTests(unittest.TestCase):
    def test_off_is_a_plain_wait_and_stale_age_reads_only_armed_ranks(self):
        class Child:
            def wait(self, timeout=None):
                return 0
        self.assertEqual(job_queue.wait_with_heartbeat(Child(), "unused", 0, lambda: False), 0)
        with TemporaryDirectory() as temp:
            prefix = str(Path(temp) / "heartbeat-7-0")
            self.assertIsNone(job_queue.stale_beat_age(prefix))
            Path(prefix + ".rank0").write_text("")
            Path(prefix + ".rank1").write_text("final")
            old = time.time() - 100
            os.utime(prefix + ".rank0", (old, old))
            os.utime(prefix + ".rank1", (old - 1000, old - 1000))
            self.assertAlmostEqual(job_queue.stale_beat_age(prefix), 100, delta=5)   # the final rank is not counted


if __name__ == "__main__":
    unittest.main()
