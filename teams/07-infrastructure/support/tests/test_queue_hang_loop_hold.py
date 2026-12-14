"""Under Slurm, a step that hangs on every attempt must be held, not requeued without end (#1924).

The main run starts the trainer through queue/job_queue.py run (slurm/mainrun.sbatch:210). When the step watchdog
ends a hang, the trainer writes an exit note with cause hang_watchdog and exits 75 (week2/watchdog.py). Before #1924
the wrapper passed every 75 on as a retry and Slurm requeued the job (RequeueExit=75). Nothing counted the hangs:
crash_loop counts only crashes (an exit code other than 0, 75 and 78). #1107 added the hold to ckpt/supervisor.py
(HANGLOOP_N hang exits in a row while latest.json stays at the same step: exit 78), but the main run does not go
through the supervisor. The wrapper now has the same rule (job_queue.hang_loop()).

One way to reach it: the step watchdog (--watchdog-s 600, mainrun.sbatch:213) also covers the initial evaluation and
the step-0 save, which waits for the upload, the check and the commit (train_week2.py:1237-1305; Team 5's
test_recovery_step_zero_wait_remains_watchdog_protected keeps that wait under the watchdog). If they take more than
600 s at full size, every attempt of the fresh run ends the same way with nothing committed.

The end-to-end tests run the real wrapper as one requeued job (SLURM_JOB_ID 7, SLURM_RESTART_COUNT 0, 1, 2, ...),
with a fake srun that writes the trainer's exit note and exits. With no commit between the attempts, the third hang
must hold the job (78) with a cause that common/reasons.py lists, as the supervisor does. The control commits a new
step before each attempt: that run is making progress and must still be requeued (75, 75, 75). The runs and the setup
check (the wrapper read each hang note) are in setUpClass, so a broken setup is reported as an error, not as a wrong
answer. They need a POSIX shell (the fake srun is a #! script), so they are skipped on Windows.

The unit tests call job_queue.hang_loop() on a local store and run everywhere: the pointer rule, consecutive
attempts, a store that cannot be read or does not answer in time, a write that loses a race, a broken hangs.json,
the HANGLOOP_N setting, and the reset on a hold.

  cd teams/07-infrastructure/support/tests && python -m pytest test_queue_hang_loop_hold.py -q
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
from ckpt.store import Conflict, LocalStore  # noqa: E402
from common.reasons import CAUSES  # noqa: E402
import job_queue  # noqa: E402

RUN_ID, JOB_ID, ATTEMPTS = "hang-loop", "7", 3
HANG, HEARTBEAT, SAVED, CRASH = (75, "hang_watchdog"), (75, "heartbeat_stale"), (75, "saved_and_stopped"), (1, "")

# The trainer as the wrapper sees it: one exit note for this attempt (none if FAKE_CAUSE is empty), then the exit code.
FAKE_SRUN = """#!{python}
import os, sys
sys.path.insert(0, {team7!r})
from common.reasons import write_exit_note
step = int(os.environ["FAKE_HANG_STEP"])
code, cause = int(os.environ.get("FAKE_CODE", "75")), os.environ.get("FAKE_CAUSE", "hang_watchdog")
if cause:
    write_exit_note(code, cause, step, "No optimizer step completed for 600.00s after step %d" % step)
sys.exit(code)
"""


def commit(store, step):
    """What a commit leaves for the wrapper to read: the MANIFEST, latest.json and the commit line."""
    run, rel = store / RUN_ID, f"main/step_{step:08d}"
    (run / rel).mkdir(parents=True, exist_ok=True)
    (run / rel / "MANIFEST.json").write_text(json.dumps({"step": step}))
    (run / "latest.json").write_text(json.dumps({"step": step, "branch": "main", "path": rel, "epoch": 1}))
    with open(run / "commits.jsonl", "a") as f:
        f.write(json.dumps({"step": step, "branch": "main", "path": rel, "reason": "interval", "epoch": 1}) + "\n")


def requeued_job(commit_steps=None, plan=None, record=None):
    """Run one job's attempts through the real wrapper.

    plan: (exit code, note cause) per attempt; default ATTEMPTS hangs. commit_steps: the step committed before each
    attempt (None, or a None entry: nothing new is committed, and the attempt ends at the last committed step or 0).
    record: a dict that receives, per attempt, the bytes of hangs.json after it ("ledger", None if absent) and the
    wrapper's stderr ("stderr"). Returns the wrapper's exit codes and the job.ended and job.held events."""
    plan = plan or [HANG] * ATTEMPTS
    with TemporaryDirectory() as temp:
        root = Path(temp)
        bin_dir, store = root / "bin", root / "store"
        bin_dir.mkdir()
        store.mkdir()
        srun = bin_dir / "srun"
        srun.write_text(FAKE_SRUN.format(python=sys.executable, team7=str(TEAM7)))
        srun.chmod(0o755)
        codes, step = [], 0
        for restart, (code, cause) in enumerate(plan):
            if commit_steps is not None and commit_steps[restart] is not None:
                step = commit_steps[restart]
                commit(store, step)
            env = {k: v for k, v in os.environ.items() if not k.startswith("SLURM_")}
            env.pop("HANGLOOP_N", None)
            env.update(PATH=f"{bin_dir}{os.pathsep}{os.environ['PATH']}", RUN_ID=RUN_ID, SLURM_JOB_ID=JOB_ID,
                       SLURM_RESTART_COUNT=str(restart), V5_EVENTS_DIR=str(root / "events"),
                       V5_RUNS_DIR=str(root / "runs"), V5_REMOTE_ROOT=str(store),
                       V5_TRAIN_SCRIPT=str(root / "train_week2.py"), FAKE_HANG_STEP=str(step),
                       FAKE_CODE=str(code), FAKE_CAUSE=cause)
            done = subprocess.run(
                [sys.executable, str(TEAM7 / "queue" / "job_queue.py"), "run", "--", "--ntasks-per-node=1", "--",
                 "--run-id", RUN_ID],
                env=env, capture_output=True, text=True, timeout=60)
            codes.append(done.returncode)
            if record is not None:
                ledger = store / RUN_ID / "hangs.json"
                record.setdefault("ledger", []).append(ledger.read_bytes() if ledger.exists() else None)
                record.setdefault("stderr", []).append(done.stderr)
        events = [json.loads(line) for p in sorted((root / "events").glob("*.jsonl"))
                  for line in p.read_text().splitlines() if line.strip()]
    ended = [e for e in events if e.get("event") == "job.ended"]
    held = [e for e in events if e.get("event") == "job.held"]
    return codes, ended, held


@unittest.skipIf(os.name == "nt", "the fake srun is a #! script; run these on Linux or macOS")
class HangLoopHoldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = {}
        cls.codes, cls.ended, cls.held = requeued_job(record=cls.record)
        cls.control = requeued_job(commit_steps=[600, 1200, 1800])
        first = [(e.get("trainer_exit"), e.get("cause")) for e in cls.ended[:ATTEMPTS - 1]]
        if len(cls.ended) != ATTEMPTS or first != [(75, "hang_watchdog")] * (ATTEMPTS - 1):
            raise AssertionError(f"setup: the wrapper did not read the fake trainer's hang notes: {cls.ended}")

    def test_hangs_with_no_new_commit_hold_the_job(self):
        self.assertEqual(self.codes, [75, 75, 78],
                         f"{ATTEMPTS} hang_watchdog exits in a row with nothing committed; the wrapper requeued "
                         "every one, so Slurm keeps restarting a step that hangs")
        held, = self.held
        self.assertIn(held["cause"], CAUSES, f"the hold's cause {held['cause']!r} is not in common/reasons.py")
        self.assertEqual(held["cause"], "hang_loop")

    def test_the_job_log_counts_the_hangs_before_the_hold(self):
        logs = self.record["stderr"]
        self.assertIn("(hang 1 of 3 with no new commit)", logs[0])
        self.assertIn("(hang 2 of 3 with no new commit)", logs[1])
        self.assertIn("3 hang exits in a row with no new commit (nothing committed yet)", logs[2])

    def test_control_hangs_with_a_new_commit_between_them_are_requeued(self):
        codes, ended, held = self.control
        self.assertEqual(codes, [75, 75, 75])
        self.assertEqual([e.get("cause") for e in ended], ["hang_watchdog"] * ATTEMPTS)
        self.assertEqual(held, [])


@unittest.skipIf(os.name == "nt", "the fake srun is a #! script; run these on Linux or macOS")
class HangLoopRulesTests(unittest.TestCase):
    """What else starts the count again, and what the hold leaves behind (the wrapper's rules match the supervisor's)."""

    def test_a_saved_stop_between_hangs_starts_the_count_again_without_touching_the_store(self):
        record = {}
        codes, _, held = requeued_job(plan=[HANG, SAVED, HANG, HANG], record=record)
        self.assertEqual(codes, [75, 75, 75, 75])
        self.assertEqual(held, [])
        self.assertIsNotNone(record["ledger"][0])
        self.assertEqual(record["ledger"][1], record["ledger"][0], "a healthy exit must not write the hang count")

    def test_a_crash_between_hangs_starts_the_count_again(self):
        codes, ended, held = requeued_job(plan=[HANG, CRASH, HANG, HANG])
        self.assertEqual(codes, [75, 75, 75, 75])
        self.assertEqual([e["cause"] for e in ended], ["hang_watchdog", "crash", "hang_watchdog", "hang_watchdog"])
        self.assertEqual(held, [])

    def test_heartbeat_kills_count_as_hangs(self):
        codes, _, held = requeued_job(plan=[HEARTBEAT, HANG, HEARTBEAT])
        self.assertEqual(codes, [75, 75, 78])
        self.assertEqual([h["cause"] for h in held], ["hang_loop"])

    def test_a_released_job_gets_a_fresh_count(self):
        codes, _, held = requeued_job(plan=[HANG] * 4)
        self.assertEqual(codes, [75, 75, 78, 75])
        self.assertEqual(len(held), 1)

    def test_a_healthy_run_never_writes_a_hang_count(self):
        record = {}
        codes, _, _ = requeued_job(plan=[SAVED] * 3, record=record)
        self.assertEqual(codes, [75, 75, 75])
        self.assertEqual(record["ledger"], [None, None, None])


# ---------------------------------------------------------------- hang_loop() itself, on a local store (any OS)
def hang(run, restart, job="7", cause="hang_watchdog"):
    return job_queue.hang_loop(str(run), cause, job, restart)


def point(run, step, path, epoch=1, job="7"):
    """latest.json as a commit (path set) or a claim (epoch and job bumped, step and path kept) leaves it."""
    run.mkdir(parents=True, exist_ok=True)
    (run / "latest.json").write_text(json.dumps({"step": step, "branch": "main", "path": path, "epoch": epoch,
                                                 "job": job}))


def ledger(run):
    return json.loads((run / "hangs.json").read_text())


def events(path):
    return "".join(p.read_text() for p in path.glob("*.jsonl")) if path.exists() else ""


def test_the_count_follows_the_pointer_not_the_epoch(tmp_path):
    run = tmp_path / "run"
    assert hang(run, 0) == (False, 1, None)                      # nothing committed
    point(run, 600, "main/step_00000600")
    assert hang(run, 1) == (False, 1, 600)                       # a new commit: the count starts again
    point(run, 600, "main/step_00000600", epoch=2)               # the next attempt's claim: same step and path
    assert hang(run, 2) == (False, 2, 600)
    assert ledger(run)["count"] == 2
    point(run, 600, "main/step_00000600", epoch=3)
    assert hang(run, 3) == (True, 3, 600)


def test_only_consecutive_attempts_of_one_job_count(tmp_path):
    run = tmp_path / "run"
    assert hang(run, 0)[:2] == (False, 1)
    assert hang(run, 2)[:2] == (False, 1)                        # restart 1 was another kind of exit
    assert hang(run, 3, job="8")[:2] == (False, 1)               # a new sbatch: a person acted
    other = tmp_path / "nojob"
    assert [hang(other, r, job=None)[:2] for r in range(4)] == [(False, 1)] * 4


def test_a_store_that_cannot_be_read_never_holds(tmp_path, monkeypatch):
    monkeypatch.setenv("V5_EVENTS_DIR", str(tmp_path / "ev"))
    monkeypatch.setattr(job_queue, "open_store", lambda url: (_ for _ in ()).throw(OSError("S3 unreachable")))
    assert job_queue.hang_loop("s3://nowhere/run", "hang_watchdog", "7", 2) == (False, 0, None)
    assert "hang_ledger_unavailable" in events(tmp_path / "ev")


class SlowStore(LocalStore):
    def get_json_ver(self, key):
        time.sleep(1.0)
        return super().get_json_ver(key)


def test_a_store_that_does_not_answer_in_time_never_holds(tmp_path, monkeypatch):
    monkeypatch.setenv("V5_EVENTS_DIR", str(tmp_path / "ev"))
    monkeypatch.setattr(job_queue, "LEDGER_TIMEOUT_S", 0.1)
    monkeypatch.setattr(job_queue, "open_store", SlowStore)
    t0 = time.time()
    assert hang(tmp_path / "run", 0) == (False, 0, None)
    assert time.time() - t0 < 0.8
    assert "TimeoutError" in events(tmp_path / "ev")


class RacedStore(LocalStore):
    def put_json_if(self, key, obj, ver):
        raise Conflict(f"{key}: another writer")


def test_a_write_that_loses_a_race_never_holds(tmp_path, monkeypatch):
    monkeypatch.setenv("V5_EVENTS_DIR", str(tmp_path / "ev"))
    monkeypatch.setattr(job_queue, "open_store", RacedStore)
    assert hang(tmp_path / "run", 0) == (False, 0, None)
    assert "Conflict" in events(tmp_path / "ev")


def test_a_broken_hang_count_starts_from_one(tmp_path):
    good = {"step": None, "path": None, "job_id": "7", "restart": 0}
    broken = ["[]", '"x"', "not json {", json.dumps(dict(good, count="2")), json.dumps(dict(good, count=True)),
              json.dumps(dict(good, count=-1)), json.dumps(dict(good, count=2, restart=True))]
    for i, text in enumerate(broken):
        run = tmp_path / f"run{i}"
        run.mkdir()
        (run / "hangs.json").write_text(text)
        assert hang(run, 1) == (False, 1, None), text
        assert ledger(run)["count"] == 1, text


def test_hangloop_n_is_read_safely(tmp_path, monkeypatch):
    monkeypatch.setattr(job_queue, "HANGLOOP_N", 2)
    run = tmp_path / "run"
    assert [hang(run, r)[:2] for r in range(2)] == [(False, 1), (True, 2)]
    for raw, want in (("abc", 3), ("", 3), ("0", 1), ("-4", 1), ("5", 5)):
        monkeypatch.setenv("HANGLOOP_N", raw)
        assert job_queue._positive_int_env("HANGLOOP_N", 3) == want, raw


def test_the_hold_resets_the_count(tmp_path):
    run = tmp_path / "run"
    assert [hang(run, r)[0] for r in range(3)] == [False, False, True]
    assert ledger(run)["count"] == 0
    assert hang(run, 3)[:2] == (False, 1)


if __name__ == "__main__":
    unittest.main()
