"""Under Slurm, a step that hangs on every attempt must not be requeued without end: the wrapper's hang hold (#1924).

The main run starts the trainer through queue/job_queue.py run (slurm/mainrun.sbatch:210). When the step watchdog
ends a hang, the trainer writes an exit note with cause hang_watchdog and exits 75 (week2/watchdog.py). The wrapper
passes a 75 on as a retry and Slurm requeues the job (RequeueExit=75). crash_loop counts only crashes (an exit code
other than 0, 75 and 78), and #1107 added the hang hold to ckpt/supervisor.py only, which the main run does not use.

One way to reach it: the step watchdog (--watchdog-s 600, mainrun.sbatch:213) also covers the initial evaluation and
the step-0 save, which waits for the upload, the check and the commit (train_week2.py:1237-1305). If they take more
than 600 s at full size, every attempt of the fresh run ends the same way with nothing committed.

The fix gives the wrapper the supervisor's rule: HANGLOOP_N hang exits in a row of one job, while latest.json stays
at the same step, hold the job (78, cause hang_loop). A new commit, a new job id, any other exit or the hold itself
starts the count again. The count is hangs.json in the run's folder of the shared store, next to crashes.json.

HangLoopHoldTests is adapted from Team 1's test_queue_hang_loop.py (#1924, #1932), without its expectedFailure: it
runs the real wrapper three times as one requeued job (SLURM_JOB_ID 7, SLURM_RESTART_COUNT 0, 1 and 2), with a fake
srun that writes the trainer's hang_watchdog note and exits 75. The fake srun is a script, so these two tests need a POSIX system. The tests after
it call the wrapper's decision (job_queue.outcome) directly and run everywhere.

  cd teams/07-infrastructure/support/tests && python -m pytest test_queue_hang_hold.py -q
"""

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import pytest

TEAM7 = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(TEAM7), str(TEAM7 / "queue")]
import job_queue  # noqa: E402
from common.reasons import CAUSES, EXIT_CODES  # noqa: E402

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


@unittest.skipUnless(os.name == "posix", "the fake srun is a script with a #! line")
class HangLoopHoldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.codes, cls.ended, cls.held = requeued_job()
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

    def test_control_hangs_with_a_new_commit_between_them_are_requeued(self):
        codes, ended, held = self.control
        self.assertEqual(codes, [75, 75, 75])
        self.assertEqual([e.get("cause") for e in ended], ["hang_watchdog"] * ATTEMPTS)
        self.assertEqual(held, [])


# ---------------------------------------------------------------- the decision itself, on every system

HANG = {"code": 75, "cause": "hang_watchdog", "step": 0, "detail": "No optimizer step completed for 600.00s"}


@pytest.fixture
def job(tmp_path, monkeypatch):
    """One job of the run: its folder in a local store, job id 7, and an events folder to read."""
    monkeypatch.setenv("SLURM_JOB_ID", JOB_ID)
    monkeypatch.setenv("V5_EVENTS_DIR", str(tmp_path / "ev"))
    monkeypatch.setattr(job_queue, "HANGLOOP_N", 3)
    return tmp_path / "store"


def answers(run_url, exits):
    """The wrapper's (exit, cause) for each (trainer exit, exit note) in turn."""
    return [job_queue.outcome(rc, dict(note), str(run_url))[:2] for rc, note in exits]


def test_three_hangs_with_nothing_committed_hold_the_job(job):
    got = [job_queue.outcome(75, dict(HANG), str(job / RUN_ID)) for _ in range(3)]
    assert [g[:2] for g in got] == [(75, "hang_watchdog"), (75, "hang_watchdog"), (78, "hang_loop")]
    note = got[-1][2]
    assert "3 hang exits in a row" in note["detail"] and "nothing committed yet" in note["detail"]
    assert "No optimizer step completed" in note["detail"]
    # a person released the job: it gets HANGLOOP_N tries again, as under the supervisor
    assert answers(job / RUN_ID, [(75, HANG)] * 3) == [(75, "hang_watchdog")] * 2 + [(78, "hang_loop")]


def test_the_hold_says_which_step_did_not_move(job):
    commit(job, 1200)
    *_, (out, cause, note) = [job_queue.outcome(75, dict(HANG), str(job / RUN_ID)) for _ in range(3)]
    assert (out, cause) == (78, "hang_loop")
    assert "latest.json at step 1200" in note["detail"]


def test_a_new_commit_between_hangs_keeps_requeueing(job):
    got = []
    for step in (600, 1200, 1800, 2400):
        commit(job, step)
        got += answers(job / RUN_ID, [(75, HANG)])
    assert got == [(75, "hang_watchdog")] * 4


def test_a_commit_without_its_manifest_is_not_progress(job):
    answers(job / RUN_ID, [(75, HANG)] * 2)
    run = job / RUN_ID
    (run / "latest.json").write_text(json.dumps({"step": 600, "path": "main/step_00000600", "epoch": 1}))
    assert answers(run, [(75, HANG)]) == [(78, "hang_loop")]


@pytest.mark.parametrize("other", [(1, {}), (75, {}), (75, {"code": 75, "cause": "saved_and_stopped"}),
                                   (-9, {})], ids=["crash", "75 without a note", "saved and stopped", "killed"])
def test_any_other_exit_starts_the_count_again(job, other):
    got = answers(job / RUN_ID, [(75, HANG), (75, HANG), other, (75, HANG), (75, HANG), (75, HANG)])
    assert [out for out, _ in got] == [75, 75, 75, 75, 75, 78]
    assert got[2][1] != "hang_loop"


def test_a_new_job_starts_the_count_again(job, monkeypatch):
    assert answers(job / RUN_ID, [(75, HANG)] * 2) == [(75, "hang_watchdog")] * 2
    monkeypatch.setenv("SLURM_JOB_ID", "8")          # a person resubmitted the run: a new job, its own tries
    assert answers(job / RUN_ID, [(75, HANG)] * 3) == [(75, "hang_watchdog")] * 2 + [(78, "hang_loop")]


def test_the_count_survives_a_move_to_another_node(job, monkeypatch):
    got = []
    for node in ("gpu-1", "gpu-2", "gpu-3"):          # each requeue lands on another node
        monkeypatch.setattr(job_queue, "node_name", lambda n=node: n)
        got += answers(job / RUN_ID, [(75, HANG)])
    assert got[-1] == (78, "hang_loop")
    assert not list(job.rglob("*.jsonl"))            # one object rewritten whole: no append (S3 has none)


def test_a_heartbeat_kill_counts_as_a_hang(job):
    beat = {"code": 75, "cause": "heartbeat_stale", "step": 0, "detail": "heartbeat 900 s old"}
    assert answers(job / RUN_ID, [(75, HANG), (75, beat), (75, HANG)])[-1] == (78, "hang_loop")


def test_crashes_and_holds_are_unchanged(job, monkeypatch):
    monkeypatch.setattr(job_queue, "CRASHLOOP_WINDOW_S", 60)
    assert answers(job / RUN_ID, [(0, {}), (78, {}), (78, {"code": 78, "cause": "nonfinite"})]) == [
        (0, "done"), (78, "unknown_fatal"), (78, "nonfinite")]
    assert answers(job / RUN_ID, [(1, {})] * 3) == [(75, "crash"), (75, "crash"), (78, "crash_loop")]


def test_hang_ledger_down_retries_and_says_so(job, monkeypatch):
    monkeypatch.setattr(job_queue, "open_store", lambda url: (_ for _ in ()).throw(OSError("S3 unreachable")))
    assert answers("s3://nowhere/run", [(75, HANG)] * 3) == [(75, "hang_watchdog")] * 3
    events = "".join(p.read_text() for p in (job.parent / "ev").glob("*.jsonl"))
    assert "hang_ledger_unavailable" in events


def test_the_hold_is_explained_to_people():
    for cause in ("hang_loop", "hang_ledger_unavailable"):
        assert cause in CAUSES
    x = job_queue.explain(78, "hang_loop", 75, {"step": 0, "detail": "3 hang exits in a row"}, 2)
    assert x["title"].startswith(f"V5 {EXIT_CODES[78]['title']} (78): hang loop: held")
    assert "--watchdog-s" in x["you_do"] and x["alert"] == "Q-02"
