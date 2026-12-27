"""The job wrapper holds a crash that comes back on every attempt, however far apart the attempts are (#1971).

Before this fix, queue/job_queue.py counted crashes by time only: 3 crashes within CRASHLOOP_WINDOW_S (1800 s)
held the job (78, crash_loop). An attempt of the main run is the requeue, the restore and up to one commit
interval of training, so a crash that came back on every attempt, each more than 15 minutes long, was requeued
without end. crash_loop() now also holds after CRASHLOOP_N crashes in a row (consecutive attempts of one Slurm
job, SLURM_RESTART_COUNT one higher each time) while latest.json points at the same commit (step and path).

The tests call the real crash_loop() and run() with the store in a temporary folder. run() starts a fake trainer
that exits 1 and writes no exit note, as an uncaught error does. Only names inside job_queue are replaced: the
trainer process (subprocess.Popen), the wrapper's clock (time.time), the signal handlers (Windows has no SIGUSR1)
and the Slurm commands (scontrol). Team 1's test in #1932 (test_queue_slow_crash_loop.py) runs the same case
through the wrapper as a process, with a fake srun.

    cd teams/07-infrastructure/support/tests && python -m pytest test_queue_crash_loop_no_commit.py -q
"""
import json
import os
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
TEAM = os.path.join(HERE, "..", "..")
sys.path[:0] = [TEAM, os.path.join(TEAM, "queue")]
import job_queue  # noqa: E402
from common.reasons import CAUSES, RAW_EXIT  # noqa: E402

RUN_ID, JOB_ID = "crash-no-commit", "7"
SLOW_S, FAST_S = 960, 60      # seconds between attempts: 16 minutes (3 never fit in 1800 s) and 1 minute


class FakeTrainer:
    """What run() starts: exits with `code` at once and writes no exit note."""
    code = 1

    def __init__(self, cmd, env=None):     # run() passes env= since #2080 (the heartbeat file)
        self.cmd = cmd

    def wait(self, timeout=None):          # run() waits in ticks since #2080; an exit is ready at once
        return self.code

    def poll(self):
        return self.code

    def send_signal(self, _signum):
        pass


class Job:
    """One run's store and one Slurm job's attempts, on a clock that the test moves."""

    def __init__(self, tmp_path, monkeypatch):
        self.tmp, self.mp = tmp_path, monkeypatch
        self.store = tmp_path / "store"
        self.run_dir = self.store / RUN_ID
        self.run_dir.mkdir(parents=True)
        self.now = 1_700_000_000.0
        for key in [k for k in os.environ if k.startswith(("SLURM_", "CRASHLOOP_"))]:
            monkeypatch.delenv(key)
        monkeypatch.setenv("RUN_ID", RUN_ID)
        monkeypatch.setenv("V5_REMOTE_ROOT", str(self.store))
        monkeypatch.setenv("V5_EVENTS_DIR", str(tmp_path / "events"))
        monkeypatch.setenv("V5_RUNS_DIR", str(tmp_path / "runs"))
        monkeypatch.setattr(job_queue, "CRASHLOOP_N", 3)
        monkeypatch.setattr(job_queue, "CRASHLOOP_WINDOW_S", 1800.0)
        monkeypatch.setattr(job_queue, "time", SimpleNamespace(time=lambda: self.now, sleep=time.sleep,
                                                               monotonic=time.monotonic))
        monkeypatch.setattr(job_queue, "subprocess", SimpleNamespace(Popen=FakeTrainer, run=subprocess.run,
                                                                     TimeoutExpired=subprocess.TimeoutExpired))
        monkeypatch.setattr(job_queue, "signal", SimpleNamespace(signal=lambda *a: None, SIGTERM=signal.SIGTERM,
                                                                 SIGUSR1=getattr(signal, "SIGUSR1", 10),
                                                                 Signals=signal.Signals))
        monkeypatch.setattr(job_queue, "_slurm", lambda cmd, timeout=30: None)

    def commit(self, step, epoch=1, branch="main"):
        """What a commit leaves for the wrapper to read: the MANIFEST, latest.json and the commit line."""
        rel = f"{branch}/step_{step:08d}"
        (self.run_dir / rel).mkdir(parents=True, exist_ok=True)
        (self.run_dir / rel / "MANIFEST.json").write_text(json.dumps({"step": step}))
        (self.run_dir / "latest.json").write_text(json.dumps({"step": step, "branch": branch, "path": rel,
                                                              "epoch": epoch}))
        with open(self.run_dir / "commits.jsonl", "a") as f:
            f.write(json.dumps({"step": step, "branch": branch, "path": rel, "reason": "interval",
                                "epoch": epoch}) + "\n")

    def claim(self, epoch):
        """A new attempt's fencing claim: latest.json gets a higher epoch, the same commit."""
        ptr = json.loads((self.run_dir / "latest.json").read_text())
        (self.run_dir / "latest.json").write_text(json.dumps(dict(ptr, epoch=epoch)))

    def _attempt(self, restart, gap_s, job_id):
        self.now += gap_s
        if job_id is None:
            self.mp.delenv("SLURM_JOB_ID", raising=False)
        else:
            self.mp.setenv("SLURM_JOB_ID", job_id)
        self.mp.setenv("SLURM_RESTART_COUNT", str(restart))

    def crash(self, restart, gap_s=SLOW_S, job_id=JOB_ID):
        """One crash as the wrapper counts it: (is_loop, crashes, why)."""
        self._attempt(restart, gap_s, job_id)
        return job_queue.crash_loop(f"{self.store}/{RUN_ID}")

    def run(self, restart, gap_s=SLOW_S, job_id=JOB_ID, code=1):
        """One attempt through the wrapper's run(): its exit code (0, 75 or 78)."""
        self._attempt(restart, gap_s, job_id)
        self.mp.setattr(FakeTrainer, "code", code)
        return job_queue.run(["--ntasks-per-node=1"], ["--run-id", RUN_ID])

    def ledger(self):
        return json.loads((self.run_dir / "crashes.json").read_text())

    def events(self, name):
        return [json.loads(line) for p in sorted((self.tmp / "events").glob("*.jsonl"))
                for line in p.read_text().splitlines() if line.strip() and json.loads(line)["event"] == name]


@pytest.fixture
def job(tmp_path, monkeypatch):
    return Job(tmp_path, monkeypatch)


# ------------------------------------------------------------------ the wrapper as the main run uses it
def test_slow_crashes_with_no_new_commit_hold_the_job(job):
    """The case of #1971: 3 crashes 16 minutes apart, latest.json at step 600 throughout."""
    job.commit(600)
    assert [job.run(r) for r in range(3)] == [75, 75, 78]
    held, = job.events("job.held")
    assert held["cause"] == "crash_loop" and held["cause"] in CAUSES
    ended = job.events("job.ended")
    assert [e["cause"] for e in ended] == ["crash", "crash", "crash_loop"]
    assert [e["trainer_exit"] for e in ended] == [1, 1, 1]
    assert [r.get("held", False) for r in job.ledger()] == [False, False, True]


def test_the_hold_says_which_rule_held_it(job, capsys):
    job.commit(600)
    for r in range(3):
        job.run(r)
    banner = capsys.readouterr().err
    assert "Detail        : 3 crashes in a row with no new commit (latest.json at step 600); last trainer exit 1" \
        in banner
    assert "crash 1 of 3 in 1800 s, 1 of 3 in a row with no new commit (latest.json at step 600)" in banner


def test_control_fast_crashes_are_held_by_the_time_rule(job, capsys):
    job.commit(600)
    assert [job.run(r, gap_s=FAST_S) for r in range(3)] == [75, 75, 78]
    assert [e["cause"] for e in job.events("job.held")] == ["crash_loop"]
    assert "Detail        : 3 crashes in 1800 s; last trainer exit 1" in capsys.readouterr().err


def test_control_a_new_commit_before_each_attempt_is_progress(job):
    for r, step in enumerate((600, 1200, 1800, 2400, 3000)):
        job.commit(step)
        assert job.run(r) == 75
    assert job.events("job.held") == []


# ------------------------------------------------------------------ what counts as "in a row"
def test_a_claim_is_not_a_new_commit(job):
    """Each attempt writes a fencing claim (a higher epoch, the same step and path): that is no progress."""
    job.commit(600)
    got = []
    for r in range(3):
        job.claim(epoch=r + 2)
        got.append(job.crash(r)[0])
    assert got == [False, False, True]


def test_nothing_committed_yet_counts_too(job):
    got = [job.crash(r) for r in range(3)]
    assert [g[0] for g in got] == [False, False, True]
    assert got[2][2] == "3 crashes in a row with no new commit (nothing committed yet)"


def test_another_exit_between_two_crashes_starts_the_count_again(job):
    """Restart 2 ended some other way (a save and stop, a hang): only consecutive attempts are in a row."""
    job.commit(600)
    assert [job.crash(r)[0] for r in (0, 1, 3, 4)] == [False, False, False, False]
    assert job.crash(5)[0] is True


def test_a_new_job_starts_the_count_again(job):
    job.commit(600)
    assert [job.crash(0)[0], job.crash(1)[0]] == [False, False]
    assert job.crash(0, job_id="8")[0] is False          # a new sbatch of the same run
    assert [job.crash(1, job_id="8")[0], job.crash(2, job_id="8")[0]] == [False, True]


def test_a_release_after_the_hold_gets_fresh_attempts(job):
    job.commit(600)
    assert [job.crash(r)[0] for r in range(3)] == [False, False, True]
    # scontrol release: the same job, the next restart count, still at step 600
    assert [job.crash(r)[0] for r in range(3, 6)] == [False, False, True]


def test_without_slurm_only_the_time_rule_counts(job):
    job.commit(600)
    got = [job.crash(0, job_id=None) for _ in range(4)]
    assert [g[0] for g in got] == [False] * 4
    assert got[-1][2] == "crash 2 of 3 in 1800 s"


def test_an_unreadable_latest_json_does_not_hold_and_does_not_stop_the_time_rule(job):
    job.commit(600)
    assert job.crash(0)[0] is False
    (job.run_dir / "latest.json").write_text("{not json")
    assert job.crash(1)[0] is False
    assert job.crash(2)[0] is False                     # the unknown commit broke the run of crashes
    assert job.crash(3, gap_s=FAST_S)[0] is True         # restarts 1, 2 and 3 fall within 1800 s


def test_a_ledger_from_before_this_fix_is_read(job):
    """crashes.json written by the old wrapper has no commit field: those crashes do not count as in a row."""
    job.commit(600)
    old = [{"time": job.now - SLOW_S, "job_id": JOB_ID, "restart": 0, "node": "gpu-1"},
           {"time": job.now, "job_id": JOB_ID, "restart": 1, "node": "gpu-2"}]
    (job.run_dir / "crashes.json").write_text(json.dumps(old))
    assert job.crash(2)[0:2] == (False, 2)               # the window still counts the old crash 960 s ago
    assert [job.crash(r)[0] for r in (3, 4)] == [False, True]


def test_the_ledger_stays_small(job):
    """The window keeps the last 30 minutes; "in a row" needs only the last CRASHLOOP_N crashes."""
    for r in range(20):
        job.commit(600 * (r + 1))
        job.crash(r)
    assert len(job.ledger()) == 3
    assert [row["restart"] for row in job.ledger()] == [17, 18, 19]


# ------------------------------------------------------------------ the words
def test_exit_2_is_explained():
    """argparse's refusal (e.g. "Use a fresh output directory") exits 2; the banner names it."""
    assert 2 in RAW_EXIT and "command line" in RAW_EXIT[2]
    x = job_queue.explain(78, "crash_loop", 2, {}, 0)
    assert "(trainer exit 2: the trainer refused its command line" in x["title"]


def test_crash_loop_says_both_rules():
    meaning = CAUSES["crash_loop"]["meaning"]
    assert "3 times within 30 minutes" in meaning and "3 times in a row with no new checkpoint" in meaning
