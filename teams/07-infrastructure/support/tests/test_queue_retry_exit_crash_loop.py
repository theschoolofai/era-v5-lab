"""The job wrapper counts a failure that the trainer exits 75 for as a crash (Team 1's finding on #1975).

The trainer exits 75 with an exit note for a planned stop (cause saved_and_stopped), for a hang (hang_watchdog) and
for failures it catches: cause crash (step 0 or the final checkpoint did not commit, or a stop signal whose save
failed), checkpoint (a save did not commit) and disk_reserve (the disk reserve is reached). queue/job_queue.py sent
every 75 to its first branch, which counts only hangs, so crash_loop() never saw these failures, and one that came
back on every attempt was requeued without end. Now a 75 that is not a planned stop or a hang counts as a crash, as
an error exit does, under both of crash_loop()'s rules.

The attempts run through the real run(), with test_queue_crash_loop_no_commit.py's Job: only the trainer process,
the clock, the signal handlers and the Slurm commands are replaced. The fake trainer here also writes the exit note.

    cd teams/07-infrastructure/support/tests && python -m pytest test_queue_retry_exit_crash_loop.py -q
"""
import pytest

from test_queue_crash_loop_no_commit import FAST_S, FakeTrainer, Job, job_queue  # noqa: I100 (puts Team 7 on the path)
from common.reasons import write_exit_note  # noqa: E402

FAILURES = ("crash", "checkpoint", "disk_reserve")


class NoteTrainer(FakeTrainer):
    """What run() starts: writes this attempt's exit note (none when `cause` is empty), then exits with `code`."""
    cause = "crash"

    def __init__(self, cmd, env=None):   # run() passes the heartbeat file in env= since #2080
        super().__init__(cmd)

    def wait(self, timeout=None):   # and waits with a timeout (#2080); this fake has already exited
        if self.cause:
            write_exit_note(self.code, self.cause, None, f"fake trainer: {self.cause}")
        return self.code


@pytest.fixture
def job(tmp_path, monkeypatch):
    j = Job(tmp_path, monkeypatch)
    monkeypatch.setattr(job_queue.subprocess, "Popen", NoteTrainer)
    return j


def attempts(job, monkeypatch, plan, gap_s=None):
    """Run (code, cause) attempts of one Slurm job in turn; their wrapper exit codes."""
    codes = []
    for restart, (code, cause) in enumerate(plan):
        monkeypatch.setattr(NoteTrainer, "cause", cause)
        codes.append(job.run(restart, code=code) if gap_s is None else job.run(restart, gap_s=gap_s, code=code))
    return codes


def causes(job, event):
    return [e["cause"] for e in job.events(event)]


@pytest.mark.parametrize("cause", FAILURES)
def test_a_failure_on_every_slow_attempt_with_no_new_commit_is_held(job, monkeypatch, cause):
    """Team 1's case B: latest.json stays at step 600, the attempts are 16 minutes apart (never 3 in 30 minutes)."""
    job.commit(600)
    assert attempts(job, monkeypatch, [(75, cause)] * 3) == [75, 75, 78]
    assert causes(job, "job.ended") == [cause, cause, "crash_loop"]
    assert causes(job, "job.held") == ["crash_loop"]
    assert len(job.ledger()) == 3


@pytest.mark.parametrize("cause", FAILURES)
def test_a_failure_with_nothing_committed_yet_is_held(job, monkeypatch, cause):
    """Team 1's case A: step 0 never commits."""
    assert attempts(job, monkeypatch, [(75, cause)] * 3) == [75, 75, 78]
    assert causes(job, "job.held") == ["crash_loop"]


def test_fast_failures_are_held_by_the_time_rule(job, monkeypatch):
    """A new commit before each attempt is progress, but 3 failures within 30 minutes still hold the job."""
    codes = []
    for restart, step in enumerate((600, 1200, 1800)):
        job.commit(step)
        monkeypatch.setattr(NoteTrainer, "cause", "crash")
        codes.append(job.run(restart, gap_s=FAST_S, code=75))
    assert codes == [75, 75, 78]


def test_the_hold_names_the_last_cause(job, monkeypatch, capsys):
    job.commit(600)
    attempts(job, monkeypatch, [(75, "disk_reserve")] * 3)
    assert ("3 crashes in a row with no new commit (latest.json at step 600); last trainer exit 75 (disk_reserve)"
            in "".join(capsys.readouterr()))


def test_an_error_exit_and_a_retry_failure_count_together(job, monkeypatch):
    job.commit(600)
    assert attempts(job, monkeypatch, [(1, ""), (75, "crash"), (1, "")]) == [75, 75, 78]


def test_a_planned_stop_is_not_a_crash(job, monkeypatch):
    job.commit(600)
    assert attempts(job, monkeypatch, [(75, "saved_and_stopped")] * 4) == [75] * 4
    assert causes(job, "job.ended") == ["saved_and_stopped"] * 4
    assert not (job.run_dir / "crashes.json").exists()


def test_a_75_with_no_exit_note_is_a_planned_stop_as_before(job, monkeypatch):
    job.commit(600)
    assert attempts(job, monkeypatch, [(75, "")] * 4) == [75] * 4
    assert not (job.run_dir / "crashes.json").exists()


def test_a_planned_stop_between_two_failures_starts_the_count_again(job, monkeypatch):
    job.commit(600)
    plan = [(75, "crash"), (75, "crash"), (75, "saved_and_stopped"), (75, "crash"), (75, "crash")]
    assert attempts(job, monkeypatch, plan) == [75] * 5


@pytest.mark.parametrize("cause", ("hang_watchdog", "heartbeat_stale"))
def test_a_hang_is_not_counted_as_a_crash(job, monkeypatch, cause):
    """A hang keeps its own count (hang_loop(), test_queue_hang_loop_hold.py): crashes.json is not touched."""
    job.commit(600)
    attempts(job, monkeypatch, [(75, cause)] * 2)
    assert causes(job, "job.ended") == [cause] * 2
    assert not (job.run_dir / "crashes.json").exists()
