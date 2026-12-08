"""second_pack_cleanup.sh: cleanup is decided by a lease and a state record, never by folder order (V2-PK-008). Run under set -euo pipefail."""
import os
import pathlib
import subprocess
import time

HERE = pathlib.Path(__file__).resolve().parents[1]
NOW = int(time.time())
OLD = NOW - 10 * 86400
DAY = 86400


def mk(runs, name, state=None, epoch=None, running=False, lease=None, kb=1):
    d = runs / name
    (d / "work").mkdir(parents=True)
    (d / "work" / "raw.bin").write_bytes(b"x" * 1024 * kb)
    (d / "queue.jsonl.all").write_text("q")
    if state:
        (d / "STATE").write_text(f"{state} {epoch if epoch is not None else NOW} 3\n")
    if running:
        (d / "RUNNING").write_text("legacy marker")
    if lease:
        (d / "LEASE").write_text(lease)
    return d


def sh(body, **env):
    script = f'set -euo pipefail; log() {{ echo "$*"; }}; source {HERE}/second_pack_cleanup.sh; {body}'
    return subprocess.run(["bash", "-c", script], env=dict(os.environ, **{k: str(v) for k, v in env.items()}), capture_output=True, text=True)


def fail_run(runs, name, rc=3, **env):
    d = runs / name
    return sh(f'cleanup_run {rc} "{d}/work" "{d}/queue.jsonl.all" "{d}"', **env)


def has_work(runs, name):
    return (runs / name / "work" / "raw.bin").exists()


def test_the_reviewer_repro_an_older_run_with_a_running_marker_is_kept(tmp_path):
    runs = tmp_path / "runs"
    mk(runs, "older_still_running", running=True)
    mk(runs, "current_failed")
    r = fail_run(runs, "current_failed", KEEP_FAILED_RUNS=1, RETENTION_SECS=0)
    assert r.returncode == 0, r.stderr
    assert has_work(runs, "older_still_running") and (runs / "older_still_running" / "RUNNING").exists()
    assert has_work(runs, "current_failed")


def test_active_unknown_failed_and_successful_siblings_are_told_apart(tmp_path):
    runs = tmp_path / "runs"
    import subprocess as sp
    live = sp.Popen(["sleep", "30"])
    try:
        mk(runs, "active", lease=f"{live.pid} {os.uname().nodename} {NOW}\n")
        mk(runs, "other_host", lease=f"1 some-other-host {NOW}\n")
        mk(runs, "unreadable_lease", lease="")
        mk(runs, "unknown")                                   # no STATE, no lease
        mk(runs, "done_run", state="done", epoch=OLD)
        mk(runs, "young_failed", state="failed", epoch=NOW - 60)
        mk(runs, "old_failed_a", state="failed", epoch=OLD)
        mk(runs, "old_failed_b", state="failed", epoch=OLD + 100)
        mk(runs, "current")
        r = fail_run(runs, "current", KEEP_FAILED_RUNS=1, RETENTION_SECS=DAY)
        assert r.returncode == 0, r.stderr
        for kept in ("active", "other_host", "unreadable_lease", "unknown", "done_run", "young_failed", "current"):
            assert has_work(runs, kept), kept
        for gone in ("old_failed_a", "old_failed_b"):
            assert not (runs / gone / "work").exists(), gone
            assert (runs / gone / "STATE").exists()           # the folder and its record stay; only the inputs go
    finally:
        live.kill()


def test_a_dead_pid_on_this_host_is_not_a_live_lease(tmp_path):
    runs = tmp_path / "runs"
    mk(runs, "crashed", state="failed", epoch=OLD, lease=f"999999 {os.uname().nodename} {OLD}\n")
    mk(runs, "current")
    fail_run(runs, "current", KEEP_FAILED_RUNS=0, RETENTION_SECS=DAY)
    assert not (runs / "crashed" / "work").exists()


def test_the_count_budget_keeps_the_newest_failed_runs_and_the_current_one(tmp_path):
    runs = tmp_path / "runs"
    for i, n in enumerate(("f1", "f2", "f3")):
        mk(runs, n, state="failed", epoch=OLD + i)
    mk(runs, "cur")
    fail_run(runs, "cur", KEEP_FAILED_RUNS=2, RETENTION_SECS=DAY)
    assert has_work(runs, "cur") and has_work(runs, "f3") and not (runs / "f2" / "work").exists() and not (runs / "f1" / "work").exists()


def test_the_byte_ceiling_removes_expired_runs_oldest_first_but_never_a_young_one(tmp_path):
    runs = tmp_path / "runs"
    mk(runs, "old1", state="failed", epoch=OLD, kb=100)
    mk(runs, "old2", state="failed", epoch=OLD + 10, kb=100)
    mk(runs, "young", state="failed", epoch=NOW - 5, kb=100)
    mk(runs, "cur", kb=100)
    r = fail_run(runs, "cur", KEEP_FAILED_RUNS=10, RETENTION_SECS=DAY, MAX_FAILED_KB=150)
    assert not (runs / "old1" / "work").exists() and not (runs / "old2" / "work").exists()
    assert has_work(runs, "young") and has_work(runs, "cur")
    assert "WARNING" in r.stdout and "over the ceiling" in r.stdout          # young + current still exceed it: said, not deleted


def test_a_run_that_starts_between_the_check_and_the_delete_is_fenced(tmp_path):
    runs = tmp_path / "runs"
    victim = mk(runs, "victim", state="failed", epoch=OLD)
    mk(runs, "cur")
    # the hook takes a lease for the victim after the pruner holds the lock, as a restarting run would
    sleeper = f'CLEANUP_TEST_HOOK_AFTER_LOCK=\'printf "%s %s 1\\n" $$ "$(hostname)" > "$1/LEASE" #\''
    r = sh(f'export {sleeper}; cleanup_run 3 "{runs}/cur/work" "{runs}/cur/queue.jsonl.all" "{runs}/cur"', KEEP_FAILED_RUNS=0, RETENTION_SECS=DAY)
    assert r.returncode == 0, r.stderr
    assert has_work(runs, "victim") and "became active" in r.stdout
    assert not (victim / ".prune.lock").exists()


def test_a_run_cannot_take_a_lease_while_the_folder_is_being_pruned(tmp_path):
    d = tmp_path / "runs" / "r"
    (d / ".prune.lock").mkdir(parents=True)
    r = sh(f'acquire_run_lease "{d}"; echo rc=$?', )
    assert r.returncode != 0 or "refused" in r.stdout
    assert not (d / "LEASE").exists()


def test_a_lease_makes_the_run_active_and_a_finished_run_loses_it(tmp_path):
    d = tmp_path / "runs" / "r"
    r = sh(f'acquire_run_lease "{d}" $$; lease_live "{d}" && echo live; mkdir -p "{d}/work"; cleanup_run 0 "{d}/work" "{d}/q" "{d}"; lease_live "{d}" || echo gone')
    assert "live" in r.stdout and "gone" in r.stdout and (d / "STATE").read_text().startswith("done ")


def test_a_successful_run_cleans_only_itself(tmp_path):
    runs = tmp_path / "runs"
    mk(runs, "ok")
    mk(runs, "old_failed", state="failed", epoch=OLD)
    r = sh(f'cleanup_run 0 "{runs}/ok/work" "{runs}/ok/queue.jsonl.all" "{runs}/ok"', KEEP_FAILED_RUNS=0)
    assert r.returncode == 0 and not (runs / "ok" / "work").exists() and has_work(runs, "old_failed")


def test_a_run_is_refused_when_the_free_space_minus_the_reserve_cannot_hold_it(tmp_path):
    r = sh(f'require_headroom "{tmp_path}" 1000; echo rc=$?', RESERVE_KB=10**12)
    assert "refused" in r.stdout
    assert sh(f'require_headroom "{tmp_path}" 1000', RESERVE_KB=0).returncode == 0
