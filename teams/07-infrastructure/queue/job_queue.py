"""The job queue, from the training job's side (ADR 0002). Slurm schedules; this file decides what each outcome
means and what happens next.

In simple words: Slurm only understands "run again" (requeue) or "wait for a person" (hold). This file turns
everything that can happen to a training job into one of three answers, says why in plain words, and takes a
sick or disappearing node out of the queue so its job moves to a healthy one:

    0  finished
    75 run me again          Slurm requeues (RequeueExit=75); the job restarts from its last checkpoint
    78 stop and call a person Slurm holds (RequeueExitHold=78); retrying would only burn GPU hours

A crash we do not understand (exit 1, killed, segfault) is retried, because most crashes at scale are one-off
hardware or network faults. If it crashes 3 times in 30 minutes, it is not one-off: we hold the job. A step that
hangs (the step watchdog's exit 75) is retried too, but 3 hangs in a row with no new commit hold the job (#1924).

Commands:
    job_queue.py run -- <srun args> -- <trainer args>   the job wrapper; every sbatch script calls it
    job_queue.py start-mode --remote-root R --run-id I  fresh | resume | claimed_only for the next attempt
    job_queue.py claim-owner --remote-root R --run-id I [--current-job J]
                                                        has the job that claimed this run ended? (sacct; exit 0 = yes)
    job_queue.py hold-event --reason TEXT               record job.held when a startup check holds the job (sbatch)
    job_queue.py approval --kind change|rollback --record F --remote-root R --run-id I [--current-job J]
                                                        check a reviewed record before mainrun.sbatch uses it (#1943)
    job_queue.py spot-watch                             per node: cloud's 2-minute spot warning -> drain + save
    job_queue.py drain <reason> [--node N]              take a node out; its jobs save and move
    job_queue.py status                                 jobs and drained nodes, explained in plain words
    job_queue.py keep-spare                             controller, every minute: name the hot spare, boot one if none

Where it reports: the Slurm job comment (`squeue -o "%.10i %.12T %.20r %k"`), a banner at the end of the job log,
and the job.* / node.* events. The words come from common/reasons.py.

Not called `queue.py` on purpose: that name would hide Python's own `queue` module, which boto3 and threads use.
"""
import argparse
import json
import os
import re
import signal
import socket
import stat
import shutil
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from ckpt.candidates import pick_candidates  # noqa: E402  (no torch: the wrapper stays light)
from ckpt.store import open_store, read_commit_log  # noqa: E402
from common.events import emit  # noqa: E402
from common.reasons import (DRAIN, EXIT_CODES, EXIT_DONE, EXIT_FATAL, EXIT_RETRY, RAW_EXIT, SLURM,  # noqa: E402
                            lookup, read_exit_notes)
from common import approval  # noqa: E402

# The trainer the wrapper starts. On Cloud nodes: Team 05's real trainer. Default: the test trainer in the support kit.
TRAIN_SCRIPT = os.environ.get("V5_TRAIN_SCRIPT",
                              os.path.join(HERE, "..", "support", "simulation", "trainer", "train.py"))
CRASHLOOP_N = int(os.environ.get("CRASHLOOP_N", "3"))
CRASHLOOP_WINDOW_S = float(os.environ.get("CRASHLOOP_WINDOW_S", "1800"))


def _positive_int_env(name: str, default: int) -> int:
    """A count from the environment. A value that is not a whole number gives the default, so a typo cannot stop
    every job at import; below 1 counts as 1 (hold on the first)."""
    try:
        return max(1, int(os.environ.get(name, default)))
    except ValueError:
        return default


# Hang hold (#1924), the same rule and setting as ckpt/supervisor.py (#1107): HANGLOOP_N hang exits in a row while
# latest.json stays at the same commit -> 78.
HANGLOOP_N = _positive_int_env("HANGLOOP_N", 3)
HANG_CAUSES = frozenset({"hang_watchdog", "heartbeat_stale"})
LEDGER_TIMEOUT_S = 60.0     # the S3 client retries for minutes on a store that does not answer; the wrapper must exit


# ============================================================================ Slurm actions on a node
def _slurm(cmd, timeout=30):
    if not shutil.which(cmd[0]):
        return None
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return None


def node_name() -> str:
    return os.environ.get("SLURMD_NODENAME") or socket.gethostname()


def drain(reason: str, node: str = None) -> bool:
    """"Drain" = no new jobs on this node. `sinfo -R` then shows v5:<reason>."""
    node = node or node_name()
    p = _slurm(["scontrol", "update", f"nodename={node}", "state=drain", f"reason=v5:{reason}"[:250]])
    ok = p is not None and p.returncode == 0
    emit("node.drained", node=node, reason=reason, ok=ok)
    return ok


def jobs_on(node: str = None) -> list:
    p = _slurm(["squeue", "-h", "-w", node or node_name(), "-t", "RUNNING", "-o", "%A"])
    if p is None or p.returncode != 0:
        return []
    return [j for j in p.stdout.split() if j.strip()]


def ask_jobs_to_save_and_stop(node: str = None, why: str = "") -> list:
    """SIGUSR1 to every job on the node: they save, exit 75, and Slurm restarts them on a healthy node."""
    jobs = jobs_on(node)
    for j in jobs:
        _slurm(["scancel", "--signal=USR1", j])
        emit("job.signalled", node=node or node_name(), signalled_job=j, signal="USR1", why=why)
    return jobs


# ============================================================================ the hot spare
# In simple words: one GPU node must always be up and free for the main run, so a failure moves the run in
# seconds, not after a new instance boots (up to 15 min). Slurm's `SuspendExcNodes=gpu-[1-9]:1` count form is
# not clear on whether busy nodes count toward the 1, so we do not depend on it. Every minute, on the
# controller, this names the spare node explicitly (`SuspendExcNodes=<that node>`), and powers one up if no
# node is free. A spare may run preemptible team jobs (ADR 0002 §1): the main run preempts them.
OK_STATES = {"idle", "mix", "alloc", "comp"}       # powered up and usable; "~" off, "#" powering up, drain/down out


def keep_spare(partition: str = "gpu", want: int = 1) -> dict:
    p = _slurm(["sinfo", "-h", "-N", "-p", partition, "-o", "%N|%t"])
    if p is None or p.returncode != 0:
        return {"ok": False, "detail": "sinfo not available"}
    state = dict(line.split("|", 1) for line in p.stdout.split() if "|" in line)
    q = _slurm(["squeue", "-h", "-q", "mainrun", "-t", "RUNNING,COMPLETING", "-o", "%N"])
    main = set()
    for nl in (q.stdout.split() if q is not None and q.returncode == 0 else []):
        h = _slurm(["scontrol", "show", "hostnames", nl])
        main |= set(h.stdout.split()) if h is not None and h.returncode == 0 else {nl}
    free = sorted(n for n, s in state.items() if s in OK_STATES and n not in main)
    free.sort(key=lambda n: state[n] != "idle")            # prefer an idle node over one running team jobs
    booting = sorted(n for n, s in state.items() if s.endswith("#") and n not in main)
    spares = (free + booting)[:want]
    powered = []
    for n in sorted(n for n, s in state.items() if s == "idle~"):
        if len(spares) >= want:
            break
        _slurm(["scontrol", "update", f"nodename={n}", "state=power_up"])
        spares.append(n)
        powered.append(n)
    if spares:
        _slurm(["scontrol", "update", f"SuspendExcNodes={','.join(spares)}"])
    out = {"ok": len(spares) >= want, "spares": spares, "powered_up": powered, "main_run_nodes": sorted(main)}
    emit("node.spare", **out)
    return out


# ============================================================================ the job wrapper
def _latest_commit(st):
    """{"step", "path"} that latest.json points at ({"step": None, "path": None}: nothing there yet), or None if
    it cannot be read. A claim rewrites only the epoch, so it is not a new commit."""
    try:
        ptr = st.get_json("latest.json") if st.exists("latest.json") else {}
    except Exception:  # noqa: BLE001 - unknown, so this crash cannot extend a run of crashes with no new commit
        return None
    return {"step": ptr.get("step"), "path": ptr.get("path")} if isinstance(ptr, dict) else None


def _crashes_in_a_row(log: list, row: dict) -> int:
    """How many crashes, this one included, are consecutive attempts of one Slurm job at the same commit."""
    n, want = 1, row["restart"] - 1
    for r in reversed(log):
        if (row["job_id"] is None or row["commit"] is None or r.get("held") or r.get("job_id") != row["job_id"]
                or r.get("restart") != want or r.get("commit") != row["commit"]):
            break
        n, want = n + 1, want - 1
    return n


def crash_loop(run_url: str) -> tuple:
    """Record this crash in the run's folder of the shared store; return (is_loop, crashes, why).

    In simple words: a requeued job can start on any node, so the count cannot live on a node's disk (it
    would start from zero each time) or in an appended file (an object store cannot append). It is one small
    file, `crashes.json`, read and rewritten whole. Only one wrapper of a job runs at a time, so there is no race.
    If the store cannot be reached, the crash is retried as usual and an event says the cap is not counting.

    Two rules hold the job (78), and either is enough:
    - CRASHLOOP_N crashes within CRASHLOOP_WINDOW_S (3 in 30 minutes): `crashes` counts the crashes in the window.
    - CRASHLOOP_N crashes in a row while latest.json points at the same commit (#1971). A crash that comes back
      on every attempt, each attempt longer than 15 minutes (requeue, restore, up to one commit interval of
      training), never fits 3 crashes in 30 minutes. "In a row" means consecutive attempts of this Slurm job
      (SLURM_RESTART_COUNT one higher each time), so any other exit in between, or a new commit, starts the count
      again. Without SLURM_JOB_ID, or if latest.json cannot be read, only the time rule counts. A hold ends the
      run of crashes, so `scontrol release` gets CRASHLOOP_N fresh attempts under this rule. `crashes` is then
      the crashes in a row.
    `why` says which rule held the job, or how close each rule is."""
    now = time.time()
    try:
        st = open_store(run_url)
        log = st.get_json("crashes.json") if st.exists("crashes.json") else []
        row = {"time": now, "job_id": os.environ.get("SLURM_JOB_ID"),
               "restart": int(os.environ.get("SLURM_RESTART_COUNT", "0")), "node": node_name(),
               "commit": _latest_commit(st)}
        in_window = sum(1 for r in log if now - r["time"] <= CRASHLOOP_WINDOW_S) + 1
        in_a_row = _crashes_in_a_row(log, row)
        loop = in_window >= CRASHLOOP_N or in_a_row >= CRASHLOOP_N
        if loop:
            row["held"] = True
        log.append(row)
        # The window needs the crashes of the last CRASHLOOP_WINDOW_S; the rule "in a row" needs the last
        # CRASHLOOP_N, however old.
        last = len(log) - CRASHLOOP_N
        log = [r for i, r in enumerate(log) if i >= last or now - r["time"] <= CRASHLOOP_WINDOW_S]
        st.put_json("crashes.json", log)
    except Exception as e:  # noqa: BLE001 - a broken ledger must never turn a retry into a lost job
        emit("job.crash_ledger_unavailable", cause="crash_ledger_unavailable", detail=str(e)[:300],
             **{k: v for k, v in lookup("crash_ledger_unavailable").items() if k in ("title", "you_do", "severity")})
        return False, 0, ""
    step = row["commit"]["step"] if row["commit"] else None
    at = f"latest.json at step {step}" if step is not None else "nothing committed yet"
    if in_window >= CRASHLOOP_N:
        return True, in_window, f"{in_window} crashes in {int(CRASHLOOP_WINDOW_S)} s"
    if loop:
        return True, in_a_row, f"{in_a_row} crashes in a row with no new commit ({at})"
    why = f"crash {in_window} of {CRASHLOOP_N} in {int(CRASHLOOP_WINDOW_S)} s"
    if row["job_id"] is not None and row["commit"] is not None:
        why += f", {in_a_row} of {CRASHLOOP_N} in a row with no new commit ({at})"
    return False, in_window, why


def _within(seconds: float, fn, *args):
    """fn(*args) in a daemon thread; TimeoutError if it has not returned after `seconds`. A thread left behind ends
    with the process."""
    box = {}

    def call():
        try:
            box["value"] = fn(*args)
        except BaseException as e:  # noqa: BLE001 - raised again in the caller's thread
            box["error"] = e

    t = threading.Thread(target=call, name="v5-hang-ledger", daemon=True)
    t.start()
    t.join(seconds)
    if t.is_alive():
        raise TimeoutError(f"the store did not answer within {seconds:g} s")
    if "error" in box:
        raise box["error"]
    return box["value"]


def _whole(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _hang_step(run_url: str, cause: str, job_id, restart: int) -> tuple:
    """Count this hang in hangs.json; return (is_loop, count, step latest.json points to). Three store calls."""
    st = open_store(run_url)
    ptr = st.get_json_ver("latest.json")[0]
    step, path = (ptr.get("step"), ptr.get("path")) if isinstance(ptr, dict) else (None, None)
    try:
        prev, ver = st.get_json_ver("hangs.json")
        cas = True
    except ValueError:       # not JSON: written over below, so a damaged file cannot switch the hold off for good
        prev, ver, cas = None, None, False
    prev = prev if isinstance(prev, dict) else {}
    n = prev.get("count") if _whole(prev.get("count")) and prev.get("count") > 0 else 0
    follows = (n > 0 and job_id is not None and prev.get("job_id") == job_id and _whole(prev.get("restart"))
               and prev["restart"] == restart - 1 and prev.get("step") == step and prev.get("path") == path)
    count = n + 1 if follows else 1
    loop = count >= HANGLOOP_N
    row = {"count": 0 if loop else count, "step": step, "path": path, "job_id": job_id, "restart": restart,
           "last_cause": cause, "node": node_name(), "time": time.time()}
    if cas:
        st.put_json_if("hangs.json", row, ver)
    else:
        st.put_json("hangs.json", row)
    return loop, count, step


def hang_loop(run_url: str, cause: str, job_id, restart: int) -> tuple:
    """Record this hang in the run's folder of the shared store; return (is_loop, hangs_in_a_row, step).

    In simple words: a hang (the step watchdog's exit 75, or a heartbeat kill) is requeued, but a step that hangs
    on every attempt would be requeued without end, and crash_loop does not see it (three 600 s hangs do not fit
    in its 30 minutes). So, as ckpt/supervisor.py does since #1107, hangs are counted by progress, not by time:
    HANGLOOP_N hangs in a row while latest.json points at the same commit (step and path; a claim changes only
    the epoch) hold the job.
    - The count is one small file, `hangs.json`, next to crashes.json: a requeue can start on any node.
    - "In a row" = consecutive attempts of this Slurm job (SLURM_RESTART_COUNT one higher than the last counted
      hang). Any other exit between two hangs leaves a gap, so healthy exits never touch the store.
    - A hold writes count 0, so `scontrol release` gets HANGLOOP_N fresh attempts (the supervisor, too, starts
      a new process after its 78).
    - The file is written only if nobody wrote it since we read it (an old attempt on a node cut off from the
      network may still run). A store that cannot be read, does not answer within LEDGER_TIMEOUT_S, or loses
      that race never holds the job: the hang is retried as usual and an event says the hold is not counting."""
    try:
        return _within(LEDGER_TIMEOUT_S, _hang_step, run_url, cause, job_id, restart)
    except Exception as e:  # noqa: BLE001 - a broken ledger must never hold a job or keep the wrapper from exiting
        emit("job.hang_ledger_unavailable", cause="hang_ledger_unavailable", detail=f"{type(e).__name__}: {e}"[:300],
             **{k: v for k, v in lookup("hang_ledger_unavailable").items() if k in ("title", "you_do", "severity")})
        return False, 0, None


def start_mode(remote_root: str, run_id: str, tries: int = 3, wait_s: float = 10.0) -> str:
    """Return fresh, resume or claimed_only for the next Team 05 trainer attempt.

    This check fails closed. A missing local store root is not created, and S3 uses list operations: AccessDenied
    must hold the job, never look like a fresh run. Since 3 Dec the store reads fail closed too (S3Store.exists()
    raises StoreReadError for any error but NoSuchKey / 404), so the restore path (Checkpointer.candidates() and
    commits()) no longer reads a transient error as "no checkpoints" (docs/runbook.md section 14, D6).

    `latest.json` can be only a fencing claim: the first attempt writes it before its first commit. What counts
    as something to resume is decided by ckpt/candidates.py, the same rule Checkpointer.candidates() restores with,
    so this check and the restore cannot drift apart. A claim with no candidate is claimed_only. Since #826
    (merged 2 Dec) train_week2.py can start over such a claim with --checkpoint-at-start: it reads candidates(),
    claims, reads candidates() again, and exits 78 ("use --resume-committed") if a commit exists. mainrun.sbatch
    asks claim_owner_ended() first and passes that flag only when the job that made the claim has ended; any other
    answer holds the job (78). A commit history without a latest.json is an inconsistent store: restore would find
    nothing to resume, so this raises and the job is held instead of guessing."""
    root = remote_root.rstrip("/") or "/"
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_id):
        raise ValueError("run ID must begin with a letter or digit and contain only letters, digits, dots, "
                         "dashes and underscores")
    run_url = (root.rstrip("/") + "/" + run_id) if root != "/" else "/" + run_id
    error = None
    for attempt in range(tries):
        try:
            local_store = not root.startswith("s3://")
            run_present = True
            if local_store:
                if not os.path.isdir(root):
                    raise FileNotFoundError(f"checkpoint store root {root} does not exist (is it mounted?)")
                # List the parent instead of os.path.exists(run_url): exists() maps traversal errors to False.
                with os.scandir(root) as entries:
                    entry = next((item for item in entries if item.name == run_id), None)
                run_present = entry is not None
                if run_present:
                    if entry.is_symlink() or not entry.is_dir(follow_symlinks=False):
                        raise NotADirectoryError(f"checkpoint run path {run_url} must be a real directory")
                    with os.scandir(run_url):
                        pass
            # Avoid LocalStore creating the per-run directory merely to answer a read-only fresh-run check.
            if local_store and not run_present:
                mode = "fresh"
            else:
                st = open_store(run_url)

                def has(key: str) -> bool:
                    if getattr(st, "kind", "") == "local":
                        full = os.path.join(st.root, key)
                        real_root = os.path.realpath(st.root)
                        if os.path.commonpath((real_root, os.path.realpath(full))) != real_root:
                            raise ValueError(f"checkpoint metadata {key} escapes the run store")
                        try:
                            info = os.lstat(full)
                        except FileNotFoundError:
                            return False
                        if not stat.S_ISREG(info.st_mode):
                            raise ValueError(f"checkpoint metadata {key} must be a regular file, not a symlink or directory")
                        return True
                    return any(obj.get("key") == key for obj in st.list(key))

                def safe_relative_path(path: str, label: str) -> None:
                    if (not path or path.startswith("/") or "\\" in path
                            or any(part in ("", ".", "..") for part in path.split("/"))):
                        raise ValueError(f"{label} must be a normalized relative store path")

                def validate_candidate(obj, label: str, require_path: bool) -> None:
                    if not isinstance(obj, dict):
                        raise ValueError(f"{label} must contain a JSON object")
                    path = obj.get("path")
                    if require_path and not isinstance(path, str):
                        raise ValueError(f"{label}.path must be a non-empty string")
                    if path is not None:
                        if not isinstance(path, str):
                            raise ValueError(f"{label}.path must be a non-empty string or null")
                        safe_relative_path(path, f"{label}.path")
                        step = obj.get("step")
                        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
                            raise ValueError(f"{label}.step must be a nonnegative integer")
                        branch = obj.get("branch")
                        if not isinstance(branch, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", branch):
                            raise ValueError(f"{label}.branch must be a safe non-empty name")

                def validate_manifest(candidate: dict) -> None:
                    key = f"{candidate['path']}/MANIFEST.json"
                    if not has(key):
                        raise ValueError(f"committed checkpoint is missing {key}")
                    manifest = st.get_json(key)
                    if not isinstance(manifest, dict):
                        raise ValueError(f"{key} must contain a JSON object")
                    if manifest.get("step") != candidate["step"]:
                        raise ValueError(f"{key}.step does not match its commit")
                    expected = {"files": dict, "env": dict, "keys": dict, "probe_loss": dict, "frozen": dict}
                    for field, field_type in expected.items():
                        if not isinstance(manifest.get(field), field_type):
                            raise ValueError(f"{key}.{field} must be a {field_type.__name__}")
                    world_size = manifest.get("world_size")
                    if isinstance(world_size, bool) or not isinstance(world_size, int) or world_size < 1:
                        raise ValueError(f"{key}.world_size must be a positive integer")
                    for field in ("state_digest",):
                        if not isinstance(manifest.get(field), str) or not manifest[field]:
                            raise ValueError(f"{key}.{field} must be a non-empty string")
                    tokens = manifest.get("tokens")
                    if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 0:
                        raise ValueError(f"{key}.tokens must be a nonnegative integer")
                    if "next_batch" not in manifest:
                        raise ValueError(f"{key}.next_batch is required")
                    for name, file_info in manifest["files"].items():
                        safe_relative_path(name, f"{key}.files name")
                        if not isinstance(file_info, dict) or not isinstance(file_info.get("sha256"), str):
                            raise ValueError(f"{key}.files[{name!r}] must contain sha256")

                latest_present = has("latest.json")
                latest = st.get_json("latest.json") if latest_present else None
                if latest_present:
                    validate_candidate(latest, "latest.json", require_path=False)
                    epoch = latest.get("epoch")
                    if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
                        raise ValueError("latest.json.epoch must be a nonnegative integer")
                records, partial = read_commit_log(st) if has("commits.jsonl") else ([], False)
                commits = []
                for line_number, commit in records:
                    validate_candidate(commit, f"commits.jsonl line {line_number}", require_path=True)
                    commits.append(commit)
                candidates = pick_candidates(commits, latest if latest_present else None)
                if candidates:
                    validate_manifest(candidates[0])
                    mode = "resume"
                elif partial:
                    raise ValueError("commits.jsonl has an unfinished last record and no usable checkpoint candidate")
                elif commits:
                    raise ValueError("commits.jsonl lists committed checkpoints but latest.json is missing; "
                                     "the run's store is inconsistent")
                else:
                    mode = "claimed_only" if latest_present else "fresh"
            emit("job.start_mode", mode=mode, store=root,
                 restart_count=int(os.environ.get("SLURM_RESTART_COUNT", "0")))
            return mode
        except Exception as exc:  # noqa: BLE001 - every read failure retries, then holds rather than guessing
            error = exc
            if attempt + 1 < tries:
                time.sleep(wait_s)
    raise OSError(f"checkpoint store {run_url} did not answer after {tries} tries: {error}") from error


# sacct states of a job allocation that has stopped for good. Anything else (RUNNING, PENDING, REQUEUED, SUSPENDED,
# COMPLETING, an unknown word) means "not confirmed": the launcher holds rather than guess.
SACCT_ENDED = frozenset({"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL", "OUT_OF_MEMORY", "BOOT_FAIL",
                         "DEADLINE", "PREEMPTED"})


def claim_owner_ended(remote_root: str, run_id: str, current_job: str = "") -> tuple:
    """Has the Slurm job that holds the claim on this run stopped? Returns (ended, one line of plain words).

    In simple words: a run with a claim and no commit was started by some job and stopped before its first save.
    Before anyone starts it again, we ask Slurm (`sacct`) whether that job is really finished. Only a clearly
    finished state counts. A missing record, a running or pending job, an `sacct` error, or a claim that names no
    job all answer "not confirmed", never "ended".

    The job that made the claim is read from latest.json (`job`, written by Checkpointer.claim()). If it is the
    current job (a requeue of this very job), the earlier attempt is a previous restart: Slurm starts a restart only
    after the previous one has stopped, so it counts as ended. If a node was cut off from the network, Slurm can
    requeue while the old process still runs; epoch fencing (ADR 0001 §3) refuses that old attempt's commit."""
    root = remote_root.rstrip("/") or "/"
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_id):
        return False, f"run ID {run_id!r} is not valid"
    run_url = (root.rstrip("/") + "/" + run_id) if root != "/" else "/" + run_id
    try:
        latest = open_store(run_url).get_json("latest.json")
    except Exception as exc:  # noqa: BLE001 - any read failure is "not confirmed"
        return False, f"cannot read latest.json ({type(exc).__name__})"
    job = latest.get("job") if isinstance(latest, dict) else None
    if not isinstance(job, str) or not re.fullmatch(r"[0-9]+", job):
        return False, f"latest.json names no Slurm job (job={job!r})"
    if current_job and job == current_job:
        return True, f"the claim was made by this job ({job}); its earlier attempt has stopped"
    result = _slurm(["sacct", "-j", job, "-X", "-n", "-P", "-o", "JobID,State"], 30)
    if result is None:
        return False, f"sacct is not available or did not answer, so job {job} is not confirmed ended"
    if result.returncode != 0:
        return False, f"sacct failed for job {job}: {result.stderr.strip()[:120]}"
    rows = [line.split("|") for line in result.stdout.splitlines() if line.strip()]
    rows = [row for row in rows if len(row) >= 2 and row[0] == job]
    if not rows:
        return False, f"sacct has no record of job {job}"
    # sacct normally prints only the newest record of a requeued job (seen on a real Slurm). If it prints several,
    # they are oldest first, and only the last one says whether the job runs now.
    words = rows[-1][1].split()
    state = words[0].upper() if words else ""
    if state in SACCT_ENDED:
        return True, f"job {job} has ended (sacct state {state})"
    return False, f"job {job} is not confirmed ended (sacct state {state or 'empty'})"


def approval_check(kind: str, record_path: str, remote_root: str, run_id: str, current_job: str = "") -> tuple:
    """Check a reviewed record for mainrun.sbatch (#1943). Returns (ok, one line); the launcher holds when not ok.

    In simple words: a change record is read and checked here; the trainer then compares it with the checkpoint it
    restores, where Team 05's run identity is known. A rollback record is checked here, and then: if latest.json
    already carries this record's id, the rollback was done by an earlier attempt and the job resumes normally
    ("done ..."). Otherwise the job that last wrote latest.json must have ended (the same sacct rule as a claim
    with no commit: D4 in docs/mainrun_command_checklist.md), and the line is "from-step <step> <id>". The step must
    be a committed step whose MANIFEST.json exists (read-only, C13), so a wrong step never reaches the trainer's
    claim."""
    try:
        record = approval.read(record_path, kind, run_id)
    except ValueError as e:
        return False, str(e)
    signed = {k: record[k] for k in approval.SIGNED}
    if kind == "change":
        emit("job.change_record", record=record_path, checkpoint=record["checkpoint"], env=record["env"],
             identity=record.get("identity"), **signed)
        return True, (f"change record {record_path}: continue from {record['checkpoint']}, approved by "
                      f"{record['approved_by']} ({record['reference']})")
    root = remote_root.rstrip("/") or "/"
    url = (root.rstrip("/") + "/" + run_id) if root != "/" else "/" + run_id
    try:
        st = open_store(url)
        latest = st.get_json("latest.json") if st.exists("latest.json") else None
    except Exception as e:  # noqa: BLE001 - an unreadable store holds; it never guesses
        return False, f"cannot read latest.json ({type(e).__name__}: {str(e)[:120]})"
    if approval.rollback_done(record, latest):
        return True, (f"done: rollback {record['id']} to step {record['from_step']} is already recorded (branch "
                      f"{latest['rollback'].get('branch')}); resuming from latest.json")
    try:
        commits = [json.loads(line) for line in st.get_text("commits.jsonl").splitlines() if line.strip()] \
            if st.exists("commits.jsonl") else []
        at_step = pick_candidates(commits, None, record["from_step"])
        manifest = bool(at_step) and st.exists(f"{at_step[0]['path']}/MANIFEST.json")
    except Exception as e:  # noqa: BLE001 - an unreadable store holds; it never guesses
        return False, f"cannot read the commit history ({type(e).__name__}: {str(e)[:120]})"
    if not at_step:
        return False, (f"step {record['from_step']} is not a committed step of {run_id}; pick one that "
                       f"`python ckpt/ckpt.py list --run <run>` shows")
    if not manifest:
        return False, (f"step {record['from_step']} ({at_step[0]['path']}) has no MANIFEST.json (removed by "
                       f"retention?); pick a pinned or newer step")
    ended, why = claim_owner_ended(remote_root, run_id, current_job)
    if not ended:
        return False, (f"{why}. A rollback restarts from an older step only after the job that last wrote "
                       f"latest.json has stopped: cancel it (scancel), then release this job")
    emit("job.rollback_requested", record=record_path, from_step=record["from_step"], request=record["id"],
         owner=why, **signed)
    return True, f"from-step {record['from_step']} {record['id']}"


def startup_hold(reason: str) -> dict:
    """Record `job.held` for a job that mainrun.sbatch held (exit 78) before the wrapper started.

    In simple words: a startup check that fails (bad settings, an unreadable store) stops the job before
    `run()` exists, so nothing said "held" and the Q-02 counter missed it. The sbatch script calls this once,
    with the same words it writes to the job log and the Slurm comment."""
    r = lookup("startup_check_failed")
    return emit("job.held", cause="startup_check_failed", restart_count=int(os.environ.get("SLURM_RESTART_COUNT", "0")),
                step=None, detail=reason[:300], title=r["title"], you_do=r["you_do"], severity=r["severity"])


def set_comment(text: str) -> None:
    """Put the plain-words status on the Slurm job, so `squeue` and `scontrol show job` show it."""
    jid = os.environ.get("SLURM_JOB_ID")
    if jid:
        _slurm(["scontrol", "update", f"JobId={jid}", f"Comment={text.replace(chr(34), chr(39))[:250]}"], 15)
        # the comment helps people; a failure here must never change the exit code


def explain(out: int, cause: str, rc: int, note: dict, restart: int) -> dict:
    r = lookup(cause)
    step = note.get("step")
    where = f" at step {step}" if step is not None else ""
    raw = f" (trainer exit {rc}: {RAW_EXIT[rc]})" if rc in RAW_EXIT and cause in ("crash", "crash_loop") else ""
    head = f"V5 {EXIT_CODES[out]['title']} ({out}): {r['title']}{where}{raw}"
    todo = "nothing" if out == EXIT_RETRY and r["severity"] in ("none", "low") else r["you_do"]
    return {"title": head, "meaning": r["meaning"], "auto": r["auto"], "you_do": todo,
            "severity": r["severity"], "alert": r.get("alert"), "detail": note.get("detail", "")}


def banner(x: dict) -> None:
    lines = ["", "=" * 100, x["title"], f"What happened : {x['meaning']}",
             f"Already done  : {x['auto']}", f"What you do   : {x['you_do']}"]
    if x["detail"]:
        lines.append(f"Detail        : {x['detail']}")
    lines += ["More          : python metrics/explain.py <cause or code>  (metrics/README.md)", "=" * 100, ""]
    print("\n".join(lines), file=sys.stderr, flush=True)


# Outside heartbeat of the main run (#2048). The trainer touches <V5_HEARTBEAT_FILE>.rank<RANK> after each step
# (common/heartbeat.py beat()); with no file set, that is a no-op, and mainrun.sbatch does not run ckpt/supervisor.py,
# which was the only process that set one. So nothing outside the trainer saw a frozen trainer (SIGSTOP, D-state after a
# GPU fault, native code holding the GIL), which its own step watchdog thread cannot see. run() now sets the file and
# watches it, with the supervisor's rule: a rank is armed at its first beat (a slow restore is no hang), a "final" beat
# ends the watch (the final save and wait() follow), and a rank older than V5_HEARTBEAT_S is a hang. 1,800 s by default,
# above the step watchdog (600 s in mainrun.sbatch), so a hang the watchdog can see still exits through it; 0 is off.
HEARTBEAT_S_DEFAULT = 1800.0


def heartbeat_prefix(run_id: str) -> str:
    """This attempt's heartbeat files: in the runs folder, next to the exit notes, so the ranks of every node are seen."""
    folder = os.path.join(os.environ.get("V5_RUNS_DIR", "/var/log/v5/runs"), run_id)
    return os.path.join(folder, f"heartbeat-{os.environ.get('SLURM_JOB_ID', 'local')}-"
                                f"{os.environ.get('SLURM_RESTART_COUNT', '0')}")


def stale_beat_age(prefix: str):
    """Age of the oldest beat among ranks that have beaten and not marked "final"; None when none is armed (as
    ckpt/supervisor.py _stale_age)."""
    import glob
    ages = []
    for f in glob.glob(glob.escape(prefix) + ".rank*"):
        try:
            with open(f) as fh:
                if fh.read(5) == "final":
                    continue
            ages.append(time.time() - os.stat(f).st_mtime)
        except FileNotFoundError:
            pass
    return max(ages) if ages else None


def kill_steps(child) -> None:
    """SIGKILL the trainers of every node, not this batch shell: scancel without --batch or --full signals the job's
    steps only. Off Slurm (or without scancel), the child itself."""
    job = os.environ.get("SLURM_JOB_ID")
    if job and shutil.which("scancel"):
        try:
            subprocess.run(["scancel", "--signal=KILL", job], capture_output=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired):
            pass
    if child.poll() is None:
        child.kill()
    try:
        child.wait(timeout=60)
    except subprocess.TimeoutExpired:
        pass


def wait_with_heartbeat(child, prefix: str, limit_s: float, stopping) -> int:
    """child.wait(), but a rank whose beat is older than limit_s ends the attempt as a hang (#2048): the steps are killed,
    an exit note with cause heartbeat_stale is written, and EXIT_RETRY is returned, so run() goes on into the hang path
    (requeue, and hang_loop's hold after HANGLOOP_N with no new commit). While `stopping()` is true (a stop signal was
    passed on, the trainers are saving) the beats are not checked, as in the supervisor. limit_s 0: a plain wait."""
    from common.reasons import write_exit_note
    if not limit_s:
        return child.wait()
    tick = min(5.0, limit_s / 4)
    while True:
        try:
            return child.wait(timeout=tick)
        except subprocess.TimeoutExpired:
            pass
        if stopping():
            continue
        age = stale_beat_age(prefix)
        if age is not None and age > limit_s:
            emit("job.heartbeat_stale", age_s=round(age, 1), limit_s=limit_s)
            kill_steps(child)
            write_exit_note(EXIT_RETRY, "heartbeat_stale", None,
                            f"no heartbeat for {age:.0f} s (V5_HEARTBEAT_S={limit_s:g}): the trainer was frozen (a "
                            f"stopped process, a GPU fault or native code holding the GIL); its steps were killed")
            return EXIT_RETRY


def run(srun_args: list, train_args: list) -> int:
    run_id = os.environ.get("RUN_ID", "run")
    run_url = os.environ.get("V5_REMOTE_ROOT", "/shared/ckpt").rstrip("/") + "/" + run_id   # same folder as the checkpoints
    restart = int(os.environ.get("SLURM_RESTART_COUNT", "0"))
    emit("job.started", restart_count=restart, nodes=os.environ.get("SLURM_JOB_NODELIST", ""),
         account=os.environ.get("SLURM_JOB_ACCOUNT", ""), qos=os.environ.get("SLURM_JOB_QOS", ""))
    set_comment(f"V5 RUNNING (start #{restart + 1}): restoring from latest.json")

    cmd = ["srun", "--kill-on-bad-exit=1", *srun_args, sys.executable, TRAIN_SCRIPT, *train_args]
    heartbeat_s = float(os.environ.get("V5_HEARTBEAT_S", HEARTBEAT_S_DEFAULT))
    beat = os.environ.get("V5_HEARTBEAT_FILE") or heartbeat_prefix(run_id)
    if heartbeat_s:
        os.makedirs(os.path.dirname(beat) or ".", exist_ok=True)
    child = subprocess.Popen(cmd, env={**os.environ, "V5_HEARTBEAT_FILE": beat} if heartbeat_s else None)
    stopping = []

    # Preemption sends SIGTERM to the batch shell too. Keep waiting: the trainers got the same signal,
    # they are saving, and we must report their exit code, not ours.
    # The time-limit warning (--signal=B:USR1@<lead>) reaches only this batch shell, so pass SIGUSR1 on to the
    # trainers through srun, which forwards it to every task. A trainer that already got it (scancel
    # --signal=USR1 signals the steps) only sets its stop flag again.
    def forward(signum, _frame):
        stopping.append(signum)   # the trainers are saving: their beats are not checked from now (#2048)
        emit("job.signal", signal=signal.Signals(signum).name)
        if signum == signal.SIGUSR1 and child.poll() is None:
            child.send_signal(signal.SIGUSR1)

    signal.signal(signal.SIGTERM, forward)
    signal.signal(signal.SIGUSR1, forward)
    rc = wait_with_heartbeat(child, beat, heartbeat_s, lambda: bool(stopping))

    notes = read_exit_notes(run_id)
    note = notes[0] if notes and notes[0].get("code") == rc else {}
    if rc in (EXIT_DONE, EXIT_RETRY, EXIT_FATAL):
        out = rc
        cause = note.get("cause") or {0: "done", 75: "saved_and_stopped", 78: "unknown_fatal"}[rc]
        if rc == EXIT_RETRY and cause in HANG_CAUSES:
            loop, n, step = hang_loop(run_url, cause, os.environ.get("SLURM_JOB_ID"), restart)
            if loop:
                at = f"latest.json at step {step}" if step is not None else "nothing committed yet"
                note = dict(note, detail=f"{n} hang exits in a row with no new commit ({at}); last cause {cause}")
                out, cause = EXIT_FATAL, "hang_loop"
            elif n:
                count = f"(hang {n} of {HANGLOOP_N} with no new commit)"
                note = dict(note, detail=f"{note.get('detail', '')} {count}".lstrip())
    else:
        loop, _, why = crash_loop(run_url)
        out = EXIT_FATAL if loop else EXIT_RETRY
        cause = "crash_loop" if loop else "crash"
        if loop:
            note = dict(note, detail=f"{why}; last trainer exit {rc}")
        elif why:
            note = dict(note, detail=f"{note['detail']} ({why})" if note.get("detail") else why)
    x = explain(out, cause, rc, note, restart)
    banner(x)
    set_comment(f"{x['title']}. Explain: python metrics/explain.py {cause}. Do: {x['you_do']}")
    plain = {k: x[k] for k in ("title", "you_do", "severity")}
    emit("job.ended", trainer_exit=rc, exit=out, cause=cause, restart_count=restart, step=note.get("step"), **plain)
    if out == EXIT_RETRY:
        emit("job.requeued", cause=cause, restart_count=restart, **plain)
    elif out == EXIT_FATAL:
        emit("job.held", cause=cause, restart_count=restart, step=note.get("step"), **plain)
    return out


# ============================================================================ spot watcher
# The cloud gives a spot (preemptible) node a short warning, about 2 minutes, before taking it back. We poll it
# every 5 s. When it comes, we drain the node and ask its jobs to save now: we lose seconds of work, not the whole
# interval since the last checkpoint. How to ask differs per cloud, so it is a setting: V5_SPOT_NOTICE_CMD is a
# command (set in /etc/v5/node.env by the node image) that prints the notice, or nothing when there is none, e.g.
# a query of the node's metadata service. Without it (Docker test) the watcher reads a file.
NOTICE_CMD = os.environ.get("V5_SPOT_NOTICE_CMD")
NOTICE_FILE = os.environ.get("V5_SPOT_NOTICE_FILE", "/var/lib/v5-health/spot_notice")
POLL_S = float(os.environ.get("V5_SPOT_POLL_S", "5"))


def spot_notice() -> str:
    if NOTICE_CMD:
        try:
            p = subprocess.run(NOTICE_CMD, shell=True, capture_output=True, text=True, timeout=5)
            return p.stdout.strip() if p.returncode == 0 else ""   # an error or a timeout means "no notice yet"
        except (OSError, subprocess.TimeoutExpired):
            return ""
    if os.path.exists(NOTICE_FILE):
        return open(NOTICE_FILE).read().strip() or "spot notice (drill)"
    return ""


def spot_watch() -> int:
    os.environ.setdefault("V5_EVENTS_DIR", "/var/log/v5/events")
    handled = False
    while True:
        n = spot_notice()
        if n and not handled:
            emit("node.spot_notice", node=node_name(), detail=n[:200])
            drain("spot_notice")
            ask_jobs_to_save_and_stop(why="spot_notice")
            handled = True
        elif not n:
            handled = False
        time.sleep(POLL_S)


# ============================================================================ status, for people
def status() -> int:
    """Every job and every drained node, each with what it means and what to do."""
    q = _slurm(["squeue", "-h", "-o", "%i|%j|%u|%a|%T|%r|%k"])
    if q is None or q.returncode != 0:
        print("squeue is not available here (run this on a Slurm node or the controller)")
        return 1
    print("JOBS")
    for line in filter(None, q.stdout.splitlines()):
        jid, name, _user, acct, state, reason, comment = (line.split("|", 6) + [""] * 7)[:7]
        why = SLURM.get(reason) or SLURM.get(state) or ""
        print(f"  {jid:>8} {name:<14} {acct:<9} {state:<12} {reason}")
        if comment and comment != "(null)":
            print(f"           {comment}")
        elif why:
            print(f"           {why}")
    r = _slurm(["sinfo", "-R", "-h", "-o", "%N|%E"])
    rows = [line.split("|", 1) for line in (r.stdout.splitlines() if r and r.returncode == 0 else []) if line]
    print("\nNODES OUT OF SERVICE" if rows else "\nNODES: none drained or down")
    for node, why in rows:
        print(f"  {node}: {why}")
        for part in why[3:].split(",") if why.startswith("v5:") else []:
            if part in DRAIN:
                meaning, done, todo = DRAIN[part]
                print(f"      {part}: {meaning} Done: {done}. You do: {todo}")
    print("\nExplain anything: python metrics/explain.py <exit code | cause | alert id | reason>")
    return 0


# ============================================================================ command line
def main(argv) -> int:
    if argv and argv[0] == "run":
        sep = [i for i, a in enumerate(argv) if a == "--"]
        if len(sep) < 2:
            sys.exit("usage: job_queue.py run -- <srun args> -- <trainer args>")
        return run(argv[sep[0] + 1:sep[1]], argv[sep[1] + 1:])
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("run", help="the job wrapper: run -- <srun args> -- <trainer args>")
    sm = sub.add_parser("start-mode", help="fresh, resume or claimed_only for Team 05's next attempt")
    sm.add_argument("--remote-root", required=True)
    sm.add_argument("--run-id", required=True)
    co = sub.add_parser("claim-owner", help="has the job that claimed this run ended? exit 0 yes, 3 not confirmed")
    co.add_argument("--remote-root", required=True)
    co.add_argument("--run-id", required=True)
    co.add_argument("--current-job", default="")
    he = sub.add_parser("hold-event", help="record job.held for a startup check that held the job (mainrun.sbatch)")
    he.add_argument("--reason", required=True)
    rec = sub.add_parser("approval", help="check a change or rollback record for mainrun.sbatch: exit 0 use it, 3 hold")
    rec.add_argument("--kind", choices=approval.KINDS, required=True)
    rec.add_argument("--record", required=True)
    rec.add_argument("--remote-root", required=True)
    rec.add_argument("--run-id", required=True)
    rec.add_argument("--current-job", default="")
    sub.add_parser("spot-watch", help="watch for the spot warning on this node")
    d = sub.add_parser("drain", help="take a node out of service; its jobs save and move")
    d.add_argument("reason")
    d.add_argument("--node")
    sub.add_parser("status", help="jobs and drained nodes, in plain words")
    k = sub.add_parser("keep-spare", help="controller, every minute: keep one free GPU node up (the hot spare)")
    k.add_argument("--partition", default="gpu")
    k.add_argument("--spares", type=int, default=1)
    a = ap.parse_args(argv)
    if a.cmd == "start-mode":
        try:
            print(start_mode(a.remote_root, a.run_id))
        except Exception as exc:  # noqa: BLE001 - mainrun.sbatch turns this into a held job
            emit("job.start_mode_failed", detail=f"{type(exc).__name__}: {str(exc)[:300]}")
            print(f"start-mode: cannot read the checkpoint store: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 3
        return 0
    if a.cmd == "claim-owner":
        ended, message = claim_owner_ended(a.remote_root, a.run_id, a.current_job)
        print(message)
        return 0 if ended else 3
    if a.cmd == "hold-event":
        startup_hold(a.reason)
        return 0
    if a.cmd == "approval":
        ok, message = approval_check(a.kind, a.record, a.remote_root, a.run_id, a.current_job)
        print(message)
        return 0 if ok else 3
    if a.cmd == "keep-spare":
        return 0 if keep_spare(a.partition, a.spares)["ok"] else 3
    if a.cmd == "spot-watch":
        return spot_watch()
    if a.cmd == "drain":
        drain(a.reason, a.node)
        ask_jobs_to_save_and_stop(a.node, why=a.reason)
        return 0
    return status()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
