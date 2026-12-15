"""Supervisor: restart a training job from its last COMPLETE checkpoint, with a limit on restarts (ADR 0002).

In simple words:
- The supervisor is a small parent process. It starts the trainer as a child process and waits for it.
- When the child ends, the exit code says what happens next (the same three codes as queue/job_queue.py):
      0   finished                      -> the supervisor stops, exit 0
      75  "I saved, run me again"       -> restart
      78  "stop, a person must look"    -> no restart, exit 78
      anything else (exception, SIGKILL, segfault) is a crash -> restart, unless it is a crash loop
- A restart runs the SAME command again. The trainer always calls Checkpointer.restore(), which picks the
  newest committed checkpoint from latest.json. A checkpoint is COMPLETE when its MANIFEST.json is written
  (it is written last, and latest.json moves only after it). So the restarted trainer can never load a
  half-written checkpoint, and the supervisor does not need to know anything about the model.
  Team 05's train_week2.py refuses the same command on a restart; --week2-out-root adds what it needs (below).
- Limits, so a broken job does not burn machine hours in a loop:
      --max-restarts N              at most N restarts after a CRASH, in total (default 10)
      CRASHLOOP_N in CRASHLOOP_WINDOW_S   3 crashes in 30 minutes = crash loop -> exit 78 (same numbers and
                                    environment variables as queue/job_queue.py)
      --max-stops N                 at most N restarts after a 75 (default 100)
      HANGLOOP_N                    3 hangs in a row with no new commit = hang loop -> exit 78
  Crashes and 75s are counted apart on purpose: on a long run 75 is the normal path (saved at the time limit,
  or preempted), so a healthy run must not be held after a few of them. The separate, larger 75 limit only
  catches a trainer that keeps exiting 75 without getting anywhere.
  A hang is a 75 whose exit note (common/reasons.py, written in this attempt) has cause hang_watchdog: the step
  watchdog ended a trainer that stopped making progress, and nothing was saved. A step that always hangs would
  otherwise be retried up to --max-stops times (about 17 hours at a 600 s watchdog), and the crash-loop window
  does not catch it (three 600 s hangs do not fit in 30 minutes). So hangs are counted by progress, not time:
  HANGLOOP_N hang exits in a row while latest.json stays at the same step -> exit 78. A new commit, or any exit
  that is not a hang, starts the count again. Without --run-url the step is unknown, so any HANGLOOP_N hangs in
  a row hold the run.
- Outside heartbeat (--heartbeat-s S, off by default; TSAI, review of #1080). The supervisor gives the child
  V5_HEARTBEAT_FILE; each rank touches <that>.rank<RANK> after each step (common/heartbeat.py beat()). If any
  rank's file is older than S seconds, the supervisor SIGKILLs the child and every process under it, and counts
  it as a hang (cause heartbeat_stale): restart, and the same HANGLOOP_N hold as hang_watchdog. This catches what
  the in-process watchdog cannot: a stopped process (SIGSTOP) and native code holding the GIL.
  - One file per rank, so a healthy rank's beats cannot hide a stopped one. A rank is armed at its first beat (a
    slow startup restore is not killed); a rank that never beats is not watched.
  - beat(final=True) after the last step marks a rank finished: the final save and wait() that follow are not
    killed as a hang. A hang inside that final wait is left to the job's time limit.
  - The whole process tree: torchrun starts its workers in their own sessions, so a process-group kill misses
    them. The descendants are listed before the launcher dies, each is killed, and the supervisor waits until
    they are gone. One still alive after 30 s: exit 78, no restart next to it (it may hold GPUs). Limit (TSAI,
    review of #1188): a process forked after the `ps` listing and before the launcher dies is not in the list and
    is not killed. The window is the time of one `ps` call; torchrun starts its workers once, at launch.
  - Not while stopping: after SIGTERM/SIGINT the trainer is saving. --stop-deadline-s D (default 600) ends a
    trainer still running D seconds after the stop signal the same way (a stopped trainer never exits by
    itself); D must be longer than the slowest save.
  - S must be longer than evaluation + save + backpressure, the same rule as WATCHDOG_S.
- The crash count lives in this process's memory: unlike the Slurm wrapper, the supervisor itself is not
  restarted between attempts, so it sees every crash.
- Every attempt is logged: one JSON line per child exit in --log (attempt, exit code, what it means, what the
  supervisor does), and the same as supervisor.* events (common/events.py, so Team 08 can read them).
  `pointer_step` is the step latest.json points to (with its MANIFEST.json) when the restart is decided. It is
  NOT proof of what the trainer loaded: if that checkpoint fails its checks, Checkpointer.restore() falls back
  to an older commit. The trainer's own `restore.done` event has the step it really restored.
- Signals. The child runs in its own session (process group), so it gets only the signals we pass on: a Ctrl-C
  in a terminal does not reach it twice. SIGTERM and SIGUSR1 are passed on as they are; SIGINT (Ctrl-C) is
  passed on as SIGTERM, because the trainer saves on SIGTERM and SIGUSR1 (support/simulation/trainer/train.py)
  and would crash on SIGINT. After SIGTERM or SIGINT the supervisor starts no new trainer, also when the signal
  arrives between attempts: it exits 75 so the outer scheduler (Slurm, the TSAI runner) decides, and the log
  says whether the child really saved (exit 75) or not.
- If the supervisor itself is killed with SIGKILL, the child keeps running (it is in its own session). That is
  safe: when a new attempt of the run starts, it claims latest.json (fencing in ckpt.py), and the old child's
  next commit is refused, so it stops without moving the pointer.
- Platforms: Linux and macOS. On Windows it runs too, without SIGUSR1 and without the new session (those do
  not exist there), and a killed child shows as exit 1, not -9.
- Team 05's train_week2.py (--week2-out-root DIR, #1944). That trainer refuses the same command on a restart: an
  --out that is not empty exits 2, and --checkpoint-at-start exits 78 once a commit exists. With this flag the
  supervisor does before each attempt what slurm/mainrun.sbatch does:
  - it reads the start mode from the store (queue/job_queue.py start_mode(), the rule mainrun.sbatch and
    spot/spot_launch.py use) and adds --checkpoint-at-start (fresh) or --resume-committed (resume);
  - it makes a new folder for the attempt, DIR/$RUN_ID/<supervisor start>.<attempt>, and adds --out <it>/train;
  - it adds --run-id $RUN_ID and --checkpoint-store $V5_REMOTE_ROOT, so the trainer uses the run it read.
  Those options then belong to the supervisor, as they belong to mainrun.sbatch, and so does --no-checkpoint.
  --from-step is refused too: every restart would go back to that step. A trainer command that sets one of them,
  or a short form of one, is refused at start (exit 2).
  A store it cannot read holds (78); it is never taken for a fresh run. A claim with no commit (claimed_only): on
  a restart the claim is the supervisor's own last attempt, which it saw exit, so the attempt starts over with
  --checkpoint-at-start. On the first attempt the claim may belong to a trainer that still runs, and without
  Slurm there is no sacct to ask, so the supervisor holds (78) unless --claim-ended says a person checked
  (docs/runbook.md section 4, "A claim with no commit"). Each row in --log has the attempt's start_mode and out.
  Off by default: other trainers under the supervisor (jobs/restart_test/, KE2's kas_v2_restart) keep the same
  command.

Use (everything after -- is the trainer command; RUN_ID and V5_REMOTE_ROOT name the checkpoint folder, as in
queue/job_queue.py):

    RUN_ID=r1 V5_REMOTE_ROOT=/shared/ckpt python ckpt/supervisor.py --log out/supervisor.jsonl -- \\
        python my_train.py --config c.yaml

Team 05's trainer (no --out, --run-id, --checkpoint-store or start option in the command; the supervisor adds them):

    RUN_ID=r1 V5_REMOTE_ROOT=/shared/ckpt python ckpt/supervisor.py --log out/supervisor.jsonl \\
        --week2-out-root out -- python train_week2.py --config c.yaml ...

The child gets V5_RESTART_COUNT (0 on the first start) in its environment. It is for logs only (the restart
test labels its rows with it); a trainer must not behave differently on it. Under Slurm the same number is
SLURM_RESTART_COUNT; we do not set that name here, so nothing mistakes this for a Slurm requeue.
"""
import argparse
import glob
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import uuid

TEAM_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, TEAM_DIR)
from ckpt.store import open_store  # noqa: E402
from common.events import emit  # noqa: E402
from common.reasons import read_exit_notes  # noqa: E402

EXIT_DONE, EXIT_RETRY, EXIT_FATAL = 0, 75, 78       # common/reasons.py, ADR 0001 §6
MANIFEST = "MANIFEST.json"                          # ckpt/ckpt.py: written last, marks a commit COMPLETE
CRASHLOOP_N = int(os.environ.get("CRASHLOOP_N", "3"))
CRASHLOOP_WINDOW_S = float(os.environ.get("CRASHLOOP_WINDOW_S", "1800"))
HANGLOOP_N = int(os.environ.get("HANGLOOP_N", "3"))
STOP_SIGNALS = (signal.SIGTERM, signal.SIGINT)
# SIGUSR1 ("save soon") does not exist on Windows
HANDLED = tuple(s for s in (signal.SIGTERM, signal.SIGINT, getattr(signal, "SIGUSR1", None)) if s is not None)
POSIX = os.name == "posix"
# --week2-out-root (#1944): what the supervisor adds for Team 05's train_week2.py, as slurm/mainrun.sbatch does
START_ARGS = {"fresh": "--checkpoint-at-start", "resume": "--resume-committed"}
WEEK2_OWNED = ("--out", "--run-id", "--checkpoint-store", "--checkpoint-at-start", "--resume", "--resume-committed",
               "--no-checkpoint",
               "--from-step")                       # not owned but refused: every restart would go back to that step
RUN_ID_RE = r"[A-Za-z0-9][A-Za-z0-9_.-]*"           # the rule of job_queue.start_mode() and mainrun.sbatch


def week2_refused(cmd: list) -> list:
    """The arguments of a train_week2.py command that --week2-out-root refuses: an option the supervisor adds or
    --from-step, also as --opt=value or as a short form argparse would accept (allow_abbrev is on there)."""
    refused = []
    for arg in cmd:
        name = arg.split("=", 1)[0]
        if name.startswith("--") and len(name) > 2 and any(opt.startswith(name) for opt in WEEK2_OWNED):
            refused.append(arg)
    return refused


def job_queue():
    """queue/job_queue.py, imported only for --week2-out-root (the way spot/spot_launch.py imports it)."""
    folder = os.path.join(TEAM_DIR, "queue")
    if folder not in sys.path:
        sys.path.insert(0, folder)
    import job_queue as jq  # noqa: E402
    return jq


def meaning(rc: int) -> str:
    if rc == EXIT_DONE:
        return "done"
    if rc == EXIT_RETRY:
        return "saved_and_stopped"
    if rc == EXIT_FATAL:
        return "fatal"
    if rc < 0:
        return f"crash: killed by {signal.Signals(-rc).name}" if -rc in signal.valid_signals() else "crash"
    return f"crash: exit {rc}"


def last_complete(run_url: str) -> dict:
    """What latest.json points to, if its MANIFEST.json exists; None = nothing committed (fresh start).

    For the log only: the trainer's Checkpointer.restore() makes the real choice and may fall back to an
    older commit if this one fails its checks."""
    try:
        st = open_store(run_url)
        if not st.exists("latest.json"):
            return None
        ptr = st.get_json("latest.json")
        if not ptr.get("path") or not st.exists(f"{ptr['path']}/{MANIFEST}"):
            return None
        return {"step": ptr.get("step"), "path": ptr["path"], "epoch": ptr.get("epoch")}
    except Exception as e:  # noqa: BLE001 - reporting only; the trainer's restore() is what decides
        return {"error": f"{type(e).__name__}: {e}"[:300]}


def descendants(pid: int) -> list:
    """Every process under pid (children, their children, ...), from `ps`. POSIX only; [] elsewhere."""
    if not POSIX:
        return []
    out = subprocess.run(["ps", "-A", "-o", "pid=,ppid="], capture_output=True, text=True).stdout
    kids = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 2:
            kids.setdefault(int(parts[1]), []).append(int(parts[0]))
    found, todo = [], [pid]
    while todo:
        for k in kids.get(todo.pop(), []):
            if k not in found:
                found.append(k)
                todo.append(k)
    return found


def alive_pid(pid: int) -> bool:
    """True if pid runs (a zombie, dead but not yet reaped by its parent, counts as gone)."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    st = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return bool(st) and not st.startswith("Z")


class Supervisor:
    def __init__(self, cmd: list, run_url: str = None, log_path: str = None, max_restarts: int = 10,
                 max_stops: int = 100, crash_n: int = CRASHLOOP_N, crash_window_s: float = CRASHLOOP_WINDOW_S,
                 backoff_s: float = 5.0, on_start=None, hang_n: int = HANGLOOP_N, heartbeat_s: float = 0.0,
                 heartbeat_file: str = None, stop_deadline_s: float = 600.0, week2_out_root: str = None,
                 run_id: str = None, remote_root: str = None, claim_ended: bool = False,
                 start_mode_tries: int = 3, start_mode_wait_s: float = 10.0):
        self.cmd = list(cmd)
        # --week2-out-root (#1944): start mode, --out, --run-id and --checkpoint-store per attempt; off when None
        self.week2_out_root = os.path.abspath(week2_out_root) if week2_out_root else None
        self.run_id = run_id
        self.remote_root = remote_root
        self.claim_ended = claim_ended          # a person checked that the trainer of a claim with no commit ended
        self.start_mode_tries = start_mode_tries
        self.start_mode_wait_s = start_mode_wait_s
        # this supervisor's attempts get <start>.<attempt>: a supervisor started again never reuses a folder
        self.out_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + uuid.uuid4().hex[:6]
        self.run_url = run_url
        self.log_path = log_path
        self.max_restarts = max_restarts    # restarts after a crash
        self.max_stops = max_stops          # restarts after a 75 (saved and stopped)
        self.crash_n = crash_n
        self.crash_window_s = crash_window_s
        self.backoff_s = backoff_s
        self.on_start = on_start        # on_start(child, attempt): tests and the restart test use it
        self.child = None
        self.stopping = False
        self.crashes = []               # times of crashes, for the crash-loop limit
        self.hang_n = hang_n
        self.hangs = 0                  # hang exits in a row with latest.json at hang_step
        self.hang_step = None
        self.heartbeat_s = heartbeat_s  # 0: off
        self.heartbeat_file = heartbeat_file or os.path.join(tempfile.gettempdir(), f"v5-heartbeat-{os.getpid()}")
        self.stop_deadline_s = stop_deadline_s  # after a stop signal, SIGKILL a child still running this long (0: off)
        self.stop_time = None
        self.rows = []

    def _log(self, row: dict) -> None:
        self.rows.append(row)
        if self.log_path:
            os.makedirs(os.path.dirname(os.path.abspath(self.log_path)), exist_ok=True)
            with open(self.log_path, "a") as f:
                f.write(json.dumps(row) + "\n")
        print(f"[supervisor] attempt {row['attempt']}: exit {row['rc']} ({row['meaning']}) -> {row['action']}"
              f" ({row['reason']})" + (f", latest.json at step {row['pointer_step']}" if "pointer_step" in row else ""),
              file=sys.stderr, flush=True)

    def _forward(self, signum, _frame):
        if signum in STOP_SIGNALS:
            self.stopping = True
            self.stop_time = self.stop_time or time.time()
        # the trainer saves on SIGTERM / SIGUSR1; SIGINT (Ctrl-C) would make it crash instead of save
        send = signal.SIGTERM if signum == signal.SIGINT else signum
        emit("supervisor.signal", signal=signal.Signals(signum).name, sent=signal.Signals(send).name)
        if self.child is not None and self.child.poll() is None:
            self.child.send_signal(send)

    def _sleep(self, seconds: float) -> None:
        """Backoff that ends early on a stop signal."""
        end = time.time() + seconds
        while not self.stopping and time.time() < end:
            time.sleep(min(0.1, max(0.0, end - time.time())))

    def _exit_cause(self, started: float):
        """The cause in the exit note this attempt wrote, or None. Notes keep one file name across attempts
        (no SLURM_RESTART_COUNT here), so a note older than this attempt is an earlier attempt's and is ignored."""
        notes = [n for n in read_exit_notes() if n.get("time", 0) >= started]
        return notes[0].get("cause") if notes else None

    def _decide(self, rc: int, crash_restarts: int, stop_restarts: int, now: float, cause: str = None) -> tuple:
        """(action, exit code if stopping, reason)."""
        if rc == EXIT_DONE:
            return "stop", EXIT_DONE, "finished"
        if rc == EXIT_FATAL:
            return "stop", EXIT_FATAL, "the trainer asked for a person (78)"
        if self.stopping:
            # 75 either way, so the outer runner may run it again; the reason says if work since the last
            # commit was lost
            saved = "saved" if rc == EXIT_RETRY else "not saved, work since the last commit is lost"
            return "stop", EXIT_RETRY, f"told to stop; child exit {rc}, {saved}"
        if rc == EXIT_RETRY:
            if stop_restarts >= self.max_stops:
                return "stop", EXIT_FATAL, f"limit on restarts after 75 reached ({self.max_stops})"
            if cause == "hang_watchdog":
                return self._hang(cause)
            self.hangs = 0
            return "restart", None, "saved and stopped"
        if cause == "heartbeat_stale":
            return self._hang(cause)
        self.hangs = 0
        self.crashes = [t for t in self.crashes if now - t <= self.crash_window_s] + [now]
        if len(self.crashes) >= self.crash_n:
            return "stop", EXIT_FATAL, f"crash loop: {len(self.crashes)} crashes in {int(self.crash_window_s)} s"
        if crash_restarts >= self.max_restarts:
            return "stop", EXIT_FATAL, f"limit on restarts after a crash reached ({self.max_restarts})"
        return "restart", None, "crash: retry"

    def _hang(self, cause: str) -> tuple:
        """A hang (watchdog exit 75 or heartbeat SIGKILL): restart, unless HANGLOOP_N in a row with no new commit."""
        ck = last_complete(self.run_url) if self.run_url else None
        step = ck.get("step") if ck else None
        self.hangs = self.hangs + 1 if self.hangs and step == self.hang_step else 1
        self.hang_step = step
        if self.hangs >= self.hang_n:
            return "stop", EXIT_FATAL, (f"hang loop: {self.hangs} hang exits in a row with no new commit, last "
                                        f"{cause} (latest.json at step {step})")
        return "restart", None, f"{cause}, not saved ({self.hangs} in a row at step {step})"

    def _week2_args(self, attempt: int) -> tuple:
        """--week2-out-root (#1944): (arguments to add, start mode, None), or (None, start mode or None, why it
        holds). The rule of slurm/mainrun.sbatch: the store decides fresh or resume, and a read error holds."""
        try:
            mode = job_queue().start_mode(self.remote_root, self.run_id, tries=self.start_mode_tries,
                                          wait_s=self.start_mode_wait_s)
        except Exception as e:  # noqa: BLE001 - every store problem is a hold, never a guess
            return None, None, (f"cannot determine the start mode from {self.remote_root}: "
                                f"{type(e).__name__}: {e}")[:400]
        if mode == "claimed_only":
            if attempt == 0 and not self.claim_ended:
                return None, mode, (
                    f"{self.remote_root}/{self.run_id} has a claim but no committed checkpoint, and without Slurm the "
                    "supervisor cannot tell whether the trainer that claimed it has ended. Check that no trainer of "
                    "this run ID runs (docs/runbook.md section 4, 'A claim with no commit'), then start the "
                    "supervisor again with --claim-ended; nothing was committed")
            start = START_ARGS["fresh"]     # our own last attempt made the claim, and it has exited
        elif mode in START_ARGS:
            start = START_ARGS[mode]
        else:
            return None, mode, f"job_queue.start_mode returned '{mode}'"
        folder = os.path.join(self.week2_out_root, self.run_id, f"{self.out_id}.{attempt}")
        try:
            os.makedirs(folder)             # not exist_ok: the trainer needs an --out no attempt has filled
        except OSError as e:
            return None, mode, f"cannot create the attempt folder {folder}: {e}"
        return (["--run-id", self.run_id, "--checkpoint-store", self.remote_root,
                 "--out", os.path.join(folder, "train"), start], mode, None)

    def _beat_files(self) -> list:
        """One file per rank (common/heartbeat.py), so a healthy rank's beats cannot hide a stopped one."""
        return glob.glob(glob.escape(self.heartbeat_file) + ".rank*")

    def _stale_age(self):
        """Age of the oldest beat among ranks that have beaten and not marked "final"; None if none is armed."""
        ages = []
        for f in self._beat_files():
            try:
                with open(f) as fh:
                    if fh.read(5) == "final":          # training finished: the final save and wait() follow
                        continue
                ages.append(time.time() - os.stat(f).st_mtime)
            except FileNotFoundError:
                pass
        return max(ages) if ages else None

    def _kill_tree(self) -> list:
        """SIGKILL the child and every process under it; return pids still alive afterwards.

        torchrun starts its workers in their own sessions (start_new_session=True), so killing the child's process
        group misses them: they stay, stopped, with parent 1, holding GPU memory (Suresh, review of #1161). So the
        descendants are listed BEFORE the launcher dies (after, they are no longer under it), each is killed, and
        we wait until they are gone.

        Limit (TSAI, review of #1188): a child forked after the `ps` listing is missed."""
        pids = [self.child.pid] + descendants(self.child.pid)
        for pid in pids:
            try:
                os.kill(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
        try:
            self.child.wait(timeout=30)
        except subprocess.TimeoutExpired:
            pass
        end = time.time() + 30
        alive = [p for p in pids[1:] if alive_pid(p)]
        while alive and time.time() < end:
            time.sleep(0.1)
            alive = [p for p in alive if alive_pid(p)]
        return ([self.child.pid] if self.child.poll() is None else []) + alive

    def _wait(self) -> tuple:
        """(exit code, cause if we killed the child, pids that survived our SIGKILL)."""
        if not self.heartbeat_s and not self.stop_deadline_s:
            return self.child.wait(), None, []
        tick = min(1.0, self.heartbeat_s / 4) if self.heartbeat_s else 1.0
        while True:
            try:
                return self.child.wait(timeout=tick), None, []
            except subprocess.TimeoutExpired:
                pass
            if self.stopping:
                # a trainer stopped (SIGSTOP) after our SIGTERM would never exit: the heartbeat is not checked while
                # it saves, so a deadline longer than the slowest save ends it (Suresh, review of #1161)
                if self.stop_deadline_s and time.time() - self.stop_time > self.stop_deadline_s:
                    emit("supervisor.stop_deadline", pid=self.child.pid, limit_s=self.stop_deadline_s)
                    survivors = self._kill_tree()
                    return self.child.poll(), "stop_deadline", survivors
                continue
            if not self.heartbeat_s:
                continue
            age = self._stale_age()
            if age is not None and age > self.heartbeat_s:   # armed at a rank's first beat: a slow restore is no hang
                emit("supervisor.heartbeat_stale", pid=self.child.pid, age_s=round(age, 1), limit_s=self.heartbeat_s)
                survivors = self._kill_tree()
                return self.child.poll(), "heartbeat_stale", survivors

    def run(self) -> int:
        old = {s: signal.signal(s, self._forward) for s in HANDLED}
        restarts = crash_restarts = stop_restarts = 0
        emit("supervisor.started", cmd=self.cmd, max_restarts=self.max_restarts, max_stops=self.max_stops,
             crash_n=self.crash_n, crash_window_s=self.crash_window_s, week2_out_root=self.week2_out_root)
        try:
            while True:
                if self.stopping:      # a stop signal before the first start or during the backoff
                    row = {"attempt": restarts, "pid": None, "rc": None, "meaning": "not started",
                           "action": "stop", "reason": "told to stop before this attempt started; no trainer "
                           "started", "seconds": 0.0, "exit": EXIT_RETRY}
                    self._log(row)
                    emit("supervisor.stopped", **row)
                    return EXIT_RETRY
                cmd, started_with = self.cmd, {}
                if self.week2_out_root:
                    extra, mode, hold = self._week2_args(restarts)
                    if hold:            # no trainer starts: a person looks, as mainrun.sbatch holds the job
                        row = {"attempt": restarts, "pid": None, "rc": None, "meaning": "not started",
                               "action": "stop", "reason": hold, "seconds": 0.0, "start_mode": mode,
                               "exit": EXIT_FATAL}
                        self._log(row)
                        emit("supervisor.stopped", **row)
                        return EXIT_FATAL
                    if self.stopping:   # a stop signal while the store was read (tries x wait_s): no trainer starts
                        continue
                    cmd, started_with = self.cmd + extra, {"start_mode": mode, "out": extra[5]}
                start = time.time()
                env = dict(os.environ, V5_RESTART_COUNT=str(restarts))
                if self.heartbeat_s:
                    for f in self._beat_files():            # the last attempt's beats must not count for this one
                        try:
                            os.remove(f)
                        except FileNotFoundError:
                            pass
                    env["V5_HEARTBEAT_FILE"] = self.heartbeat_file
                # own session: only the signals we pass on reach the trainer (not a terminal's Ctrl-C twice)
                self.child = subprocess.Popen(cmd, env=env, start_new_session=POSIX)
                emit("supervisor.child_started", attempt=restarts, pid=self.child.pid, **started_with)
                if self.on_start:
                    self.on_start(self.child, restarts)
                rc, cause, survivors = self._wait()
                end = time.time()
                if cause is None and rc == EXIT_RETRY:
                    cause = self._exit_cause(start)
                if survivors:
                    # a process we could not kill may still hold GPUs or train next to a new attempt: a person looks
                    action, code, reason = "stop", EXIT_FATAL, (f"{cause}: processes still alive after SIGKILL "
                                                                f"{survivors}; not restarting next to them")
                else:
                    action, code, reason = self._decide(rc, crash_restarts, stop_restarts, end, cause)
                row = {"attempt": restarts, "pid": self.child.pid, "rc": rc,
                       "meaning": meaning(rc) if rc is not None else "still running after SIGKILL",
                       "action": action, "reason": reason, "seconds": round(end - start, 3), **started_with}
                if cause:
                    row["cause"] = cause
                if action == "restart":
                    ck = last_complete(self.run_url) if self.run_url else None
                    row["pointer_step"] = ck.get("step", 0) if ck else 0
                    row["pointer"] = ck
                    self._log(row)
                    emit("supervisor.restart", **row)
                    restarts += 1
                    if rc == EXIT_RETRY:
                        stop_restarts += 1
                    else:
                        crash_restarts += 1
                    self._sleep(self.backoff_s)
                    continue
                row["exit"] = code
                self._log(row)
                emit("supervisor.done" if code == EXIT_DONE else "supervisor.stopped", **row)
                return code
        finally:
            for s, h in old.items():
                signal.signal(s, h)


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if "--" not in argv:
        print("usage: supervisor.py [options] -- <trainer command>", file=sys.stderr)
        return 2
    i = argv.index("--")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--max-restarts", type=int, default=10, help="most restarts after a crash (default 10)")
    ap.add_argument("--max-stops", type=int, default=100, help="most restarts after exit 75 (default 100)")
    ap.add_argument("--backoff", type=float, default=5.0, help="seconds to wait before a restart (default 5)")
    ap.add_argument("--log", default=None, help="append one JSON line per child exit here")
    ap.add_argument("--run-url", default=None,
                    help="checkpoint folder of the run, only to log the restart step "
                         "(default: $V5_REMOTE_ROOT/$RUN_ID when both are set)")
    ap.add_argument("--heartbeat-s", type=float, default=float(os.environ.get("V5_HEARTBEAT_S", "0")),
                    help="SIGKILL the trainer when its heartbeat file is older than this (default $V5_HEARTBEAT_S "
                         "or 0 = off); longer than evaluation + save, like WATCHDOG_S")
    ap.add_argument("--heartbeat-file", default=None,
                    help="prefix of the per-rank heartbeat files (default: in the temp folder, named by our pid)")
    ap.add_argument("--stop-deadline-s", type=float, default=float(os.environ.get("V5_STOP_DEADLINE_S", "600")),
                    help="after SIGTERM/SIGINT, SIGKILL a trainer still running this long; longer than the slowest "
                         "save (default $V5_STOP_DEADLINE_S or 600; 0 = wait forever)")
    ap.add_argument("--week2-out-root", default=None, metavar="DIR",
                    help="for Team 05's train_week2.py (#1944): before each attempt, add --checkpoint-at-start or "
                         "--resume-committed as the store says (queue/job_queue.py start_mode, as "
                         "slurm/mainrun.sbatch), a new --out under DIR/$RUN_ID, --run-id $RUN_ID and "
                         "--checkpoint-store $V5_REMOTE_ROOT")
    ap.add_argument("--claim-ended", action="store_true",
                    help="with --week2-out-root: you checked that the trainer of a claim with no commit has ended "
                         "(docs/runbook.md section 4); the first attempt starts over it with --checkpoint-at-start")
    a = ap.parse_args(argv[:i])
    cmd = argv[i + 1:]
    if not cmd:
        ap.error("no trainer command after --")
    run_id, remote_root = os.environ.get("RUN_ID"), os.environ.get("V5_REMOTE_ROOT")
    run_url = a.run_url
    if run_url is None and remote_root and run_id:
        run_url = remote_root.rstrip("/") + "/" + run_id
    if a.claim_ended and not a.week2_out_root:
        ap.error("--claim-ended goes with --week2-out-root")
    if a.week2_out_root:
        if not remote_root or not run_id:
            ap.error("--week2-out-root needs RUN_ID and V5_REMOTE_ROOT in the environment: the supervisor passes "
                     "them to the trainer and reads the start mode from that run")
        if not re.fullmatch(RUN_ID_RE, run_id):
            ap.error("RUN_ID must begin with a letter or digit and contain only letters, digits, dots, dashes and "
                     "underscores")
        if a.run_url is not None and a.run_url.rstrip("/") != remote_root.rstrip("/") + "/" + run_id:
            ap.error("--run-url is not $V5_REMOTE_ROOT/$RUN_ID, the run the trainer gets with --week2-out-root")
        refused = week2_refused(cmd)
        if refused:
            ap.error(f"with --week2-out-root the supervisor adds --out, --run-id, --checkpoint-store and the start "
                     f"option for each attempt, and --no-checkpoint and --from-step cannot restart; remove "
                     f"{' '.join(refused)} from the trainer command")
    return Supervisor(cmd, run_url=run_url, log_path=a.log, max_restarts=a.max_restarts,
                      max_stops=a.max_stops, backoff_s=a.backoff, heartbeat_s=a.heartbeat_s,
                      heartbeat_file=a.heartbeat_file, stop_deadline_s=a.stop_deadline_s,
                      week2_out_root=a.week2_out_root, run_id=run_id, remote_root=remote_root,
                      claim_ended=a.claim_ended).run()


if __name__ == "__main__":
    sys.exit(main())
