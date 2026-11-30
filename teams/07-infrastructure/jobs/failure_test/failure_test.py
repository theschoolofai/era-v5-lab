"""Failure test F1 to F3 (health/lab5_procedure.md §2): break the node on purpose and check that training survives.

In simple words: we train the test trainer on every GPU of the node, then break it three ways:

  ref  a straight run with no fault: the loss of every step, as raw bits.
  F1   a health check fails during training (the drill file force_fail). The periodic health check must see it,
       the trainer must save and exit 75, nothing is lost, the run stays held while the check fails, and after
       the "repair" (the file removed) it restores the saved step and gives the same losses as ref.
  F2   one GPU stops inside a NCCL all-reduce (support/kaggle/nccl_timeout_test.py). The other ranks must fail
       soon after the NCCL timeout and the flight recorder must write its trace into ./out/<run_id>/logs/, not /tmp.
       GPU only: gloo has no NCCL timeout or flight recorder, so on CPU F2 is "skipped".
  F3   one rank freezes (SIGSTOP) with no NCCL error. The step watchdog on the other ranks must exit 75; the
       restart restores the last committed step and gives the same losses as ref.

This script plays Slurm's part: it runs health_check.py --mode periodic --report-only on a timer and sends
SIGUSR1 itself. --report-only means it never drains the node it runs on, even if that node has Slurm.

As a TSAI job (queue rules v1): run from teams/07-infrastructure/ with --run-id. Everything goes to ./out/<run_id>/:

    logs/job.log, logs/events.jsonl, logs/runs/ (exit notes), logs/nccl_trace/ (F2), logs/health/ (reports)
    ckpt/<arm>/          ckpt.py layout per arm: ref, f1, f3 (R4)
    rows/<arm>.jsonl     loss bits per step
    result.json          written last (R8)

    python jobs/failure_test/failure_test.py --run-id g7-failure-test-20261129-01 --device cuda   # the GPU job
    python jobs/failure_test/failure_test.py --device cpu                                         # local test

Exit 0 and one PASS line when every case passes; 78 when a case fails; 75 when it stopped at the time limit.
"""
import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEAM = HERE.parents[1]                                   # teams/07-infrastructure
sys.path[:0] = [str(TEAM), str(TEAM / "jobs" / "restart_test")]
from restart_test import RESULT_SCHEMA, RUN_ID_RE, Tee, merge_events, prune_to_limit, utc  # noqa: E402

TRAIN = TEAM / "support" / "simulation" / "trainer" / "train.py"
HEALTH = TEAM / "health" / "health_check.py"
NCCL_TIMEOUT = TEAM / "support" / "kaggle" / "nccl_timeout_test.py"


class Deadline(Exception):
    pass


class Job:
    def __init__(self, a):
        self.a, self.root = a, a.root
        self.events = self.root / "logs" / "events.d"
        self.state = self.root / "health_state"
        self.deadline = time.time() + a.max_time_min * 60 - max(300, a.max_time_min * 6)   # R1 margin
        self.env = dict(os.environ, V5_EVENTS_DIR=str(self.events), V5_RUNS_DIR=str(self.root / "logs" / "runs"),
                        V5_HEALTH_STATE=str(self.state), OMP_NUM_THREADS="1", PYTHONWARNINGS="ignore",
                        V5_EXPECT_GPUS=str(a.nproc if a.device == "cuda" else 0))
        for k in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "SLURM_PROCID", "SLURM_NTASKS", "SLURM_LOCALID"):
            self.env.pop(k, None)

    # ---------------------------------------------------------------- waiting, with the R1 deadline
    def wait(self, cond, timeout: float, what: str):
        end = time.time() + timeout
        while time.time() < end:
            if time.time() > self.deadline:
                raise Deadline(what)
            v = cond()
            if v:
                return v
            time.sleep(0.5)
        return None

    # ---------------------------------------------------------------- the trainer
    def start(self, arm: str, **extra) -> subprocess.Popen:
        a = self.a
        cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={a.nproc}",
               str(TRAIN), "--run-id", arm, "--device", a.device, "--steps", str(a.steps),
               "--step-sleep", str(a.step_sleep), "--interval-s", str(a.interval_s),
               "--local-root", str(self.root / "local"), "--remote-root", str(self.root / "ckpt"),
               "--loss-log", str(self.root / "rows" / f"{arm}.jsonl"),
               "--watchdog-s", str(extra.get("watchdog_s", 600))]
        print(f"start {arm}: {' '.join(cmd[3:])}", flush=True)
        return subprocess.Popen(cmd, env=self.env, start_new_session=True)

    def finish(self, p: subprocess.Popen, timeout: float, what: str) -> int:
        rc = self.wait(lambda: p.poll() is not None, timeout, what)
        if not rc:
            kill_tree(p)
            return -1
        return p.returncode

    def rows(self, arm: str) -> dict:
        path = self.root / "rows" / f"{arm}.jsonl"
        out = {}
        for line in path.read_text().splitlines() if path.exists() else []:
            r = json.loads(line)
            out[r["step"]] = r["loss_bits"]                 # a step done twice: the value after the restart
        return out

    def ev(self, arm: str, name: str) -> list:
        from common.events import read_all
        return [e for e in read_all(str(self.events)) if e["event"] == name and e.get("run_id") == arm]

    def health(self, tag: str) -> dict:
        out = self.root / "logs" / "health" / f"{tag}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        t = time.time()
        p = subprocess.run([sys.executable, str(HEALTH), "--mode", "periodic", "--report-only", "--out", str(out)],
                           env=self.env, capture_output=True, text=True, timeout=120)
        rep = json.loads(out.read_text()) if out.exists() else {"verdict": "missing", "drain_reason": None}
        return {"tag": tag, "exit": p.returncode, "verdict": rep["verdict"], "reason": rep.get("drain_reason"),
                "admit_training": rep.get("admit_training"), "runtime_s": rep.get("runtime_seconds"), "t": t}

    def bit_equal(self, arm: str, ref: dict) -> dict:
        got = self.rows(arm)
        diff = [s for s in ref if got.get(s) != ref[s]]
        return {"steps": len(ref), "equal": len(ref) - len(diff), "first_diff": diff[0] if diff else None}

    # ---------------------------------------------------------------- the cases
    def ref(self) -> dict:
        rc = self.finish(self.start("ref"), self.a.case_timeout_s, "ref run")
        rows = self.rows("ref")
        return {"exit": rc, "steps": len(rows), "pass": rc == 0 and len(rows) == self.a.steps}

    def f1(self, ref: dict) -> dict:
        """Forced health fail during training: detect, save, exit 75, 0 lost, held, exact restore."""
        a, drill = self.a, self.state / "force_fail"
        before = self.health("f1_before")
        if before["verdict"] == "fail":                    # a real fault: the drill would prove nothing
            return {"pass": False, "why": f"node fails its health check before the drill: {before['reason']}"}
        p = self.start("f1")
        self.wait(lambda: len(self.rows("f1")) >= a.steps // 4, a.case_timeout_s, "f1 warm-up")
        drill.write_text("drill: failure_test F1\n")
        t_drill, checks, hit = time.time(), [], None
        while hit is None and p.poll() is None:            # the periodic check, on its timer
            # wait a whole interval first: the worst case, a fault just after the previous check
            self.wait(lambda: p.poll() is not None, a.health_interval_s, "f1 periodic")
            c = self.health(f"f1_periodic{len(checks)}")
            checks.append(c)
            if c["verdict"] == "fail":
                hit = c
        if hit is None:
            kill_tree(p)
            return {"pass": False, "why": "training ended before the health check failed; raise --steps"}
        t_sig = time.time()
        for pid in workers(p.pid):
            os.kill(pid, signal.SIGUSR1)
        rc = self.finish(p, 120, "f1 save after SIGUSR1")
        sig_to_exit = round(time.time() - t_sig, 2)
        exits = self.ev("f1", "train.exit")
        commits = [e for e in self.ev("f1", "checkpoint.committed") if e.get("reason") == "signal"]
        saved = commits[-1]["step"] if commits else None
        reached = max(self.rows("f1"), default=0)
        held = self.health("f1_held")                       # file still there: the node must stay out
        drill.unlink()
        repaired = self.health("f1_repaired")
        rc2 = self.finish(self.start("f1"), a.case_timeout_s, "f1 resume")
        restored = [e["step"] for e in self.ev("f1", "restore.done")]
        eq = self.bit_equal("f1", ref)
        r = {"detect_s": round(hit["t"] + (hit["runtime_s"] or 0) - t_drill, 2), "reason": hit["reason"],
             "health_checks": len(checks), "exit_after_signal": rc,
             "trainer_exit_code": exits[0].get("code") if exits else None,
             "signal_to_exit_s": sig_to_exit,
             "saved_step": saved, "last_step_reached": reached,
             "lost_steps": None if saved is None else reached - saved,
             "held_verdict": held["verdict"], "repaired_verdict": repaired["verdict"],
             "resume_exit": rc2, "restored_step": restored[-1] if restored else None, "bit_equal": eq}
        r["pass"] = (r["detect_s"] <= a.health_interval_s + 30 and "drill_force_fail" in (hit["reason"] or "")
                     and r["trainer_exit_code"] == 75 and saved is not None and r["lost_steps"] == 0
                     and held["verdict"] == "fail" and repaired["verdict"] != "fail"
                     and rc2 == 0 and r["restored_step"] == saved and eq["equal"] == eq["steps"])
        return r

    def f2(self) -> dict:
        """One rank stuck in an all-reduce: the others fail after the NCCL timeout, with a trace in ./out."""
        a = self.a
        if a.device != "cuda":
            return {"pass": None, "skipped": "needs NCCL (GPU)"}
        trace = self.root / "logs" / "nccl_trace"
        trace.mkdir(parents=True, exist_ok=True)
        out = self.root / "logs" / "f2.json"
        env = dict(self.env, TORCH_NCCL_DEBUG_INFO_TEMP_FILE=str(trace / "rank_"))
        p = subprocess.Popen([sys.executable, "-m", "torch.distributed.run", "--standalone",
                              f"--nproc_per_node={a.nproc}", str(NCCL_TIMEOUT), "--timeout-s", str(a.nccl_timeout_s),
                              "--out", str(out)], env=env, start_new_session=True)
        rc = self.finish(p, a.nccl_timeout_s + 240, "f2 nccl timeout")
        r = json.loads(out.read_text()) if out.exists() else {}
        files = sorted(str(f.relative_to(self.root)) for f in trace.glob("rank_*"))
        if shutil.which("torchfrtrace") and files:
            fr = subprocess.run(["torchfrtrace", str(trace), "-p", "rank_", "--allow-incomplete-ranks"],
                                capture_output=True, text=True, timeout=120)
            (self.root / "logs" / "f2_torchfrtrace.txt").write_text(fr.stdout + fr.stderr)
        res = {"exit": rc, "status": r.get("status"), "seconds_to_failure": r.get("seconds_to_failure"),
               "error": r.get("error"), "trace_files": files}
        res["pass"] = (r.get("status") == "pass" and bool(files)
                       and r.get("seconds_to_failure", 1e9) <= a.nccl_timeout_s + 60)
        return res

    def f3(self, ref: dict) -> dict:
        """A frozen rank: the watchdog on the others exits 75; the restart restores the last commit, exactly."""
        a = self.a
        if a.nproc < 2:
            return {"pass": None, "skipped": "needs 2 or more ranks"}
        p = self.start("f3", watchdog_s=a.watchdog_s)
        first = self.wait(lambda: self.ev("f3", "checkpoint.committed"), a.case_timeout_s, "f3 first commit")
        if not first:
            kill_tree(p)
            return {"pass": False, "why": "no checkpoint before the freeze"}
        self.wait(lambda: max(self.rows("f3"), default=0) >= first[0]["step"] + 5, a.case_timeout_s, "f3 steps")
        rank = min(3, a.nproc - 1)
        pid = next((q for q in workers(p.pid) if rank_of(q) == rank), None)
        os.kill(pid, signal.SIGSTOP)
        t_stop = time.time()
        dog = self.wait(lambda: self.ev("f3", "train.watchdog"), a.watchdog_s + 120, "f3 watchdog")
        detect = round(time.time() - t_stop, 2) if dog else None
        self.wait(lambda: p.poll() is not None, 60, "f3 exit")
        for q in workers(p.pid):                            # the frozen rank cannot act on SIGTERM
            os.kill(q, signal.SIGCONT)
        rc = self.finish(p, 30, "f3 exit")
        notes = [json.loads(f.read_text()) for f in (self.root / "logs" / "runs" / "f3").glob("exit-*.json")]
        saved = max(e["step"] for e in self.ev("f3", "checkpoint.committed"))
        reached = max(self.rows("f3"), default=0)
        rc2 = self.finish(self.start("f3", watchdog_s=a.watchdog_s), a.case_timeout_s, "f3 resume")
        restored = [e["step"] for e in self.ev("f3", "restore.done")]
        eq = self.bit_equal("f3", ref)
        r = {"frozen_rank": rank, "watchdog_detect_s": detect, "exit_codes": sorted({n["code"] for n in notes}),
             "causes": sorted({n["cause"] for n in notes}), "exit": rc, "saved_step": saved,
             "last_step_reached": reached, "lost_steps": reached - saved, "resume_exit": rc2,
             "restored_step": restored[-1] if restored else None, "bit_equal": eq}
        r["pass"] = (detect is not None and detect <= a.watchdog_s + 60 and r["exit_codes"] == [75]
                     and r["causes"] == ["hang_watchdog"] and rc2 == 0 and r["restored_step"] == saved
                     and eq["equal"] == eq["steps"])
        return r


def workers(pid: int) -> list:
    """The trainer processes torchrun started: children of its pid (Linux /proc)."""
    kids = []
    for d in Path("/proc").iterdir():
        if d.name.isdigit():
            try:
                if int((d / "stat").read_text().rsplit(")", 1)[1].split()[1]) == pid:
                    kids.append(int(d.name))
            except (OSError, IndexError, ValueError):
                pass
    return kids


def rank_of(pid: int):
    env = (Path("/proc") / str(pid) / "environ").read_bytes().split(b"\0")
    return next((int(v[5:]) for v in env if v.startswith(b"RANK=")), None)


def kill_tree(p: subprocess.Popen):
    try:
        os.killpg(p.pid, signal.SIGCONT)
        os.killpg(p.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    p.wait()


class NoBaseline(Exception):
    pass


def check_baseline(world: int) -> None:
    """TSAI (#1001): this job runs after g7-health-baseline-8gpu-20261128-01. Without that baseline in
    thresholds.yaml the busbw floor is off, so a health check during F1 could pass a slow node: stop with 78."""
    import yaml
    with open(TEAM / "health" / "thresholds.yaml", encoding="utf-8") as f:
        base = (yaml.safe_load(f).get("nccl") or {}).get("baseline_busbw_gbps") or {}
    ops = ("all_reduce", "reduce_scatter", "all_gather", "all_to_all")
    missing = [op for op in ops if not (base.get(world) or {}).get(op)]
    if missing:
        raise NoBaseline(f"health/thresholds.yaml has no {world}-GPU baseline for {', '.join(missing)}: "
                         f"run g7-health-baseline-8gpu-20261128-01 and copy its medians first")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-id", help="g7-failure-test-<YYYYMMDD>-<NN>; without it, a local run in jobs/failure_test/out/")
    ap.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    ap.add_argument("--nproc", type=int, help="ranks (default: every GPU on cuda, 2 on cpu)")
    ap.add_argument("--cases", default="f1,f2,f3")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--step-sleep", type=float, default=0.05, help="keeps training running while the checks act")
    ap.add_argument("--interval-s", type=float, default=10, help="checkpoint interval")
    ap.add_argument("--health-interval-s", type=float, help="periodic check interval (default 30 cuda, 5 cpu)")
    ap.add_argument("--watchdog-s", type=float, help="F3 step watchdog (default 120 cuda, 20 cpu)")
    ap.add_argument("--nccl-timeout-s", type=float, default=60)
    ap.add_argument("--case-timeout-s", type=float, default=600)
    ap.add_argument("--max-time-min", type=int, default=45)
    a = ap.parse_args(argv)
    import torch
    cuda = a.device == "cuda"
    if cuda and not torch.cuda.is_available():
        raise SystemExit("--device cuda, but no GPU is visible")
    a.nproc = a.nproc or (torch.cuda.device_count() if cuda else 2)
    if cuda and torch.cuda.device_count() < a.nproc:
        print(f"asked for {a.nproc} GPUs, {torch.cuda.device_count()} visible", file=sys.stderr)
        return 78                                         # R2: never run on fewer devices than asked
    a.health_interval_s = a.health_interval_s or (30 if cuda else 5)
    a.watchdog_s = a.watchdog_s or (120 if cuda else 20)
    if a.run_id and not RUN_ID_RE.match(a.run_id):
        raise SystemExit(f"--run-id {a.run_id!r} is not g7-<name>-<YYYYMMDD>-<NN> (R5)")
    a.root = (TEAM / "out" / a.run_id) if a.run_id else (HERE / "out" / "local")
    if a.root.exists():
        shutil.rmtree(a.root)
    (a.root / "logs").mkdir(parents=True)
    (a.root / "rows").mkdir()
    tee = Tee(a.root / "logs" / "job.log") if a.run_id else None
    started = time.time()
    job, cases, status, code = Job(a), {}, "fail", 78
    try:
        if cuda:
            check_baseline(a.nproc)
        cases["ref"] = job.ref()
        ref = job.rows("ref")
        for c in a.cases.split(",") if cases["ref"]["pass"] else []:   # no reference: nothing to compare with
            cases[c] = job.f2() if c == "f2" else getattr(job, c)(ref)
            print(f"{c}: {'PASS' if cases[c]['pass'] else 'SKIP' if cases[c]['pass'] is None else 'FAIL'} "
                  f"{json.dumps(cases[c])}", flush=True)
        ok = cases["ref"]["pass"] and all(cases[c]["pass"] is not False for c in a.cases.split(","))
        status, code = ("pass", 0) if ok else ("fail", 78)
    except NoBaseline as e:
        print(f"not started: {e}", flush=True)
        cases["baseline"] = {"pass": False, "reason": str(e)}
    except Deadline as e:
        print(f"stopped at the time limit while waiting for: {e}", flush=True)
        status, code = "stopped_at_limit", 75
    finally:
        shutil.rmtree(a.root / "local", ignore_errors=True)
        (a.root / "health_state" / "force_fail").unlink(missing_ok=True)
    merge_events(a.root)
    pruned = prune_to_limit(a.root)
    result = {"schema": RESULT_SCHEMA, "run_id": a.run_id or "local", "status": status, "exit_code": code,
              "device_kind": "gpu" if cuda else "cpu", "device_count": a.nproc if cuda else 0,
              "max_time_min": a.max_time_min, "elapsed_s": round(time.time() - started, 1),
              "started_utc": utc(started), "ended_utc": utc(), "torch": torch.__version__,
              "numbers": cases, "pruned": pruned}
    (a.root / "result.json").write_text(json.dumps(result, indent=1))
    verdicts = ", ".join(f"{k} {v['pass']}" for k, v in cases.items())
    print(f"{'PASS' if code == 0 else status.upper()}: {verdicts}")
    if tee:
        tee.close()
    return code


if __name__ == "__main__":
    sys.exit(main())
