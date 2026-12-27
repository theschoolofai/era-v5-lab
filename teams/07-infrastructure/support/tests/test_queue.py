"""The queue file (queue/job_queue.py) and the paths the cluster uses (ADR 0002)."""
import glob
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
TEAM = os.path.join(HERE, "..", "..")
sys.path[:0] = [TEAM, os.path.join(TEAM, "queue")]
import job_queue  # noqa: E402
from ckpt.candidates import pick_candidates  # noqa: E402


def test_crash_loop_holds_on_the_third_crash(tmp_path, monkeypatch):
    monkeypatch.setattr(job_queue, "CRASHLOOP_WINDOW_S", 60)
    got = []
    for node in ("gpu-1", "gpu-2", "gpu-3"):          # each requeue lands on another node: the count survives
        monkeypatch.setattr(job_queue, "node_name", lambda n=node: n)
        got.append(job_queue.crash_loop(str(tmp_path / "run")))
    assert [g[:2] for g in got] == [(False, 1), (False, 2), (True, 3)]
    assert not list(tmp_path.rglob("*.jsonl"))         # one object rewritten whole: no append (S3 has none)


def test_crash_ledger_down_retries_and_says_so(tmp_path, monkeypatch):
    monkeypatch.setenv("V5_EVENTS_DIR", str(tmp_path / "ev"))
    monkeypatch.setattr(job_queue, "open_store", lambda url: (_ for _ in ()).throw(OSError("S3 unreachable")))
    assert job_queue.crash_loop("s3://nowhere/run") == (False, 0, "")
    assert "crash_ledger_unavailable" in "".join(p.read_text() for p in (tmp_path / "ev").glob("*.jsonl"))


def fake_slurm(nodes, main_nodes=""):
    calls = []

    def run(cmd, timeout=30):
        calls.append(" ".join(cmd))
        out = {"sinfo": "\n".join(f"{n}|{s}" for n, s in nodes.items()), "squeue": main_nodes,
               "scontrol": "gpu-1 gpu-2" if cmd[1:3] == ["show", "hostnames"] else ""}[cmd[0]]
        return job_queue.subprocess.CompletedProcess(cmd, 0, out, "")
    return run, calls


def test_hot_spare_is_named_even_when_main_run_nodes_are_busy(monkeypatch, tmp_path):
    """The main run on gpu-1,2 (busy) must not count as the spare: gpu-3 is named explicitly."""
    monkeypatch.setenv("V5_EVENTS_DIR", str(tmp_path))
    run, calls = fake_slurm({"gpu-1": "alloc", "gpu-2": "alloc", "gpu-3": "idle", "gpu-4": "idle~"}, "gpu-[1-2]")
    monkeypatch.setattr(job_queue, "_slurm", run)
    out = job_queue.keep_spare()
    assert out["ok"] and out["spares"] == ["gpu-3"] and out["powered_up"] == []
    assert "scontrol update SuspendExcNodes=gpu-3" in calls


def test_no_free_node_powers_one_up(monkeypatch, tmp_path):
    """The spare took over a failed node: nothing is free, so the next powered-off node is booted and named."""
    monkeypatch.setenv("V5_EVENTS_DIR", str(tmp_path))
    run, calls = fake_slurm({"gpu-1": "alloc", "gpu-2": "alloc", "gpu-3": "drain", "gpu-4": "idle~",
                             "gpu-5": "idle~"}, "gpu-[1-2]")
    monkeypatch.setattr(job_queue, "_slurm", run)
    out = job_queue.keep_spare()
    spare = "gpu-4"   # named once: pr-guard's hostname rule reads a literal after "nodename=" as a leaked host
    assert out["ok"] and out["powered_up"] == [spare]
    assert f"scontrol update nodename={spare} state=power_up" in calls
    assert f"scontrol update SuspendExcNodes={spare}" in calls


def test_spot_notice_from_drill_file(tmp_path, monkeypatch):
    f = tmp_path / "spot_notice"
    monkeypatch.setattr(job_queue, "NOTICE_CMD", None)
    monkeypatch.setattr(job_queue, "NOTICE_FILE", str(f))
    assert job_queue.spot_notice() == ""
    f.write_text("")
    assert job_queue.spot_notice() == "spot notice (drill)"


def test_spot_notice_from_command(monkeypatch):
    """On a cloud node a command (V5_SPOT_NOTICE_CMD) asks for the notice; empty output or an error = none."""
    monkeypatch.setattr(job_queue, "NOTICE_CMD", "echo 'terminate in 120 s'")
    assert job_queue.spot_notice() == "terminate in 120 s"
    monkeypatch.setattr(job_queue, "NOTICE_CMD", "exit 1")
    assert job_queue.spot_notice() == ""
    monkeypatch.setattr(job_queue, "NOTICE_CMD", "true")
    assert job_queue.spot_notice() == ""


def test_without_slurm_nothing_crashes(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("V5_EVENTS_DIR", str(tmp_path))
    monkeypatch.setattr(job_queue.shutil, "which", lambda name: None)
    assert job_queue.drain("drill_force_fail", "c1") is False      # reported as an event, not an exception
    assert job_queue.ask_jobs_to_save_and_stop("c1") == []
    assert job_queue.status() == 1 and "squeue is not available" in capsys.readouterr().out


def test_default_trainer_exists():
    assert os.path.exists(job_queue.TRAIN_SCRIPT), job_queue.TRAIN_SCRIPT


def test_every_cluster_path_exists():
    """/opt/v5 is the team folder in every container. A moved file must not leave a dangling path behind."""
    files = glob.glob(os.path.join(TEAM, "slurm", "*")) + \
        glob.glob(os.path.join(TEAM, "support", "simulation", "slurm-docker", "*")) + \
        [os.path.join(TEAM, "support", "simulation", "run_sim.py")]
    planned = {"slurm/node_suspend.sh", "slurm/node_resume.sh"}   # week 2, need the cloud
    missing = set()
    for f in files:
        for p in re.findall(r"/opt/v5/([\w./-]+\.(?:py|sh|sbatch|conf))", open(f).read()):
            if p not in planned and not os.path.exists(os.path.join(TEAM, p)):
                missing.add(f"{os.path.basename(f)}: /opt/v5/{p}")
    assert not missing, sorted(missing)


# ---- Team 05 main-run start mode ---------------------------------------------------------------
def write_manifest(run_root, path="main/step_0-e1", step=0):
    target = run_root / path / "MANIFEST.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({
        "step": step, "files": {}, "env": {}, "keys": {}, "world_size": 1,
        "state_digest": "digest", "probe_loss": {}, "frozen": {}, "tokens": 0, "next_batch": "batch-0",
    }))


def test_start_mode_distinguishes_fresh_commit_and_claim(tmp_path, monkeypatch):
    monkeypatch.setenv("V5_EVENTS_DIR", str(tmp_path / "events"))
    root = tmp_path / "store"
    root.mkdir()
    assert job_queue.start_mode(str(root), "r1", wait_s=0) == "fresh"
    assert not (root / "r1").exists()                 # a read-only check must not create the run

    st = job_queue.open_store(str(root / "r1"))
    st.put_json("latest.json", {"epoch": 1, "path": None, "step": None})
    assert job_queue.start_mode(str(root), "r1", wait_s=0) == "claimed_only"

    (root / "r1" / "commits.jsonl").write_text(
        '{"step": 0, "branch": "main", "path": "main/step_0-e1"}\n')
    write_manifest(root / "r1")
    assert job_queue.start_mode(str(root), "r1", wait_s=0) == "resume"
    (root / "r1" / "commits.jsonl").unlink()
    st.put_json("latest.json", {"epoch": 2, "branch": "main", "path": "main/step_0-e1", "step": 0})
    assert job_queue.start_mode(str(root), "r1", wait_s=0) == "resume"
    assert "job.start_mode" in "".join(p.read_text() for p in (tmp_path / "events").glob("*.jsonl"))


def test_start_mode_rejects_malformed_commit_history(tmp_path):
    root = tmp_path / "store"
    run = root / "r1"
    run.mkdir(parents=True)
    (run / "commits.jsonl").write_text("not-json\n")
    with pytest.raises(OSError, match="invalid JSON"):
        job_queue.start_mode(str(root), "r1", tries=1, wait_s=0)
    (run / "commits.jsonl").write_text('{"step": 0, "path": "main/step_0-e1"}\n')
    with pytest.raises(OSError, match="branch"):
        job_queue.start_mode(str(root), "r1", tries=1, wait_s=0)
    (run / "commits.jsonl").write_text(
        '{"step": 0, "branch": "main", "path": "main/missing"}\n')
    (run / "latest.json").write_text('{"epoch": 1, "step": 0, "branch": "main", "path": "main/missing"}')
    with pytest.raises(OSError, match="missing main/missing/MANIFEST.json"):
        job_queue.start_mode(str(root), "r1", tries=1, wait_s=0)
    (run / "commits.jsonl").write_text(
        '{"step": 0, "branch": "main", "path": "../outside"}\n')
    with pytest.raises(OSError, match="normalized relative"):
        job_queue.start_mode(str(root), "r1", tries=1, wait_s=0)
    (run / "commits.jsonl").unlink()
    (run / "latest.json").write_text('{"epoch": null, "path": null}')
    with pytest.raises(OSError, match="epoch"):
        job_queue.start_mode(str(root), "r1", tries=1, wait_s=0)


def test_start_mode_holds_commit_history_without_latest(tmp_path):
    """Restore would find no candidate here (Checkpointer.candidates() needs latest.json), so start-mode must not
    answer resume: it raises, and mainrun.sbatch holds."""
    root = tmp_path / "store"
    run = root / "r1"
    run.mkdir(parents=True)
    (run / "commits.jsonl").write_text('{"step": 0, "branch": "main", "path": "main/step_0-e1"}\n')
    write_manifest(run)
    with pytest.raises(OSError, match="latest.json is missing"):
        job_queue.start_mode(str(root), "r1", tries=1, wait_s=0)


def test_candidate_rule_is_shared_by_start_mode_and_restore():
    commits = [{"step": s, "branch": "main", "path": f"main/step_{s}-e1"} for s in (0, 50, 100)]
    claim = {"epoch": 1, "path": None, "step": None}
    newest = dict(commits[1], epoch=2)
    assert pick_candidates(commits, None) == []                                   # no latest.json
    assert pick_candidates([], None) == []
    assert pick_candidates([], claim) == []                                       # a claim and nothing committed
    assert pick_candidates(commits, claim) == commits[::-1]                       # a claim: history, newest first
    assert pick_candidates(commits, newest) == [newest, commits[2], commits[0]]   # latest.json first, once
    assert pick_candidates(commits, newest, from_step=50) == [commits[1]]         # rollback ignores latest.json
    assert pick_candidates(commits, None, from_step=50) == [commits[1]]
    assert pick_candidates(commits, newest, from_step=7) == []


def test_start_mode_fails_closed_without_store(tmp_path):
    root = tmp_path / "not-mounted"
    with pytest.raises(OSError, match="does not exist"):
        job_queue.start_mode(str(root), "r1", tries=1, wait_s=0)
    assert not root.exists()
    with pytest.raises(ValueError, match="run ID"):
        job_queue.start_mode(str(tmp_path), "../other", tries=1, wait_s=0)


def test_start_mode_fails_closed_on_s3_error(monkeypatch):
    class Denied:
        kind = "s3"

        def list(self, prefix=""):
            raise PermissionError("AccessDenied")

    monkeypatch.setattr(job_queue, "open_store", lambda url: Denied())
    monkeypatch.setattr(job_queue.time, "sleep", lambda seconds: None)
    with pytest.raises(OSError, match="after 3 tries"):
        job_queue.start_mode("s3://bucket/ckpt", "r1")


def test_start_mode_cli_reports_failure(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("V5_EVENTS_DIR", str(tmp_path / "events"))
    monkeypatch.setattr(job_queue.time, "sleep", lambda seconds: None)
    rc = job_queue.main(["start-mode", "--remote-root", str(tmp_path / "gone"), "--run-id", "r1"])
    assert rc == 3
    assert "cannot read the checkpoint store" in capsys.readouterr().err


# ---- mainrun.sbatch command construction -------------------------------------------------------
REQUIRED_ARGS = (
    "--config=cfg.yaml",
    "--runtime=runtime.yaml",
    "--resolution=resolution.yaml",
    "--tokenizer-release=v1",
    "--tokenizer=tokenizer.json",
    "--byte-table=bytes.json",
    "--train-data=train.jsonl",
    "--heldout-data=heldout.jsonl",
    "--heldout-sources=heldout-sources.json",
    "--heldout-sha256=heldout.sha256",
    "--heldout-report=heldout-report.json",
    "--eval-batch-tokens=64",
    "--seed=7",
)


def run_mainrun(tmp_path, env=None, args_lines=None, sysmon=None):
    """Run mainrun.sbatch with fake Slurm commands; return process and the fake srun record.
    The system sampler is off (V5_SYSMON=0) unless the test turns it on; `sysmon` is the script to start instead of the real one."""
    env = dict(env or {})
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    scontrol = bin_dir / "scontrol"
    scontrol.write_text('#!/bin/bash\n[[ "$1 $2" == "show hostnames" ]] && echo node1\nexit 0\n')
    srun = bin_dir / "srun"
    record = tmp_path / "srun.json"
    srun.write_text(
        f"#!{sys.executable}\nimport json, os, sys\n"
        f"json.dump({{'argv': sys.argv[1:], 'env': dict(os.environ)}}, open({str(record)!r}, 'w'))\n"
    )
    for path in (scontrol, srun):
        path.chmod(0o755)

    script_text = open(os.path.join(TEAM, "slurm", "mainrun.sbatch")).read()
    script_text = script_text.replace("/opt/venv/bin/python", sys.executable).replace("/opt/v5", os.path.abspath(TEAM))
    if sysmon:
        script_text = script_text.replace(os.path.join(os.path.abspath(TEAM), "metrics", "sysmon.py"), str(sysmon))
    script = tmp_path / "mainrun.sbatch"
    script.write_text(script_text)

    trainer_dir = tmp_path / "trainer"
    trainer_dir.mkdir(exist_ok=True)
    trainer = trainer_dir / "train_week2.py"
    trainer.write_text("")
    args_file = tmp_path / "mainrun.args"
    lines = REQUIRED_ARGS if args_lines is None else args_lines
    args_file.write_text("# Team 05 reviewed inputs\n\n" + "\n".join(lines) + "\n")
    store = tmp_path / "store"
    store.mkdir(exist_ok=True)
    out = tmp_path / "out"
    base = {
        "PATH": f"{bin_dir}:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "RUN_ID": "r1",
        "SLURM_JOB_ID": "42",
        "SLURM_RESTART_COUNT": "1",
        "SLURM_JOB_NODELIST": "node1",
        "SLURM_NTASKS": "1",
        "SLURM_NTASKS_PER_NODE": "1",
        "SLURM_JOB_NUM_NODES": "1",
        "SLURM_GPUS_ON_NODE": "8",
        "V5_TRAIN_SCRIPT": str(trainer),
        "V5_TRAIN_ARGS_FILE": str(args_file),
        "V5_REMOTE_ROOT": str(store),
        "V5_OUT_ROOT": str(out),
        "V5_EVENTS_DIR": str(tmp_path / "events"),
        "V5_RUNS_DIR": str(tmp_path / "runs"),
        "V5_DRILL_DIR": str(tmp_path / "must-not-reach-production"),
        "V5_TEST_CRASH_BEFORE_SEAL": "1",
        "V5_DEVICE": "cpu",
        "INTERVAL_S": "8",
        "WATCHDOG_S": "20",
        "V5_SYSMON": "0",
        "TOKENIZER_SHA": "a" * 64,
        "DICTIONARY_SHA": "b" * 64,
    }
    base.update(env)
    base = {key: value for key, value in base.items() if value is not None}
    if record.exists():
        record.unlink()
    process = subprocess.run(["bash", str(script)], env=base, capture_output=True, text=True, timeout=60)
    got = json.loads(record.read_text()) if record.exists() else {"argv": [], "env": {}}
    return process, got


def trainer_args(got):
    index = next(i for i, arg in enumerate(got["argv"])
                 if arg.endswith("train_week2.py") or arg.endswith("/support/simulation/trainer/train.py"))
    return got["argv"][index + 1:]


def test_mainrun_defaults_to_team05_fresh_start(tmp_path):
    process, got = run_mainrun(tmp_path)
    assert process.returncode == 0, process.stderr
    args = trainer_args(got)
    attempt = tmp_path / "out" / "r1" / "42.1"
    assert args[:len(REQUIRED_ARGS)] == list(REQUIRED_ARGS)
    assert args[-1] == "--checkpoint-at-start"
    assert args[args.index("--checkpoint-store") + 1] == str(tmp_path / "store")
    assert args[args.index("--device") + 1] == "cuda"
    assert args[args.index("--checkpoint-interval-s") + 1] == "600"
    assert args[args.index("--watchdog-s") + 1] == "600"
    assert args[args.index("--out") + 1] == str(attempt / "train")
    assert not (attempt / "train").exists()
    assert got["env"]["TORCH_NCCL_DEBUG_INFO_TEMP_FILE"] == str(attempt / "nccl_trace" / "rank_")
    assert (attempt / "nccl_trace").is_dir()
    assert "V5_DRILL_DIR" not in got["env"]
    assert "V5_TEST_CRASH_BEFORE_SEAL" not in got["env"]
    assert got["env"]["V5_REMOTE_ROOT"] == str(tmp_path / "store")
    assert "--gpus-per-task=1" in got["argv"]
    assert not {"--step-sleep", "--drill-dir", "--remote-root", "--local-root", "--steps", "--interval-s"} & set(args)


def test_mainrun_resumes_committed_history(tmp_path):
    run = tmp_path / "store" / "r1"
    run.mkdir(parents=True)
    (run / "latest.json").write_text('{"epoch": 2, "path": null, "step": 0}')
    (run / "commits.jsonl").write_text(
        '{"step": 0, "branch": "main", "path": "main/step_0-e1"}\n')
    write_manifest(run)
    process, got = run_mainrun(tmp_path)
    assert process.returncode == 0, process.stderr
    args = trainer_args(got)
    assert "--resume-committed" in args
    assert "--checkpoint-at-start" not in args


def claim_only(tmp_path, job="7"):
    """A run with a claim and no commit, claimed by Slurm job `job` (None: latest.json has no job field)."""
    run = tmp_path / "store" / "r1"
    run.mkdir(parents=True, exist_ok=True)
    claim = {"epoch": 1, "path": None, "step": None}
    if job is not None:
        claim["job"] = job
    (run / "latest.json").write_text(json.dumps(claim))


def fake_sacct(tmp_path, stdout="", returncode=0, stderr=""):
    """A sacct on PATH for run_mainrun (its bin dir is tmp_path/bin). Records the arguments it was called with."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    sacct = bin_dir / "sacct"
    sacct.write_text(f"#!{sys.executable}\nimport sys\nopen({str(tmp_path / 'sacct.args')!r}, 'w').write(' '.join(sys.argv[1:]))\n"
                     f"sys.stdout.write({stdout!r})\nsys.stderr.write({stderr!r})\nsys.exit({returncode})\n")
    sacct.chmod(0o755)


def test_mainrun_holds_claim_without_commit(tmp_path):
    """No sacct on the node: the earlier job is not confirmed ended. The job holds and says so."""
    claim_only(tmp_path)
    process, got = run_mainrun(tmp_path)
    assert process.returncode == 78 and got["argv"] == []
    assert "claim but no committed checkpoint" in process.stderr
    assert "not confirmed ended" in process.stderr and "confirm in sacct that it has ended" in process.stderr
    assert "then release the job" in process.stderr and "nothing was committed" in process.stderr
    assert "new RUN_ID" not in process.stderr and "--recover-precommit" not in process.stderr


@pytest.mark.parametrize("state", ["RUNNING", "PENDING", "REQUEUED", "SUSPENDED", "COMPLETING", "CONFIGURING", "WEIRD"])
def test_claimed_only_with_an_active_or_unknown_job_is_not_confirmed(tmp_path, state):
    claim_only(tmp_path, job="7")
    fake_sacct(tmp_path, f"7|{state}\n")
    process, got = run_mainrun(tmp_path)
    assert process.returncode == 78 and got["argv"] == []
    assert f"job 7 is not confirmed ended (sacct state {state})" in process.stderr
    assert (tmp_path / "sacct.args").read_text() == "-j 7 -X -n -P -o JobID,State"


@pytest.mark.parametrize("state", ["COMPLETED", "FAILED", "CANCELLED by 1000", "TIMEOUT", "NODE_FAIL",
                                   "OUT_OF_MEMORY", "BOOT_FAIL", "DEADLINE", "PREEMPTED"])
def test_claimed_only_with_an_ended_job_starts_over_with_checkpoint_at_start(tmp_path, state):
    """The earlier job ended (sacct): the claim is dead. The trainer starts over (#826) with --checkpoint-at-start
    and none of the committed-resume flags, in a new --out."""
    claim_only(tmp_path, job="7")
    fake_sacct(tmp_path, f"7|{state}\n")
    process, got = run_mainrun(tmp_path)
    assert process.returncode == 0, process.stderr
    args = trainer_args(got)
    assert args[-1] == "--checkpoint-at-start"
    assert "--resume-committed" not in args and "--resume" not in args
    assert args[:len(REQUIRED_ARGS)] == list(REQUIRED_ARGS)
    assert args[args.index("--out") + 1] == str(tmp_path / "out" / "r1" / "42.1" / "train")
    assert f"job 7 has ended (sacct state {state.split()[0]})" in process.stderr
    assert "starting over with --checkpoint-at-start" in process.stderr
    assert "V5 HELD" not in process.stderr and held_events(tmp_path) == []
    assert (tmp_path / "sacct.args").read_text() == "-j 7 -X -n -P -o JobID,State"


def test_a_commit_in_the_store_never_takes_the_claimed_only_route(tmp_path):
    """A run with a committed checkpoint resumes, whatever sacct says about the job in latest.json. The launcher
    does not pass --checkpoint-at-start and does not even ask sacct. (If a commit lands after this check, the
    trainer itself refuses --checkpoint-at-start and exits 78 with "use --resume-committed", #826.)"""
    run = tmp_path / "store" / "r1"
    run.mkdir(parents=True)
    (run / "latest.json").write_text('{"epoch": 2, "branch": "main", "path": "main/step_0-e1", "step": 0, "job": "7"}')
    (run / "commits.jsonl").write_text('{"step": 0, "branch": "main", "path": "main/step_0-e1"}\n')
    write_manifest(run)
    fake_sacct(tmp_path, "7|COMPLETED\n")
    process, got = run_mainrun(tmp_path)
    assert process.returncode == 0, process.stderr
    assert "--resume-committed" in trainer_args(got) and "--checkpoint-at-start" not in trainer_args(got)
    assert not (tmp_path / "sacct.args").exists()


def test_claimed_only_checks_the_newest_row_of_a_requeued_job(tmp_path):
    """sacct normally prints only the newest record of a requeued job. If it prints several, the last one counts."""
    claim_only(tmp_path, job="7")
    fake_sacct(tmp_path, "7|REQUEUED\n7|REQUEUED\n7|FAILED\n")
    process, got = run_mainrun(tmp_path)
    assert process.returncode == 0 and trainer_args(got)[-1] == "--checkpoint-at-start"
    assert "job 7 has ended (sacct state FAILED)" in process.stderr
    fake_sacct(tmp_path, "7|REQUEUED\n7|FAILED\n7|REQUEUED\n")
    process, got = run_mainrun(tmp_path)
    assert process.returncode == 78 and got["argv"] == []
    assert "job 7 is not confirmed ended (sacct state REQUEUED)" in process.stderr


def test_claimed_only_claim_made_by_this_job_counts_as_ended(tmp_path):
    """A requeue of the same job (SLURM_JOB_ID 42): its earlier restart has stopped. sacct is not even asked, and
    the job starts over with --checkpoint-at-start."""
    claim_only(tmp_path, job="42")
    fake_sacct(tmp_path, "42|RUNNING\n")
    process, got = run_mainrun(tmp_path)
    assert process.returncode == 0, process.stderr
    assert trainer_args(got)[-1] == "--checkpoint-at-start" and "--resume-committed" not in trainer_args(got)
    assert "the claim was made by this job (42)" in process.stderr
    assert not (tmp_path / "sacct.args").exists()


@pytest.mark.parametrize("job", [None, "", "abc", "12_3", "7; rm -rf /", 7])
def test_claimed_only_without_a_usable_job_in_latest_json_is_not_confirmed(tmp_path, job):
    claim_only(tmp_path, job=job)
    fake_sacct(tmp_path, "7|COMPLETED\n")
    process, got = run_mainrun(tmp_path)
    assert process.returncode == 78 and got["argv"] == []
    assert "latest.json names no Slurm job" in process.stderr and "not confirmed ended" in process.stderr
    assert not (tmp_path / "sacct.args").exists()


@pytest.mark.parametrize("stdout, returncode, message", [
    ("", 0, "sacct has no record of job 7"),
    ("8|COMPLETED\n", 0, "sacct has no record of job 7"),
    ("7.batch|COMPLETED\n", 0, "sacct has no record of job 7"),
    ("", 1, "sacct failed for job 7: slurmdbd down"),
])
def test_claimed_only_when_sacct_cannot_say_is_not_confirmed(tmp_path, stdout, returncode, message):
    claim_only(tmp_path, job="7")
    fake_sacct(tmp_path, stdout, returncode, stderr="slurmdbd down" if returncode else "")
    process, got = run_mainrun(tmp_path)
    assert process.returncode == 78 and got["argv"] == []
    assert message in process.stderr and "not confirmed ended" in process.stderr


def test_claimed_only_when_claim_owner_dies_without_output_still_holds_with_a_reason(tmp_path):
    """claim-owner crashes before it prints (a Python error, a missing module): the hold must not say '()'."""
    claim_only(tmp_path, job="7")
    crash = tmp_path / "crash"
    crash.mkdir()
    (crash / "sitecustomize.py").write_text(
        "import os, sys\nif 'claim-owner' in sys.argv:\n    sys.stderr.write('boom\\n')\n    os._exit(1)\n")
    process, got = run_mainrun(tmp_path, env={"PYTHONPATH": str(crash)})
    assert process.returncode == 78 and got["argv"] == []
    assert "not confirmed ended (no answer from claim-owner)" in process.stderr
    assert "()" not in process.stderr


def test_claimed_only_hold_sends_the_job_held_event_with_the_sacct_state(tmp_path):
    claim_only(tmp_path, job="7")
    fake_sacct(tmp_path, "7|RUNNING\n")
    process, _ = run_mainrun(tmp_path)
    assert process.returncode == 78
    events = held_events(tmp_path)
    assert len(events) == 1 and events[0]["cause"] == "startup_check_failed"
    assert "job 7 is not confirmed ended (sacct state RUNNING)" in events[0]["detail"]


def test_claim_owner_command_exit_codes(tmp_path, monkeypatch, capsys):
    run = tmp_path / "store" / "r1"
    run.mkdir(parents=True)
    (run / "latest.json").write_text(json.dumps({"epoch": 1, "path": None, "step": None, "job": "7"}))
    args = ["claim-owner", "--remote-root", str(tmp_path / "store"), "--run-id", "r1"]

    class Done:
        returncode, stderr = 0, ""
        stdout = "7|COMPLETED\n"

    monkeypatch.setattr(job_queue, "_slurm", lambda cmd, timeout=30: Done())
    assert job_queue.main(args) == 0
    assert "job 7 has ended (sacct state COMPLETED)" in capsys.readouterr().out
    Done.stdout = "7|RUNNING\n"
    assert job_queue.main(args) == 3
    monkeypatch.setattr(job_queue, "_slurm", lambda cmd, timeout=30: None)
    assert job_queue.main(args) == 3
    assert job_queue.main(["claim-owner", "--remote-root", str(tmp_path / "missing"), "--run-id", "r1"]) == 3
    assert job_queue.main(["claim-owner", "--remote-root", str(tmp_path / "store"), "--run-id", "bad id"]) == 3


MIXTURE_ARGS = tuple(a for a in REQUIRED_ARGS if not a.startswith("--train-data=")) + (
    "--mixture-config=stage1.yaml", "--leak-check=leak_summary.json")


def test_mainrun_accepts_the_production_loader(tmp_path):
    """Team 6's MixtureLoader is the production data path (--mixture-config with --leak-check, train_week2.py)."""
    process, got = run_mainrun(tmp_path, args_lines=MIXTURE_ARGS)
    assert process.returncode == 0, process.stderr
    args = trainer_args(got)
    assert "--mixture-config=stage1.yaml" in args and "--leak-check=leak_summary.json" in args
    assert not any(a.startswith("--train-data") for a in args)


def test_mainrun_accepts_the_dictionary_byte_table_inputs(tmp_path):
    """The final dictionary's byte table is a folder with a duplicate_rows.tsv (train_week2.py --duplicate-rows)."""
    process, got = run_mainrun(tmp_path, args_lines=MIXTURE_ARGS + ("--duplicate-rows=duplicate_rows.tsv",))
    assert process.returncode == 0, process.stderr
    assert "--duplicate-rows=duplicate_rows.tsv" in trainer_args(got)


def test_mainrun_requires_exactly_one_data_source(tmp_path):
    cases = [
        ("both", REQUIRED_ARGS + ("--mixture-config=stage1.yaml", "--leak-check=leak_summary.json"),
         "exactly one of --train-data and --mixture-config"),
        ("neither", tuple(a for a in REQUIRED_ARGS if not a.startswith("--train-data=")),
         "exactly one of --train-data and --mixture-config"),
        ("no-leak-check", MIXTURE_ARGS[:-1], "--mixture-config needs --leak-check"),
        ("leak-check-alone", REQUIRED_ARGS + ("--leak-check=leak_summary.json",),
         "--leak-check goes with --mixture-config"),
    ]
    for name, args, message in cases:
        case = tmp_path / name
        case.mkdir()
        process, got = run_mainrun(case, args_lines=args)
        assert process.returncode == 78 and got["argv"] == [], (name, process.stderr)
        assert message in process.stderr, (name, process.stderr)


def test_mainrun_enforces_the_production_pins(tmp_path):
    """ckpt.check_pins runs only with V5_PRODUCTION=1 and needs TOKENIZER_SHA and DICTIONARY_SHA as full sha256
    values (TSAI, 6 Dec). The launcher sets the switch and holds when a pin is missing or short."""
    ok = tmp_path / "ok"
    ok.mkdir()
    process, got = run_mainrun(ok)
    assert process.returncode == 0, process.stderr
    assert got["env"]["V5_PRODUCTION"] == "1"
    assert got["env"]["TOKENIZER_SHA"] == "a" * 64 and got["env"]["DICTIONARY_SHA"] == "b" * 64
    cases = [
        ("no-tokenizer", {"TOKENIZER_SHA": None}, "TOKENIZER_SHA"),
        ("no-dictionary", {"DICTIONARY_SHA": None}, "DICTIONARY_SHA"),
        ("short-tokenizer", {"TOKENIZER_SHA": "e6b93a93"}, "TOKENIZER_SHA"),
        ("upper-dictionary", {"DICTIONARY_SHA": "B" * 64}, "DICTIONARY_SHA"),
    ]
    for name, env, message in cases:
        case = tmp_path / name
        case.mkdir()
        process, got = run_mainrun(case, env)
        assert process.returncode == 78 and got["argv"] == [], (name, process.stderr)
        assert message in process.stderr and "full sha256" in process.stderr, (name, process.stderr)


def test_mainrun_rejects_incomplete_or_unsafe_commands(tmp_path):
    cases = [
        ({"SLURM_NTASKS": "2"}, None, "requires exactly one task"),
        ({"SLURM_JOB_NUM_NODES": "2"}, None, "requires exactly one node"),
        ({"SLURM_GPUS_ON_NODE": "2"}, None, "must allocate all 8 GPUs"),
        ({"V5_TRAIN_SCRIPT": "/tmp/not-the-trainer.py"}, None, "must name Team 05's train_week2.py"),
        ({"V5_TRAIN_ARGS_FILE": "/tmp/missing.args"}, None, "readable main-run argument file"),
        ({"V5_OUT_ROOT": "relative/out"}, None, "must be absolute"),
        ({}, REQUIRED_ARGS[:-1], "needs explicit values for: --seed"),
        ({}, tuple(a for a in REQUIRED_ARGS if not a.startswith("--eval-batch-tokens=")),
         "needs explicit values for: --eval-batch-tokens"),
        ({}, REQUIRED_ARGS + ("--eval-batch-tokens=128",), "sets --eval-batch-tokens more than once"),
        ({}, REQUIRED_ARGS + ("--seed=8",), "sets --seed more than once"),
        ({}, REQUIRED_ARGS + ("--seed",), "sets --seed more than once"),
        ({}, REQUIRED_ARGS + ("--seed=",), "sets --seed more than once"),
        ({}, REQUIRED_ARGS + ("--out=/tmp/other",), "may not override mainrun.sbatch's --out"),
        ({}, REQUIRED_ARGS + ("--resume-c",), "may not override mainrun.sbatch's --resume-committed"),
        ({}, REQUIRED_ARGS + ("--see=8",), "abbreviates reviewed option --seed"),
        ({}, REQUIRED_ARGS + ("--log=writer:make",), "abbreviates reviewed option --logger-factory"),
        ({}, REQUIRED_ARGS + ("--unknown=x",), "is not an approved train_week2.py main-run option"),
        ({}, REQUIRED_ARGS + ("--stop-after=1",), "main runs do not support --stop-after"),
        ({}, REQUIRED_ARGS + ("--lr",), "--lr requires a non-empty --option=value argument"),
        ({}, REQUIRED_ARGS + ("--lr=0.1", "--lr=0.2"), "sets --lr more than once"),
        ({}, REQUIRED_ARGS + ("--consolidate-step-checks=true",), "is a bare switch and does not take a value"),
        ({}, REQUIRED_ARGS + ("--consolidate-step-checks", "--no-consolidate-step-checks"),
         "choose only one of --consolidate-step-checks and --no-consolidate-step-checks"),
        ({"TRAIN_EXTRA": "--config=other.yaml"}, None, "TRAIN_EXTRA is simulation-only"),
        ({"TRAIN_EXTRA": "--from-step 10 --skip 2 --branch b1"}, None, "TRAIN_EXTRA is simulation-only"),
        ({"V5_TRAINER": "sim"}, None, "also requires V5_SIMULATION=1"),
        ({"V5_TRAINER": "other"}, None, "must be week2 or sim"),
        ({"RUN_ID": "../other"}, None, "RUN_ID must begin with a letter or digit"),
    ]
    for index, (env, args, message) in enumerate(cases):
        case = tmp_path / str(index)
        case.mkdir()
        process, got = run_mainrun(case, env, args)
        assert process.returncode == 78 and got["argv"] == [], (index, process.stderr)
        assert message in process.stderr, (index, process.stderr)


def held_events(tmp_path):
    return [json.loads(line) for f in sorted((tmp_path / "events").glob("*.jsonl"))
            for line in f.read_text().splitlines() if '"job.held"' in line]


def test_mainrun_startup_hold_sends_job_held_event(tmp_path):
    """Q-02 counts job.held. A startup check that holds the job (exit 78) must send it, with the reason."""
    cases = [
        ("a", {"SLURM_NTASKS": "2"}, "requires exactly one task"),
        ("b", {"TRAIN_EXTRA": "--from-step 10 --skip 2 --branch b1"}, "TRAIN_EXTRA is simulation-only"),
        ("c", {"V5_REMOTE_ROOT": str(tmp_path / "not-mounted")}, "cannot determine the start mode"),
    ]
    for name, env, message in cases:
        case = tmp_path / name
        case.mkdir()
        process, got = run_mainrun(case, env)
        assert process.returncode == 78 and got["argv"] == [], (name, process.stderr)
        events = held_events(case)
        assert len(events) == 1, (name, events)
        assert events[0]["cause"] == "startup_check_failed" and events[0]["severity"] == "high"
        assert message in events[0]["detail"] and events[0]["run_id"] == "r1" and events[0]["job_id"] == "42"
    claim = tmp_path / "d"
    claim.mkdir()
    run = claim / "store" / "r1"
    run.mkdir(parents=True)
    (run / "latest.json").write_text('{"epoch": 1, "path": null, "step": null}')
    process, _ = run_mainrun(claim)
    assert process.returncode == 78
    assert "claim but no committed checkpoint" in held_events(claim)[0]["detail"]


def test_mainrun_hold_event_failure_keeps_exit_78(tmp_path):
    not_a_dir = tmp_path / "events-file"
    not_a_dir.write_text("")
    process, _ = run_mainrun(tmp_path, {"SLURM_NTASKS": "2", "V5_EVENTS_DIR": str(not_a_dir)})
    assert process.returncode == 78
    assert "requires exactly one task" in process.stderr


def test_hold_event_cli_records_one_job_held(tmp_path, monkeypatch):
    monkeypatch.setenv("V5_EVENTS_DIR", str(tmp_path / "events"))
    assert job_queue.main(["hold-event", "--reason", "V5 test reason"]) == 0
    events = held_events(tmp_path)
    assert [e["detail"] for e in events] == ["V5 test reason"]
    assert job_queue.lookup("startup_check_failed")["alert"] == "Q-02"


def test_mainrun_holds_when_store_root_is_missing(tmp_path):
    missing = tmp_path / "not-mounted"
    process, got = run_mainrun(tmp_path, {"V5_REMOTE_ROOT": str(missing)})
    assert process.returncode == 78 and got["argv"] == []
    assert "cannot determine the start mode" in process.stderr
    assert not missing.exists()


def test_mainrun_simulation_keeps_legacy_flags(tmp_path):
    process, got = run_mainrun(
        tmp_path,
        {"V5_TRAINER": "sim", "V5_SIMULATION": "1",
         "V5_TRAIN_ARGS_FILE": None, "STEPS": "10", "INTERVAL_S": "8", "STEP_SLEEP": "0.05",
         "TRAIN_EXTRA": "--from-step 3 --skip 5 --branch b1"},
    )
    assert process.returncode == 0, process.stderr
    args = trainer_args(got)
    assert args == [
        "--run-id", "r1", "--remote-root", str(tmp_path / "store"), "--local-root", "/nvme/ckpt",
        "--steps", "10", "--interval-s", "8", "--watchdog-s", "20", "--step-sleep", "0.05",
        "--drill-dir", str(tmp_path / "must-not-reach-production"),
        "--from-step", "3", "--skip", "5", "--branch", "b1",
    ]
    assert got["env"]["V5_DRILL_DIR"] == str(tmp_path / "must-not-reach-production")
    assert "V5_TRAIN_SCRIPT" not in got["env"]


# ---- the system sampler (metrics/sysmon.py) started by mainrun.sbatch --------------------------
def fake_sysmon(tmp_path, exit_code=None, lifetime=2):
    """A stand-in for sysmon.py: records how it was started, says hello, then lives `lifetime` s (or exits with exit_code)."""
    record = tmp_path / "sysmon.json"
    script = tmp_path / "fake_sysmon.py"
    script.write_text(
        "import json, os, signal, sys, time\n"
        f"json.dump({{'argv': sys.argv[1:], 'pid': os.getpid(),"
        " 'usr1_ignored': signal.getsignal(signal.SIGUSR1) == signal.SIG_IGN},"
        f" open({str(record)!r}, 'w'))\n"
        "print('fake sysmon says hello', flush=True)\n"
        + (f"sys.exit({exit_code})\n" if exit_code is not None else f"time.sleep({lifetime})\n")
    )
    return script, record


def sysmon_start(tmp_path, env=None, exit_code=None, lifetime=2, **kw):
    """Run mainrun.sbatch with the sampler on; returns the process, the fake srun record, and what the sampler recorded."""
    script, record = fake_sysmon(tmp_path, exit_code, lifetime)
    settings = {"V5_SYSMON": None, "V5_SYSMON_OUT_DIR": str(tmp_path / "sys")}
    settings.update(env or {})
    process, got = run_mainrun(tmp_path, settings, sysmon=script, **kw)
    for _ in range(100):                                    # the sampler is a background process: give it a moment
        if record.exists() and record.read_text().endswith("}"):
            break
        time.sleep(0.05)
    return process, got, (json.loads(record.read_text()) if record.exists() else None)


def option(argv, name):
    return argv[argv.index(name) + 1]


def test_mainrun_starts_the_sampler_by_default(tmp_path):
    process, got, sampler = sysmon_start(tmp_path)
    assert process.returncode == 0, process.stderr
    assert sampler is not None, "the sampler was not started"
    argv = sampler["argv"]
    assert option(argv, "--run-id") == "r1"
    assert option(argv, "--events") == str(tmp_path / "events")
    assert option(argv, "--out") == str(tmp_path / "sys" / "r1-node0.jsonl")
    assert option(argv, "--node-index") == "0"
    assert option(argv, "--disk-path") == "/nvme"
    assert option(argv, "--interval-s") == "10"
    assert sampler["usr1_ignored"], "a save-and-stop signal for the job must not end the sampler"
    assert "V5 sysmon: started" in process.stderr
    assert trainer_args(got)[:len(REQUIRED_ARGS)] == list(REQUIRED_ARGS)      # the trainer command is unchanged
    assert trainer_args(got)[-1] == "--checkpoint-at-start"


def test_mainrun_sampler_settings_and_its_log(tmp_path):
    process, _, sampler = sysmon_start(tmp_path, {"SLURM_NODEID": "2", "V5_SYSMON_INTERVAL_S": "5",
                                                  "V5_SYSMON_DISK": "/data"})
    assert process.returncode == 0, process.stderr
    argv = sampler["argv"]
    assert option(argv, "--out") == str(tmp_path / "sys" / "r1-node2.jsonl") and option(argv, "--node-index") == "2"
    assert option(argv, "--interval-s") == "5" and option(argv, "--disk-path") == "/data"
    log = tmp_path / "sys" / "sysmon-r1-job42.log"                            # its output goes here, not to the job log
    for _ in range(100):
        if log.exists() and log.read_text():
            break
        time.sleep(0.05)
    assert "fake sysmon says hello" in log.read_text()
    assert "fake sysmon says hello" not in process.stdout + process.stderr


def test_mainrun_sampler_is_off_with_v5_sysmon_0(tmp_path):
    process, got, sampler = sysmon_start(tmp_path, {"V5_SYSMON": "0"})
    time.sleep(0.5)
    assert process.returncode == 0, process.stderr
    assert sampler is None and not (tmp_path / "sys").exists() and "sysmon" not in process.stderr
    assert trainer_args(got)                                                  # the trainer still started


@pytest.mark.parametrize("what", ["exits at once", "script is missing", "cannot create its folder"])
def test_a_sampler_failure_never_changes_the_job(tmp_path, what):
    env, kw = {}, {}
    if what == "exits at once":
        kw["exit_code"] = 3
    elif what == "cannot create its folder":
        (tmp_path / "afile").write_text("")
        env["V5_SYSMON_OUT_DIR"] = str(tmp_path / "afile" / "sub")
    process, got, sampler = sysmon_start(tmp_path, env, **kw)
    if what == "script is missing":
        process, got = run_mainrun(tmp_path, {"V5_SYSMON": None, "V5_SYSMON_OUT_DIR": str(tmp_path / "sys")},
                                   sysmon=tmp_path / "does_not_exist.py")
    assert process.returncode == 0, process.stderr                            # the trainer's exit code, untouched
    assert trainer_args(got)[-1] == "--checkpoint-at-start"
    if what == "cannot create its folder":
        assert sampler is None and "cannot create" in process.stderr


@pytest.mark.skipif(not shutil.which("setpriv"), reason="setpriv (util-linux) is not installed")
def test_the_sampler_ends_with_the_job_even_where_slurm_does_not_clean_up(tmp_path):
    """The Docker test cluster tracks processes with linuxproc: a requeued job left its sampler running next to the next
    attempt's, and both wrote the same rows. The wrapper (this script after exec) ending must end the sampler."""
    process, _, sampler = sysmon_start(tmp_path, lifetime=60)
    assert process.returncode == 0, process.stderr
    pid = sampler["pid"]
    for _ in range(100):                                    # the kernel sends SIGTERM when the wrapper exits
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.05)
    else:
        os.kill(pid, signal.SIGKILL)
        pytest.fail("the sampler outlived the job")


def test_a_held_job_gets_no_sampler(tmp_path):
    process, _, sampler = sysmon_start(tmp_path, args_lines=REQUIRED_ARGS[:-1])    # no --seed: the job holds
    time.sleep(0.5)
    assert process.returncode == 78
    assert sampler is None


def test_the_simulation_trainer_gets_the_sampler_too(tmp_path):
    process, _, sampler = sysmon_start(tmp_path, {"V5_TRAINER": "sim", "V5_SIMULATION": "1", "V5_TRAIN_ARGS_FILE": None,
                                                  "STEPS": "10"})
    assert process.returncode == 0, process.stderr
    assert sampler is not None and option(sampler["argv"], "--run-id") == "r1"


@pytest.mark.parametrize("module,words", [("psutil", "psutil is not installed"), ("pynvml", "nvidia-ml-py is not installed")])
def test_a_missing_package_is_said_in_the_job_log_and_the_sampler_still_starts(tmp_path, module, words):
    """A missing package leaves rows out and H-25 does not alert on it: say both where the operator looks (the job log)."""
    shadow = tmp_path / "shadow"
    shadow.mkdir()
    (shadow / f"{module}.py").write_text(f"raise ImportError('{module} is not installed here')\n")
    process, _, sampler = sysmon_start(tmp_path, {"PYTHONPATH": str(shadow)})
    assert process.returncode == 0, process.stderr
    assert words in process.stderr
    assert "H-25 does NOT alert" in process.stderr
    assert sampler is not None


def test_the_sampler_settings_are_in_the_user_guide():
    guide = open(os.path.join(TEAM, "USER_GUIDE.md")).read()
    script = open(os.path.join(TEAM, "slurm", "mainrun.sbatch")).read()
    names = sorted(set(re.findall(r"V5_SYSMON[A-Z_]*|V5_CLICKHOUSE_URL|V5_TEAM08_DIR", script)))
    assert names == ["V5_CLICKHOUSE_URL", "V5_SYSMON", "V5_SYSMON_DISK", "V5_SYSMON_INTERVAL_S", "V5_SYSMON_OUT_DIR",
                     "V5_TEAM08_DIR"]
    assert [n for n in names if f"`{n}`" not in guide and f"`{n}=" not in guide and f"`{n}," not in guide] == []


# ---- the ClickHouse watcher (Team 08's clickhouse/watch_jsonl.py) started next to the sampler ------------------
CH_URL = "http://controller.test:8123"


def fake_watcher(tmp_path, exit_code=None, lifetime=2, with_script=True):
    """A stand-in for Team 08's folder: <tmp>/team08/clickhouse/watch_jsonl.py records how it was started."""
    team8 = tmp_path / "team08"
    record = tmp_path / "watcher.json"
    if with_script:
        (team8 / "clickhouse").mkdir(parents=True, exist_ok=True)
        (team8 / "clickhouse" / "watch_jsonl.py").write_text(
            "import json, os, signal, sys, time\n"
            f"json.dump({{'argv': sys.argv[1:], 'pid': os.getpid(), 'isolated': bool(sys.flags.isolated),"
            " 'usr1_ignored': signal.getsignal(signal.SIGUSR1) == signal.SIG_IGN},"
            f" open({str(record)!r}, 'w'))\n"
            "print('fake watcher says hello', flush=True)\n"
            + (f"sys.exit({exit_code})\n" if exit_code is not None else f"time.sleep({lifetime})\n")
        )
    return team8, record


def watcher_start(tmp_path, env=None, exit_code=None, lifetime=2, with_script=True, **kw):
    """Run mainrun.sbatch with the sampler and the watcher settings; returns the process, the srun record, the sampler's
    record and the watcher's record (None when it did not start)."""
    team8, record = fake_watcher(tmp_path, exit_code, lifetime, with_script)
    settings = {"V5_CLICKHOUSE_URL": CH_URL, "V5_TEAM08_DIR": str(team8), "V5_RUN_MONITORS": "0"}   # the trainer's monitors have their own tests
    settings.update(env or {})
    process, got, sampler = sysmon_start(tmp_path, settings, **kw)
    for _ in range(100):
        if record.exists() and record.read_text().endswith("}"):
            break
        time.sleep(0.05)
    return process, got, sampler, (json.loads(record.read_text()) if record.exists() else None)


def test_mainrun_starts_the_watcher_next_to_the_sampler(tmp_path):
    process, got, sampler, watcher = watcher_start(tmp_path, {"SLURM_NODEID": "2"})
    assert process.returncode == 0, process.stderr
    assert sampler is not None and watcher is not None
    argv = watcher["argv"]
    assert argv[0] == str(tmp_path / "sys" / "r1-node2.jsonl") == option(sampler["argv"], "--out")   # the sampler's file
    assert option(argv, "--url") == CH_URL and option(argv, "--poll") == "2"
    assert "--run-id" not in argv                           # every row carries the sampler's own run id (<run>-sys)
    assert watcher["isolated"], "Team 08's command runs as python -I"
    assert watcher["usr1_ignored"], "a save-and-stop signal for the job must not end the watcher"
    assert "V5 sysmon: ClickHouse watcher started" in process.stderr
    assert CH_URL not in process.stdout + process.stderr    # the URL may carry a password: not in the job log
    log = tmp_path / "sys" / "watch-jsonl-r1-job42.log"     # its output goes here, not to the job log
    for _ in range(100):
        if log.exists() and log.read_text():
            break
        time.sleep(0.05)
    assert "fake watcher says hello" in log.read_text()
    assert "fake watcher says hello" not in process.stdout + process.stderr
    assert trainer_args(got)[-1] == "--checkpoint-at-start"  # the trainer command is unchanged


@pytest.mark.parametrize("missing,words", [
    ("V5_CLICKHOUSE_URL", "V5_CLICKHOUSE_URL is not set"),
    ("V5_TEAM08_DIR", "V5_TEAM08_DIR is not set"),
])
def test_without_a_watcher_setting_only_the_sampler_starts(tmp_path, missing, words):
    """Neither setting has a default: a missing one is said in the job log and never blocks training."""
    process, got, sampler, watcher = watcher_start(tmp_path, {missing: None})
    assert process.returncode == 0, process.stderr
    assert sampler is not None and watcher is None
    assert words in process.stderr and "no dashboard feed" in process.stderr
    assert trainer_args(got)[-1] == "--checkpoint-at-start"


def test_a_missing_watcher_script_is_said_and_the_sampler_still_starts(tmp_path):
    process, got, sampler, watcher = watcher_start(tmp_path, with_script=False)
    assert process.returncode == 0, process.stderr
    assert sampler is not None and watcher is None
    assert "watch_jsonl.py not found" in process.stderr
    assert trainer_args(got)[-1] == "--checkpoint-at-start"


def test_the_watcher_is_off_with_v5_sysmon_0(tmp_path):
    process, got, sampler, watcher = watcher_start(tmp_path, {"V5_SYSMON": "0"})
    time.sleep(0.5)
    assert process.returncode == 0, process.stderr
    assert sampler is None and watcher is None and "V5 sysmon" not in process.stderr
    assert trainer_args(got)


def test_a_watcher_that_exits_at_once_never_changes_the_job(tmp_path):
    process, got, sampler, watcher = watcher_start(tmp_path, exit_code=1)
    assert process.returncode == 0, process.stderr           # the trainer's exit code, untouched
    assert watcher is not None and sampler is not None
    assert trainer_args(got)[-1] == "--checkpoint-at-start"


@pytest.mark.skipif(not shutil.which("setpriv"), reason="setpriv (util-linux) is not installed")
def test_the_watcher_ends_with_the_job(tmp_path):
    """A watcher left over from an earlier attempt holds watch_jsonl.py's lock on the file, so the next attempt's
    watcher would refuse to start. The wrapper ending must end it."""
    process, _, _, watcher = watcher_start(tmp_path, lifetime=60)
    assert process.returncode == 0, process.stderr
    pid = watcher["pid"]
    for _ in range(100):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.05)
    else:
        os.kill(pid, signal.SIGKILL)
        pytest.fail("the watcher outlived the job")


def test_a_held_job_gets_no_watcher(tmp_path):
    process, _, _, watcher = watcher_start(tmp_path, args_lines=REQUIRED_ARGS[:-1])   # no --seed: the job holds
    time.sleep(0.5)
    assert process.returncode == 78
    assert watcher is None


def test_the_simulation_trainer_gets_the_watcher_too(tmp_path):
    process, _, _, watcher = watcher_start(tmp_path, {"V5_TRAINER": "sim", "V5_SIMULATION": "1",
                                                      "V5_TRAIN_ARGS_FILE": None, "STEPS": "10"})
    assert process.returncode == 0, process.stderr
    assert watcher is not None and option(watcher["argv"], "--url") == CH_URL


# ---- Team 08's monitors of the trainer (r1_rules.py, watch_jsonl.py), started by mainrun.sbatch (#2061) ---------
def fake_team08(tmp_path, exit_code=None, lifetime=2, scripts=("alarms/r1_rules.py", "clickhouse/watch_jsonl.py")):
    """Stand-ins for two of Team 08's scripts under <tmp>/team08; each records how it was started in <tmp>/<name>.json."""
    team8 = tmp_path / "team08"
    for rel in scripts:
        name = os.path.basename(rel)[:-3]
        (team8 / os.path.dirname(rel)).mkdir(parents=True, exist_ok=True)
        (team8 / rel).write_text(
            "import json, os, signal, sys, time\n"
            f"json.dump({{'argv': sys.argv[1:], 'pid': os.getpid(), 'isolated': bool(sys.flags.isolated),"
            " 'usr1_ignored': signal.getsignal(signal.SIGUSR1) == signal.SIG_IGN},"
            f" open({str(tmp_path / (name + '.json'))!r}, 'w'))\n"
            f"print('fake {name} says hello', flush=True)\n"
            + (f"sys.exit({exit_code})\n" if exit_code is not None else f"time.sleep({lifetime})\n")
        )
    return team8


def monitors_start(tmp_path, env=None, exit_code=None, lifetime=2, scripts=None, **kw):
    """Run mainrun.sbatch (sampler off) with Team 08's monitors set; returns the process, the srun record and what
    r1_rules.py and watch_jsonl.py recorded (None for one that did not start)."""
    team8 = fake_team08(tmp_path, exit_code, lifetime, **({"scripts": scripts} if scripts is not None else {}))
    settings = {"V5_TEAM08_DIR": str(team8), "V5_CLICKHOUSE_URL": CH_URL}
    settings.update(env or {})
    process, got = run_mainrun(tmp_path, settings, **kw)
    seen = {}
    for name in ("r1_rules", "watch_jsonl"):
        record = tmp_path / (name + ".json")
        for _ in range(100):
            if record.exists() and record.read_text().endswith("}"):
                break
            time.sleep(0.05)
        seen[name] = json.loads(record.read_text()) if record.exists() else None
    return process, got, seen["r1_rules"], seen["watch_jsonl"]


def test_mainrun_starts_the_alarms_and_the_metrics_loader(tmp_path):
    process, got, rules, loader = monitors_start(tmp_path)
    assert process.returncode == 0, process.stderr
    attempt = tmp_path / "out" / "r1" / "42.1"
    assert rules is not None and loader is not None
    argv = rules["argv"]
    assert option(argv, "--run-dir") == str(tmp_path / "out" / "r1")          # follows <job>.<restart>/train/metrics.jsonl
    assert option(argv, "--events") == str(tmp_path / "events") and option(argv, "--run-id") == "r1"
    assert option(argv, "--state") == str(tmp_path / "out" / "r1" / "r1_state.json")   # restart-safe (#1957)
    assert "--metrics" not in argv
    argv = loader["argv"]
    assert argv[0] == str(attempt / "train" / "metrics.jsonl") == option(got["argv"], "--out") + "/metrics.jsonl"
    assert option(argv, "--run-id") == "r1", "without it every attempt loads as run 'train'"
    assert option(argv, "--url") == CH_URL
    for seen in (rules, loader):
        assert seen["isolated"] and seen["usr1_ignored"]
    assert "fake r1_rules says hello" in (attempt / "r1_rules.log").read_text()
    assert "fake watch_jsonl says hello" in (attempt / "watch_jsonl.log").read_text()
    assert "says hello" not in process.stdout + process.stderr
    assert CH_URL not in process.stdout + process.stderr
    assert trainer_args(got)[-1] == "--checkpoint-at-start"                   # the trainer command is unchanged


def test_without_the_team08_folder_nothing_starts_and_the_log_says_so(tmp_path):
    process, got, rules, loader = monitors_start(tmp_path, {"V5_TEAM08_DIR": None})
    assert process.returncode == 0, process.stderr
    assert rules is None and loader is None
    assert "V5_TEAM08_DIR is not set" in process.stderr and "NOT running" in process.stderr
    assert trainer_args(got)[-1] == "--checkpoint-at-start"


def test_without_a_url_the_alarms_run_and_the_loader_does_not(tmp_path):
    """r1_rules.py reads files, not ClickHouse: a missing URL must not take the alarms down with it."""
    process, got, rules, loader = monitors_start(tmp_path, {"V5_CLICKHOUSE_URL": None})
    assert process.returncode == 0, process.stderr
    assert rules is not None and loader is None
    assert "V5_CLICKHOUSE_URL is not set" in process.stderr
    assert trainer_args(got)[-1] == "--checkpoint-at-start"


@pytest.mark.parametrize("missing,words", [("alarms/r1_rules.py", "r1_rules.py not found"),
                                           ("clickhouse/watch_jsonl.py", "watch_jsonl.py not found")])
def test_a_missing_team08_script_is_said_and_the_other_still_starts(tmp_path, missing, words):
    both = ["alarms/r1_rules.py", "clickhouse/watch_jsonl.py"]
    process, got, rules, loader = monitors_start(tmp_path, scripts=[p for p in both if p != missing])
    assert process.returncode == 0, process.stderr
    assert words in process.stderr
    assert (rules is None) == (missing.endswith("r1_rules.py")) and (loader is None) == missing.endswith("watch_jsonl.py")
    assert trainer_args(got)[-1] == "--checkpoint-at-start"


def test_the_monitors_are_off_with_v5_run_monitors_0(tmp_path):
    process, got, rules, loader = monitors_start(tmp_path, {"V5_RUN_MONITORS": "0"})
    time.sleep(0.5)
    assert process.returncode == 0, process.stderr
    assert rules is None and loader is None and "V5 monitors" not in process.stderr
    assert trainer_args(got)


def test_monitors_that_exit_at_once_never_change_the_job(tmp_path):
    process, got, rules, loader = monitors_start(tmp_path, exit_code=1)
    assert process.returncode == 0, process.stderr
    assert rules is not None and loader is not None
    assert trainer_args(got)[-1] == "--checkpoint-at-start"


@pytest.mark.skipif(not shutil.which("setpriv"), reason="setpriv (util-linux) is not installed")
def test_the_monitors_end_with_the_job(tmp_path):
    """A leftover loader holds watch_jsonl.py's lock on a file; a leftover r1_rules.py would page twice."""
    process, _, rules, loader = monitors_start(tmp_path, lifetime=60)
    assert process.returncode == 0, process.stderr
    pids = [rules["pid"], loader["pid"]]
    for _ in range(100):
        alive = []
        for pid in pids:
            try:
                os.kill(pid, 0)
                alive.append(pid)
            except ProcessLookupError:
                pass
        if not alive:
            return
        time.sleep(0.05)
    for pid in alive:
        os.kill(pid, signal.SIGKILL)
    pytest.fail("a monitor outlived the job")


def test_a_held_job_and_the_simulation_trainer_get_no_monitors(tmp_path):
    process, _, rules, loader = monitors_start(tmp_path, args_lines=REQUIRED_ARGS[:-1])    # no --seed: the job holds
    assert process.returncode == 78 and rules is None and loader is None
    sim = tmp_path / "sim"
    sim.mkdir()
    process, _, rules, loader = monitors_start(sim, {"V5_TRAINER": "sim", "V5_SIMULATION": "1",
                                                                  "V5_TRAIN_ARGS_FILE": None, "STEPS": "10"})
    assert process.returncode == 0, process.stderr
    assert rules is None and loader is None                                   # the simulation trainer has no metrics.jsonl


def test_the_monitor_settings_are_in_the_user_guide():
    guide = open(os.path.join(TEAM, "USER_GUIDE.md")).read()
    assert "`V5_RUN_MONITORS`" in guide and "`V5_TEAM08_DIR`" in guide and "ALARM_" in guide


def test_the_eval_lag_unit_matches_the_main_run_and_is_enabled_by_launch():
    """alarms/eval_lag.py reads ingest_batches under the run id the loader uses, and the interval the run saves at."""
    unit = open(os.path.join(TEAM, "slurm", "v5-eval-lag.service")).read()
    script = open(os.path.join(TEAM, "slurm", "mainrun.sbatch")).read()
    watch = open(os.path.join(TEAM, "slurm", "v5-watch.service")).read()
    pinned = re.search(r"--checkpoint-interval-s (\d+)", script).group(1)
    assert f"--interval-s {pinned}" in unit
    start = "".join(l for l in unit.splitlines() if l.startswith("ExecStart="))
    assert re.search(r"--run (\S+)", start).group(1) == re.search(r"--run (\S+)", watch).group(1)
    assert "ExecCondition=" in unit, "without Team 08's folder the unit must be skipped, not fail in a loop"
    assert "v5-eval-lag.service" in open(os.path.join(TEAM, "launch", "launch.sh")).read()


# ---- time cap: the warning signal and its path to the trainer ------------------------------------
def sbatch_directives(name):
    """The #SBATCH options of a script. Slurm stops reading them at the first command."""
    found = []
    for line in open(os.path.join(TEAM, "slurm", name)):
        text = line.strip()
        if text.startswith("#SBATCH"):
            found.append(text[len("#SBATCH"):].strip())
        elif text and not text.startswith("#"):
            break
    return found


def test_mainrun_asks_slurm_for_a_save_warning_before_a_time_cap():
    """Without --signal a time cap sends SIGTERM and SIGKILL 30 s later (KillWait): too short for an evaluation plus
    a save and a commit, and the job ends TIMEOUT, which Slurm does not requeue (restart_cost_lab5.md section 3)."""
    directives = sbatch_directives("mainrun.sbatch")
    assert [d for d in directives if d.startswith("--signal")] == ["--signal=B:USR1@300"]
    assert "--requeue" in directives


def test_wrapper_passes_the_time_cap_warning_on_to_the_trainer(tmp_path):
    """--signal=B:USR1@300 reaches only the batch shell, which is the wrapper (mainrun.sbatch execs it). The wrapper
    must pass SIGUSR1 to srun; the trainer then saves and exits 75, and the job is requeued."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    ready, got = tmp_path / "ready", tmp_path / "got_signal"
    srun = bin_dir / "srun"
    srun.write_text(
        f"#!{sys.executable}\n"
        "import signal, sys, time\n"
        f"def stop(signum, frame):\n"
        f"    open({str(got)!r}, 'w').write(signal.Signals(signum).name)\n"
        "    sys.exit(75)\n"
        "signal.signal(signal.SIGUSR1, stop)\n"
        f"open({str(ready)!r}, 'w').write('ready')\n"
        "time.sleep(30)\n"
        "sys.exit(1)\n"
    )
    srun.chmod(0o755)
    env = dict(os.environ, PATH=f"{bin_dir}{os.pathsep}{os.environ['PATH']}", RUN_ID="r1",
               V5_EVENTS_DIR=str(tmp_path / "events"), V5_RUNS_DIR=str(tmp_path / "runs"),
               V5_REMOTE_ROOT=str(tmp_path / "store"), V5_TRAIN_SCRIPT=str(tmp_path / "train_week2.py"))
    env.pop("SLURM_JOB_ID", None)
    wrapper = subprocess.Popen([sys.executable, os.path.join(TEAM, "queue", "job_queue.py"), "run",
                                "--", "--ntasks-per-node=1", "--", "--run-id", "r1"],
                               env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        deadline = time.time() + 20
        while not ready.exists() and time.time() < deadline:
            time.sleep(0.05)
        assert ready.exists(), "the fake srun never started"
        wrapper.send_signal(signal.SIGUSR1)
        _, err = wrapper.communicate(timeout=30)
    finally:
        if wrapper.poll() is None:
            wrapper.kill()
            wrapper.wait()
    assert got.read_text() == "SIGUSR1"
    assert wrapper.returncode == 75, err
