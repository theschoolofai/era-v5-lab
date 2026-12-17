"""#1943: a held main run continues only through a reviewed record (common/approval.py).

Before this change the main run had no route past a changed environment or to a rollback: mainrun.sbatch holds a
job with TRAIN_EXTRA, and the argument file may not set --allow-env-change or --from-step. These tests cover:

- the record itself: what makes a change or rollback record usable, and what an exact match means;
- ckpt.py: restore() accepts exactly the differences a change record lists (env_change_allowed), the refusal prints
  them as JSON so a record can copy them, pending_change() reads what differs without claiming, and a rollback
  started with V5_ROLLBACK_ID keeps the record's id in latest.json;
- job_queue.py approval: the launcher's check, including "already rolled back" and "the earlier job has ended";
- mainrun.sbatch: V5_CHANGE_APPROVAL and V5_ROLLBACK reach the trainer as --resume-approved-change and --from-step,
  and every case that must hold does. These run bash with fake Slurm commands, as test_queue.py does (Linux).

    cd teams/07-infrastructure/support/tests && python -m pytest test_approval_records.py -q
"""
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
TEAM = os.path.join(HERE, "..", "..")
sys.path[:0] = [TEAM, os.path.join(TEAM, "queue")]
import job_queue  # noqa: E402
from ckpt.ckpt import Checkpointer, EnvMismatchError, env_change_allowed  # noqa: E402
from common import approval  # noqa: E402
from test_ckpt import Env, SIM  # noqa: E402
from test_queue import fake_sacct, run_mainrun, trainer_args, write_manifest  # noqa: E402

OLD, NEW = "a" * 64, "b" * 64
SIGNED = {"approved_by": "pratik-2025", "reference": "https://github.com/theschoolofai/era-v5-lab/pull/1",
          "reason": "a reviewed fix"}


def change_record(**over):
    return {"kind": "change", "run_id": "r1", "checkpoint": "main/step_0-e1",
            "env": {"code_sha256": ["c-old", "c-new"]}, "identity": [OLD, NEW], **SIGNED, **over}


def rollback_record(**over):
    return {"kind": "rollback", "run_id": "r1", "from_step": 0, "id": "nan-at-6", **SIGNED, **over}


def write(tmp_path, record, name="record.json"):
    path = tmp_path / name
    path.write_text(json.dumps(record))
    return str(path)


# ------------------------------------------------------------------ the record
def test_a_signed_record_is_read(tmp_path):
    assert approval.read(write(tmp_path, change_record()), "change", "r1")["identity"] == [OLD, NEW]
    assert approval.read(write(tmp_path, rollback_record()), "rollback", "r1")["from_step"] == 0
    assert approval.read(write(tmp_path, change_record(identity=None)), "change", "r1")["identity"] is None


@pytest.mark.parametrize("over, kind, words", [
    ({"approved_by": ""}, "change", "does not say approved_by"),
    ({"reference": " "}, "change", "does not say reference"),
    ({"run_id": "other"}, "change", "is for run 'other'"),
    ({"kind": "rollback"}, "change", "not a 'change' record"),
    ({"checkpoint": ""}, "change", "checkpoint must name"),
    ({"env": {"code_sha256": "c-new"}}, "change", "env must map each changed field to [old, new]"),
    ({"identity": [OLD, OLD]}, "change", "identity must be [old, new]"),
    ({"identity": ["short", NEW]}, "change", "identity must be [old, new]"),
    ({"env": {}, "identity": None}, "change", "approves no change"),
])
def test_an_unusable_change_record_says_why(tmp_path, over, kind, words):
    with pytest.raises(ValueError, match=None) as e:
        approval.read(write(tmp_path, change_record(**over)), kind, "r1")
    assert words in str(e.value)


@pytest.mark.parametrize("over, words", [
    ({"from_step": -1}, "from_step must be a committed step"),
    ({"from_step": True}, "from_step must be a committed step"),
    ({"from_step": "6"}, "from_step must be a committed step"),
    ({"id": "../x"}, "id must be 1 to 64 letters"),
    ({"reason": None}, "does not say reason"),
])
def test_an_unusable_rollback_record_says_why(tmp_path, over, words):
    with pytest.raises(ValueError) as e:
        approval.read(write(tmp_path, rollback_record(**over)), "rollback", "r1")
    assert words in str(e.value)


def test_a_missing_or_broken_file_is_refused(tmp_path):
    with pytest.raises(ValueError, match="cannot read the change record"):
        approval.read(str(tmp_path / "missing.json"), "change", "r1")
    (tmp_path / "bad.json").write_text("{not json")
    with pytest.raises(ValueError, match="cannot read the change record"):
        approval.read(str(tmp_path / "bad.json"), "change", "r1")


def test_only_the_exact_change_matches():
    record = change_record()
    change = {"checkpoint": "main/step_0-e1", "env": {"code_sha256": ["c-old", "c-new"]}, "identity": (OLD, NEW)}
    assert approval.change_problem(record, change) is None
    assert "other ways than the record approves" in approval.change_problem(
        record, dict(change, env={"code_sha256": ["c-old", "c-other"]}))
    assert "other ways than the record approves" in approval.change_problem(
        record, dict(change, env={"code_sha256": ["c-old", "c-new"], "torch": ["2.14.1", "2.15.0"]}))
    assert "identity changed in another way" in approval.change_problem(record, dict(change, identity=[OLD, "c" * 64]))
    assert "is for checkpoint main/step_0-e1" in approval.change_problem(record, dict(change, checkpoint="main/x"))
    template = approval.change_template("r1", change)
    assert template["identity"] == [OLD, NEW] and template["approved_by"] == "" and template["kind"] == "change"


def test_env_change_allowed_is_exact():
    diff = {"code_sha256": ["c-old", "c-new"]}
    assert env_change_allowed({}, False) and env_change_allowed(diff, True)
    assert env_change_allowed(diff, {"code_sha256": ["c-old", "c-new"]})
    assert not env_change_allowed(diff, False) and not env_change_allowed(diff, {})
    assert not env_change_allowed(diff, {"code_sha256": ["c-old", "c-other"]})
    assert not env_change_allowed({**diff, "torch": ["a", "b"]}, {"code_sha256": ["c-old", "c-new"]})


# ------------------------------------------------------------------ ckpt.py, with Team 7's test trainer
@pytest.fixture
def env(tmp_path):
    return Env(tmp_path)


def test_the_refusal_lists_the_differences_as_json_and_pending_change_reads_them(env, tmp_path):
    env.run("--run-id", "v", "--steps", 4, "--interval-s", 999, check=0)
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(open(os.path.join(SIM, "config_v0.yaml")).read() + "\n# changed\n")
    env.run("--run-id", "v", "--steps", 6, "--config", cfg, check=78)
    fatal = [e for e in env.events_named("restore.fatal") if e["run_id"] == "v"]
    detail = fatal[-1]["detail"]
    listed = json.loads(detail[detail.index("{"):detail.rindex("}") + 1])
    assert list(listed) == ["config_sha256"] and len(listed["config_sha256"]) == 2
    before = env.latest("v")
    ck = Checkpointer("v", env.local, env.remote, config_path=str(cfg))
    pending = ck.pending_change()
    assert pending["checkpoint"] == before["path"] and pending["step"] == 4
    assert pending["env"]["config_sha256"] == listed["config_sha256"]
    assert pending["loader"] is not None                 # the loader state rank 0 saved with the checkpoint
    assert env.latest("v") == before                     # read-only: no claim, nothing written
    assert Checkpointer("none", env.local, env.remote).pending_change() is None


def test_a_rollback_keeps_the_record_id_in_latest_json(env):
    env.run("--run-id", "q", "--steps", 20, "--interval-s", 0, "--step-sleep", 0.01, check=0)
    k = Checkpointer("q", env.local, env.remote).commits()[1]["step"]
    env.run("--run-id", "q", "--steps", k + 3, "--from-step", k, "--branch", "rb1", "--interval-s", 999, check=0,
            env_extra={"V5_ROLLBACK_ID": "nan-at-6"})
    latest = env.latest("q")
    assert latest["rollback"]["request"] == "nan-at-6" and latest["step"] == k + 3   # carried by the later commit
    assert approval.rollback_done(rollback_record(id="nan-at-6", from_step=k), latest)
    assert not approval.rollback_done(rollback_record(id="other", from_step=k), latest)


def test_an_explicit_step_without_its_manifest_holds_instead_of_crashing(env):
    """C13: retention removed the step's MANIFEST.json. Before: FileNotFoundError, exit 1, retried as a crash.
    Now: CheckpointError, exit 78, and the message says which step and why."""
    env.run("--run-id", "m", "--steps", 20, "--interval-s", 0, "--step-sleep", 0.01, check=0)
    c = Checkpointer("m", env.local, env.remote).commits()[1]
    manifest = os.path.join(env.remote, "m", *c["path"].split("/"), "MANIFEST.json")
    if not os.path.exists(manifest):
        pytest.skip("needs the local folder store (V5_TEST_REMOTE unset)")
    os.remove(manifest)                                  # what retention leaves when it removed the step
    env.run("--run-id", "m", "--steps", c["step"] + 2, "--from-step", c["step"], "--branch", "rb1", check=78)
    fatal = [e for e in env.events_named("restore.fatal") if e["run_id"] == "m"]
    assert fatal and fatal[-1]["cause"] == "CheckpointError" and "has no MANIFEST.json" in fatal[-1]["detail"]


def test_a_rollback_without_the_id_records_none(env):
    env.run("--run-id", "p", "--steps", 20, "--interval-s", 0, "--step-sleep", 0.01, check=0)
    k = Checkpointer("p", env.local, env.remote).commits()[1]["step"]
    env.run("--run-id", "p", "--steps", k + 2, "--from-step", k, "--branch", "rb1", "--interval-s", 999, check=0)
    assert "request" not in env.latest("p")["rollback"]


# ------------------------------------------------------------------ job_queue.py approval
# What ckpt.py _record_rollback leaves in latest.json (train_week2.py names the branch rollback-<id>);
# start_mode reads epoch and source_branch from it.
ROLLED_BACK = {"from_step": 0, "source_branch": "main", "source_path": "main/step_0-e1", "branch": "rollback-x",
               "epoch": 2, "at": 1.0, "request": "nan-at-6"}


def committed_run(tmp_path, latest_extra=None):
    run = tmp_path / "store" / "r1"
    run.mkdir(parents=True, exist_ok=True)
    (run / "latest.json").write_text(json.dumps({"epoch": 2, "branch": "main", "path": "main/step_0-e1", "step": 0,
                                                 "job": "7", **(latest_extra or {})}))
    (run / "commits.jsonl").write_text('{"step": 0, "branch": "main", "path": "main/step_0-e1"}\n')
    write_manifest(run)
    return run


def test_approval_check_reads_a_change_record(tmp_path, monkeypatch):
    monkeypatch.setenv("V5_EVENTS_DIR", str(tmp_path / "events"))
    ok, line = job_queue.approval_check("change", write(tmp_path, change_record()), str(tmp_path / "store"), "r1")
    assert ok and "continue from main/step_0-e1, approved by pratik-2025" in line
    ok, line = job_queue.approval_check("change", write(tmp_path, change_record(approved_by="")),
                                        str(tmp_path / "store"), "r1")
    assert not ok and "does not say approved_by" in line


def test_approval_check_rolls_back_once(tmp_path, monkeypatch):
    monkeypatch.setenv("V5_EVENTS_DIR", str(tmp_path / "events"))
    monkeypatch.setattr(job_queue, "_slurm", lambda cmd, timeout=30: type(
        "R", (), {"returncode": 0, "stdout": "7|CANCELLED by 1000\n", "stderr": ""})())
    committed_run(tmp_path)
    path = write(tmp_path, rollback_record())
    assert job_queue.approval_check("rollback", path, str(tmp_path / "store"), "r1", "42") == (True, "from-step 0 nan-at-6")
    committed_run(tmp_path, {"branch": "rollback-x", "rollback": ROLLED_BACK})
    ok, line = job_queue.approval_check("rollback", path, str(tmp_path / "store"), "r1", "42")
    assert ok and line.startswith("done: rollback nan-at-6 to step 0 is already recorded (branch rollback-x)")


def test_approval_check_holds_a_step_that_is_not_committed_or_lost_its_manifest(tmp_path, monkeypatch):
    """C13: a wrong step never reaches the trainer's claim. Read-only: nothing in the store changes."""
    monkeypatch.setenv("V5_EVENTS_DIR", str(tmp_path / "events"))
    run = committed_run(tmp_path)
    ok, line = job_queue.approval_check("rollback", write(tmp_path, rollback_record(from_step=5)),
                                        str(tmp_path / "store"), "r1")
    assert not ok and "step 5 is not a committed step of r1" in line
    (run / "main" / "step_0-e1" / "MANIFEST.json").unlink()
    before = (run / "latest.json").read_text()
    ok, line = job_queue.approval_check("rollback", write(tmp_path, rollback_record()), str(tmp_path / "store"), "r1")
    assert not ok and "has no MANIFEST.json" in line
    assert (run / "latest.json").read_text() == before


def test_approval_check_holds_a_rollback_while_the_earlier_job_may_run(tmp_path, monkeypatch):
    monkeypatch.setenv("V5_EVENTS_DIR", str(tmp_path / "events"))
    monkeypatch.setattr(job_queue, "_slurm", lambda cmd, timeout=30: type(
        "R", (), {"returncode": 0, "stdout": "7|RUNNING\n", "stderr": ""})())
    committed_run(tmp_path)
    ok, line = job_queue.approval_check("rollback", write(tmp_path, rollback_record()), str(tmp_path / "store"), "r1")
    assert not ok and "job 7 is not confirmed ended (sacct state RUNNING)" in line and "scancel" in line


# ------------------------------------------------------------------ mainrun.sbatch (bash, fake Slurm: Linux)
def test_mainrun_passes_a_change_record_to_the_trainer(tmp_path):
    committed_run(tmp_path)
    path = write(tmp_path, change_record())
    process, got = run_mainrun(tmp_path, {"V5_CHANGE_APPROVAL": path})
    assert process.returncode == 0, process.stderr
    args = trainer_args(got)
    assert "--resume-committed" in args and args[args.index("--resume-approved-change") + 1] == path
    assert "approved by pratik-2025" in process.stderr


@pytest.mark.parametrize("env, args, words", [
    ({"V5_CHANGE_APPROVAL": "missing.json"}, None, "V5_CHANGE_APPROVAL: cannot read the change record"),
    ({"V5_CHANGE_APPROVAL": "x", "V5_ROLLBACK": "y"}, None, "set V5_CHANGE_APPROVAL or V5_ROLLBACK, not both"),
    ({}, ("--resume-approved-change=r.json",), "may not override mainrun.sbatch's --resume-approved-change"),
    ({}, ("--from-step=6",), "may not override mainrun.sbatch's --from-step"),
    ({}, ("--resume-allow-change",), "main runs do not support --resume-allow-change"),
])
def test_mainrun_holds_a_record_it_cannot_use(tmp_path, env, args, words):
    from test_queue import REQUIRED_ARGS
    committed_run(tmp_path)
    process, got = run_mainrun(tmp_path, env, None if args is None else REQUIRED_ARGS + args)
    assert process.returncode == 78 and got["argv"] == [], process.stderr
    assert words in process.stderr


def test_mainrun_holds_a_record_for_a_run_with_nothing_committed(tmp_path):
    process, got = run_mainrun(tmp_path, {"V5_CHANGE_APPROVAL": write(tmp_path, change_record())})
    assert process.returncode == 78 and "continues a committed checkpoint, but the start mode is fresh" in process.stderr
    process, got = run_mainrun(tmp_path, {"V5_ROLLBACK": write(tmp_path, rollback_record())})
    assert process.returncode == 78 and "restores a committed step, but the start mode is fresh" in process.stderr


def test_mainrun_rolls_back_once_the_earlier_job_has_ended(tmp_path):
    committed_run(tmp_path)
    fake_sacct(tmp_path, "7|CANCELLED by 1000\n")
    process, got = run_mainrun(tmp_path, {"V5_ROLLBACK": write(tmp_path, rollback_record())})
    assert process.returncode == 0, process.stderr
    args = trainer_args(got)
    assert args[args.index("--from-step") + 1] == "0" and "--resume-committed" in args
    assert got["env"]["V5_ROLLBACK_ID"] == "nan-at-6"
    assert "rollback to committed step 0 (record nan-at-6)" in process.stderr
    events = [json.loads(line) for f in (tmp_path / "events").glob("*.jsonl") for line in f.read_text().splitlines()]
    requested = [e for e in events if e["event"] == "job.rollback_requested"]
    assert requested and requested[0]["request"] == "nan-at-6" and requested[0]["approved_by"] == "pratik-2025"


def test_mainrun_resumes_normally_after_the_rollback_is_recorded(tmp_path):
    committed_run(tmp_path, {"branch": "rollback-x", "rollback": ROLLED_BACK})
    process, got = run_mainrun(tmp_path, {"V5_ROLLBACK": write(tmp_path, rollback_record())})
    assert process.returncode == 0, process.stderr
    args = trainer_args(got)
    assert "--from-step" not in args and "--resume-committed" in args and "V5_ROLLBACK_ID" not in got["env"]
    assert "already recorded" in process.stderr


def test_mainrun_holds_a_rollback_while_the_earlier_job_may_run(tmp_path):
    committed_run(tmp_path)
    fake_sacct(tmp_path, "7|RUNNING\n")
    process, got = run_mainrun(tmp_path, {"V5_ROLLBACK": write(tmp_path, rollback_record())})
    assert process.returncode == 78 and got["argv"] == []
    assert "not confirmed ended (sacct state RUNNING)" in process.stderr and "scancel" in process.stderr


def test_mainrun_holds_a_rollback_with_the_logger_factory(tmp_path):
    from test_queue import REQUIRED_ARGS
    committed_run(tmp_path)
    fake_sacct(tmp_path, "7|CANCELLED\n")
    process, got = run_mainrun(tmp_path, {"V5_ROLLBACK": write(tmp_path, rollback_record())},
                               REQUIRED_ARGS + ("--logger-factory=g5_adapter:make_writer",))
    assert process.returncode == 78 and got["argv"] == []
    assert "--logger-factory" in process.stderr and "(D4)" in process.stderr


def test_an_inherited_rollback_id_does_not_reach_the_trainer(tmp_path):
    committed_run(tmp_path)
    process, got = run_mainrun(tmp_path, {"V5_ROLLBACK_ID": "stale"})
    assert process.returncode == 0, process.stderr
    assert "V5_ROLLBACK_ID" not in got["env"] and "--from-step" not in trainer_args(got)
