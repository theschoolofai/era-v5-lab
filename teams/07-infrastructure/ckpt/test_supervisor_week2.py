"""Tests for ckpt/supervisor.py --week2-out-root (#1944): Team 05's train_week2.py restarts without Slurm.

train_week2.py refuses the same command on a restart: an --out that is not empty exits 2 (train_week2.py:494-495),
--checkpoint-at-start exits 78 once a commit exists (week2/precommit.py), and --resume-committed exits 78 when there
is none (train_week2.py:1030-1031). So under the supervisor, which starts the same command again, every restart
exited 2 and the third one held the run as a crash loop. With --week2-out-root the supervisor reads the start mode
from the store before each attempt (queue/job_queue.py start_mode, as slurm/mainrun.sbatch does) and gives each
attempt a new --out.

- A fake trainer with the same three refusals (no torch): start modes, folders, holds and the command check.
- Team 05's real train_week2.py on the fixture of its own tests (tests/test_week2_attempt.py; skipped without torch
  or without Team 05's tests): without the flag the restart exits 2 and the supervisor holds as a crash loop; with
  the flag the restart resumes from the commit.

    python -m pytest teams/07-infrastructure/ckpt/test_supervisor_week2.py -q
"""
import json
import os
import signal
from pathlib import Path
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ckpt.store import open_store  # noqa: E402
from ckpt.supervisor import EXIT_FATAL, EXIT_RETRY, Supervisor, main, week2_refused  # noqa: E402

# The fake trainer takes the plan step for its attempt (V5_RESTART_COUNT), logs its start option and --out, then
# refuses as train_week2.py does. Steps: "commit" commits step attempt+1 and exits 75 (saved and stopped);
# "commitcrash" commits and exits 1; "claim" claims the run and exits 1 before its first commit; a number exits.
TRAINER = r"""
import json, os, sys
plan, log, args = sys.argv[1], sys.argv[2], sys.argv[3:]
out, store, run_id = (args[args.index(flag) + 1] for flag in ("--out", "--checkpoint-store", "--run-id"))
attempt = int(os.environ["V5_RESTART_COUNT"])
step = open(plan).read().split()[attempt]
start = "fresh" if "--checkpoint-at-start" in args else "resume" if "--resume-committed" in args else None
with open(log, "a") as f:
    f.write(json.dumps({"attempt": attempt, "start": start, "out": out}) + "\n")
if os.path.isdir(out) and os.listdir(out):
    sys.exit(2)                                     # train_week2.py:494-495, "Use a fresh output directory"
os.makedirs(out, exist_ok=True)
open(os.path.join(out, "metrics.jsonl"), "w").close()
run = os.path.join(store, run_id)
committed = os.path.exists(os.path.join(run, "commits.jsonl"))
if start == "fresh" and committed:
    sys.exit(78)                                    # week2/precommit.py: "use --resume-committed"
if start == "resume" and not committed:
    sys.exit(78)                                    # train_week2.py:1030-1031: no committed checkpoint
os.makedirs(run, exist_ok=True)
if start == "fresh":                                # the claim, written before the first commit
    json.dump({"epoch": attempt + 1, "path": None, "step": None}, open(os.path.join(run, "latest.json"), "w"))
if step == "claim":
    sys.exit(1)
if step in ("commit", "commitcrash"):
    s = attempt + 1
    path = f"main/step_{s}-e1"
    os.makedirs(os.path.join(run, path), exist_ok=True)
    json.dump({"step": s, "files": {}, "env": {}, "keys": {}, "world_size": 1, "state_digest": "digest",
               "probe_loss": {}, "frozen": {}, "tokens": 0, "next_batch": "batch-0"},
              open(os.path.join(run, path, "MANIFEST.json"), "w"))
    with open(os.path.join(run, "commits.jsonl"), "a") as f:
        f.write(json.dumps({"step": s, "branch": "main", "path": path}) + "\n")
    json.dump({"epoch": 1, "branch": "main", "path": path, "step": s}, open(os.path.join(run, "latest.json"), "w"))
    sys.exit(75 if step == "commit" else 1)
sys.exit(int(step))
"""


def read_jsonl(path) -> list:
    return [json.loads(line) for line in Path(path).read_text().splitlines()] if Path(path).exists() else []


@pytest.fixture
def week2(tmp_path, monkeypatch):
    """make(*plan, extra=[...], **supervisor options) -> a Supervisor on the fake trainer, run "r1" in tmp/store."""
    monkeypatch.setenv("V5_EVENTS_DIR", str(tmp_path / "events"))
    (tmp_path / "trainer.py").write_text(TRAINER)
    (tmp_path / "store").mkdir()

    def make(*plan, extra=(), **kw):
        (tmp_path / "plan").write_text(" ".join(str(p) for p in plan))
        cmd = [sys.executable, str(tmp_path / "trainer.py"), str(tmp_path / "plan"), str(tmp_path / "trainer.jsonl"),
               *extra]
        kw.setdefault("backoff_s", 0)
        kw.setdefault("log_path", str(tmp_path / "supervisor.jsonl"))
        kw.setdefault("week2_out_root", str(tmp_path / "out"))
        if kw["week2_out_root"] is None:                # the supervisor as on main: no new option passed
            del kw["week2_out_root"]
        else:
            kw.setdefault("run_id", "r1")
            kw.setdefault("remote_root", str(tmp_path / "store"))
            kw.setdefault("start_mode_wait_s", 0)
        return Supervisor(cmd, **kw)
    return make


def rows(tmp_path):
    return read_jsonl(tmp_path / "supervisor.jsonl"), read_jsonl(tmp_path / "trainer.jsonl")


def test_without_the_flag_the_same_command_is_refused_and_held_as_a_crash_loop(week2, tmp_path):
    """#1944 as it is on main: the restart gets the first attempt's full --out, exits 2, and 3 of those hold."""
    fixed = ["--run-id", "r1", "--checkpoint-store", str(tmp_path / "store"), "--out", str(tmp_path / "fixed"),
             "--checkpoint-at-start"]
    assert week2("commit", 0, 0, 0, extra=fixed, week2_out_root=None, crash_n=3, crash_window_s=600).run() == EXIT_FATAL
    sup, _ = rows(tmp_path)
    assert [r["rc"] for r in sup] == [75, 2, 2, 2]
    assert sup[-1]["reason"].startswith("crash loop: 3 crashes")
    assert all("start_mode" not in r for r in sup)        # off by default: nothing is added to the command


def test_a_stop_after_a_commit_restarts_as_a_committed_resume_in_a_new_folder(week2, tmp_path):
    assert week2("commit", 0).run() == 0
    sup, trainer = rows(tmp_path)
    assert [t["start"] for t in trainer] == ["fresh", "resume"]
    assert [r["start_mode"] for r in sup] == ["fresh", "resume"] and [r["rc"] for r in sup] == [75, 0]
    outs = [Path(t["out"]) for t in trainer]
    assert [r["out"] for r in sup] == [t["out"] for t in trainer]
    assert outs[0] != outs[1] and all(o.name == "train" for o in outs)
    assert [o.parent.name.rsplit(".", 1)[1] for o in outs] == ["0", "1"]   # <supervisor start>.<attempt>
    assert all(o.parent.parent == tmp_path / "out" / "r1" for o in outs)


def test_a_crash_after_a_commit_resumes(week2, tmp_path):
    assert week2("commitcrash", 0).run() == 0
    sup, trainer = rows(tmp_path)
    assert [t["start"] for t in trainer] == ["fresh", "resume"]
    assert sup[0]["meaning"] == "crash: exit 1" and sup[0]["action"] == "restart"


def test_a_crash_before_the_first_commit_starts_over_on_the_restart(week2, tmp_path):
    """The claim is the supervisor's own last attempt, which has exited: start over, as mainrun.sbatch does when
    sacct says the claiming job has ended."""
    assert week2("claim", 0).run() == 0
    sup, trainer = rows(tmp_path)
    assert [r["start_mode"] for r in sup] == ["fresh", "claimed_only"]
    assert [t["start"] for t in trainer] == ["fresh", "fresh"]


def claim(tmp_path):
    open_store(str(tmp_path / "store" / "r1")).put_json("latest.json", {"epoch": 1, "path": None, "step": None})


def test_a_claim_with_no_commit_at_the_first_attempt_holds_and_starts_no_trainer(week2, tmp_path):
    """The claim may be a trainer that still runs, and there is no sacct to ask: a person checks."""
    claim(tmp_path)
    assert week2(0).run() == EXIT_FATAL
    sup, trainer = rows(tmp_path)
    assert trainer == []
    assert len(sup) == 1 and sup[0]["meaning"] == "not started" and sup[0]["start_mode"] == "claimed_only"
    assert "--claim-ended" in sup[0]["reason"] and "section 4" in sup[0]["reason"]
    assert not (tmp_path / "out").exists()


def test_claim_ended_starts_over_a_claim_at_the_first_attempt(week2, tmp_path):
    claim(tmp_path)
    assert week2(0, claim_ended=True).run() == 0
    assert [t["start"] for t in rows(tmp_path)[1]] == ["fresh"]


def test_a_supervisor_started_again_resumes_in_folders_of_its_own(week2, tmp_path):
    """The outer runner starts a new supervisor (its attempt count starts at 0 again): it resumes, and its folders
    are not the first supervisor's."""
    assert week2("commit", max_stops=0).run() == EXIT_FATAL      # 75 with no restart left: stops
    assert week2(0).run() == 0
    sup, trainer = rows(tmp_path)
    assert [t["start"] for t in trainer] == ["fresh", "resume"] and [t["attempt"] for t in trainer] == [0, 0]
    assert trainer[0]["out"] != trainer[1]["out"]
    assert len(list((tmp_path / "out" / "r1").iterdir())) == 2


def test_a_store_that_cannot_be_read_holds(week2, tmp_path):
    assert week2(0, remote_root=str(tmp_path / "not-mounted"), start_mode_tries=1).run() == EXIT_FATAL
    sup, trainer = rows(tmp_path)
    assert trainer == [] and sup[0]["reason"].startswith("cannot determine the start mode from")
    assert sup[0]["start_mode"] is None


def test_a_stop_signal_while_the_store_is_read_starts_no_trainer(week2, tmp_path):
    """The store read can take tries x wait_s: a SIGTERM in it ends the supervisor with 75, and no trainer starts."""
    s = week2(0)
    read = s._week2_args

    def read_then_stop(attempt):
        out = read(attempt)
        s._forward(signal.SIGTERM, None)        # what the handler does when SIGTERM arrives during the read
        return out
    s._week2_args = read_then_stop
    assert s.run() == EXIT_RETRY
    sup, trainer = rows(tmp_path)
    assert trainer == [] and [r["meaning"] for r in sup] == ["not started"]
    assert sup[0]["reason"].startswith("told to stop before this attempt started")


@pytest.mark.parametrize("arg", ["--out", "--out=x", "--run-id", "--checkpoint-store=s3://b/c", "--checkpoint-at-start",
                                 "--checkpoint-at", "--resume", "--resume-c", "--resume-committed", "--no-checkpoint",
                                 "--from-step", "--from"])
def test_options_the_supervisor_adds_or_cannot_restart_are_refused(arg):
    assert week2_refused(["python", "train_week2.py", "--config", "c.yaml", arg, "x"]) == [arg]


def test_other_options_pass():
    cmd = ["python", "-u", "train_week2.py", "--config", "c.yaml", "--resume-allow-change", "--checkpoint-interval-s",
           "60", "--smoke", "--smoke-steps", "3", "--stop-after", "2", "--", "out"]
    assert week2_refused(cmd) == []


@pytest.mark.parametrize("args, env, says", [
    (["--week2-out-root", "o", "--", "python", "t.py", "--out", "x"], {"RUN_ID": "r1", "V5_REMOTE_ROOT": "s"},
     "remove --out"),
    (["--week2-out-root", "o", "--", "python", "t.py"], {"V5_REMOTE_ROOT": "s"}, "needs RUN_ID and V5_REMOTE_ROOT"),
    (["--week2-out-root", "o", "--", "python", "t.py"], {"RUN_ID": "../r1", "V5_REMOTE_ROOT": "s"}, "RUN_ID must"),
    (["--week2-out-root", "o", "--run-url", "s/other", "--", "python", "t.py"], {"RUN_ID": "r1", "V5_REMOTE_ROOT": "s"},
     "--run-url is not"),
    (["--claim-ended", "--", "python", "t.py"], {}, "--claim-ended goes with --week2-out-root"),
])
def test_main_refuses_a_command_it_cannot_restart(args, env, says, monkeypatch, capsys):
    for k in ("RUN_ID", "V5_REMOTE_ROOT"):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    with pytest.raises(SystemExit) as e:
        main(args)
    assert e.value.code == 2 and says in capsys.readouterr().err


# ---------------------------------------------------------------- Team 05's real train_week2.py (#1944's case)
TEAMS = Path(__file__).resolve().parents[2]
HARNESS, T5_TESTS, INFRA = TEAMS / "05-architecture" / "harness", TEAMS / "05-architecture" / "tests", TEAMS / "07-infrastructure"

# train_week2.py with the fixture of Team 05's tests/test_week2_attempt.py (a tiny model and byte table). Test only:
# the first attempt trains one step (--stop-after 1), which commits step 1, and then exits 75 as a stop signal would
# after a save (a stop signal cannot be sent this way on Windows). Later attempts run the command as it is.
WRAPPER = r"""
import os, sys
from types import SimpleNamespace
from unittest.mock import patch
harness, tests, infra = sys.argv[1:4]
sys.path[:0] = [harness, tests, infra]
import numpy as np
from test_week2_model import fixture
import train_week2
cfg, byte_rows, _ = fixture()
cfg["model"].update(ke_max_pos=byte_rows.shape[1], mtp_weight=0.0)
artifacts = SimpleNamespace(bytes=byte_rows, lengths=np.ones(len(byte_rows), dtype=np.int16), pos_dim=byte_rows.shape[1],
                            bos_id=0, pad_id=1, encode=lambda text: [ord(c) - ord("a") + 2 for c in text],
                            identity=lambda: {}, normalize_input=False)
first = os.environ["V5_RESTART_COUNT"] == "0"
args = sys.argv[4:] + (["--stop-after", "1"] if first else [])
with patch.object(train_week2, "load_runtime", return_value=cfg), \
     patch.object(train_week2, "Artifacts", return_value=artifacts), \
     patch.object(sys, "argv", ["train_week2.py", *args]):
    train_week2.main()
sys.exit(75 if first else 0)
"""


@pytest.fixture
def real_week2(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    if not (T5_TESTS / "test_week2_model.py").exists() or not (HARNESS / "train_week2.py").exists():
        pytest.skip("Team 05's trainer and test fixture are not in this checkout")
    monkeypatch.setenv("V5_EVENTS_DIR", str(tmp_path / "events"))
    monkeypatch.setenv("V5_RUNS_DIR", str(tmp_path / "notes"))
    (tmp_path / "wrapper.py").write_text(WRAPPER)
    (tmp_path / "store").mkdir()
    train, val = tmp_path / "train.jsonl", tmp_path / "val.jsonl"
    train.write_text('{"text":"aaaa"}\n{"text":"aaa"}\n')
    val.write_text('{"text":"bbbb"}\n')
    return [sys.executable, str(tmp_path / "wrapper.py"), str(HARNESS), str(T5_TESTS), str(INFRA),
            "--config", "fixture.yaml", "--tokenizer", "fixture.json", "--byte-table", "fixture.npz",
            "--train-data", str(train), "--heldout-data", str(val), "--eval-batch-tokens", "64",
            "--smoke", "--smoke-steps", "3", "--smoke-batch-size", "1", "--checkpoint-interval-s", "600"]


def test_real_trainer_without_the_flag_cannot_restart(real_week2, tmp_path):
    fixed = ["--run-id", "e2e", "--checkpoint-store", str(tmp_path / "store"), "--out", str(tmp_path / "fixed"),
             "--checkpoint-at-start"]
    s = Supervisor(real_week2 + fixed, log_path=str(tmp_path / "supervisor.jsonl"), backoff_s=0, crash_n=3,
                   crash_window_s=600)
    assert s.run() == EXIT_FATAL
    sup = read_jsonl(tmp_path / "supervisor.jsonl")
    assert [r["rc"] for r in sup] == [75, 2, 2, 2]                  # the restarts: "Use a fresh output directory"
    assert sup[-1]["reason"].startswith("crash loop")
    assert open_store(str(tmp_path / "store" / "e2e")).get_json("latest.json")["step"] == 1


def test_real_trainer_with_the_flag_resumes_from_the_commit(real_week2, tmp_path):
    s = Supervisor(real_week2, log_path=str(tmp_path / "supervisor.jsonl"), backoff_s=0, start_mode_wait_s=0,
                   week2_out_root=str(tmp_path / "out"), run_id="e2e", remote_root=str(tmp_path / "store"))
    assert s.run() == 0
    sup = read_jsonl(tmp_path / "supervisor.jsonl")
    assert [(r["rc"], r["start_mode"]) for r in sup] == [(75, "fresh"), (0, "resume")]
    first, resumed = (json.loads((Path(r["out"]) / "manifest.json").read_text())["attempt"] for r in sup)
    assert (first["reason"], first["start_step"]) == ("fresh", 0)
    assert (resumed["reason"], resumed["start_step"], resumed["parent_id"]) == ("resume", 1, first["id"])
    assert open_store(str(tmp_path / "store" / "e2e")).get_json("latest.json")["step"] == 3
