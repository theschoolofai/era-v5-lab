import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import batch_make_envs as b
import verify

DIGESTS = {"python:3.10-slim": "sha256:aaa"}


def test_parse_candidate_reads_owner_repo_and_pr():
    assert b.parse_candidate({"id": "getmoto__moto-7365", "repo": "getmoto/moto"}) == ("getmoto/moto", 7365)
    assert b.parse_candidate({"instance_id": "python-poetry__tomlkit-236"}) == ("python-poetry/tomlkit", 236)


@pytest.mark.parametrize("rec", [{"id": "nonsense"}, {"id": "a__b-x"}, {"id": "a__b-1", "repo": "other/b"}, {}])
def test_parse_candidate_refuses_a_bad_row(rec):
    with pytest.raises(ValueError):
        b.parse_candidate(rec)


class FakeBuilder:
    """Stands in for make_env.py: writes a complete artifact folder (or fails) and records its calls."""

    def __init__(self, f2p=("t::a",), verdict="unreviewed", rc=0, out="", timeout=False, image_id="sha256:img1", write=True):
        self.f2p, self.verdict, self.rc, self.out, self.timeout, self.image_id, self.write = list(f2p), verdict, rc, out, timeout, image_id, write
        self.calls = []

    def __call__(self, cmd, timeout=None, env=None):
        self.calls.append((cmd, env))
        if self.timeout:
            raise subprocess.TimeoutExpired(cmd, 1)
        if self.rc == 0 and self.write:
            repo, pr, out_dir = cmd[cmd.index("--repo") + 1], cmd[cmd.index("--pr") + 1], Path(cmd[cmd.index("--out-dir") + 1])
            iid = repo.replace("/", "__").lower() + "-" + pr
            d = out_dir / iid
            d.mkdir(parents=True, exist_ok=True)
            env_json = {"instance_id": iid, "FAIL_TO_PASS": self.f2p, "PASS_TO_PASS": [], "quality_verdict": self.verdict,
                        "image": f"g10-swe/{iid}:v1", "image_id": self.image_id, "base_image": "python:3.10-slim@sha256:aaa"}
            (d / "env.json").write_text(json.dumps(env_json))
            for n in ("Dockerfile", "gold.patch", "test.patch", "issue.md", "requirements.lock"):
                (d / n).write_text(n)
        return subprocess.CompletedProcess(cmd, self.rc, self.out, "")


def cands(tmp_path, n=3, **extra):
    p = tmp_path / "c.jsonl"
    p.write_text("".join(json.dumps({"id": f"a__b-{i}", "repo": "a/b", "base_commit": f"c{i}", **extra}) + "\n" for i in range(1, n + 1)))
    return p


def run_main(tmp_path, builder, *extra, n=3, **cand_extra):
    args = ["--candidates", str(cands(tmp_path, n, **cand_extra)), "--out-dir", str(tmp_path / "e"), "--results", str(tmp_path / "r.jsonl"),
            "--base-digests", str(tmp_path / "d.json"), "--workers", "1", *extra]
    (tmp_path / "d.json").write_text(json.dumps(DIGESTS))
    return b.main(args, runner=builder)


def journal(tmp_path):
    return [json.loads(l) for l in (tmp_path / "r.jsonl").read_text().splitlines()]


def test_command_uses_make_env_with_repo_and_pr(tmp_path):
    cmd = b.command("getmoto/moto", 7365, tmp_path, "py")
    assert cmd[0] == "py" and cmd[1].endswith("make_env.py") and cmd[2:6] == ["--repo", "getmoto/moto", "--pr", "7365"]
    assert "--python" in b.command("a/b", 1, tmp_path, "py", {"python": "3.10"})


# --- states: exit 0 is not a result ---------------------------------------------------------------

def test_exit_zero_with_empty_test_sets_is_built_not_validated(tmp_path):
    run_main(tmp_path, FakeBuilder(f2p=()), n=1)
    assert journal(tmp_path)[0]["status"] == "built"


def test_validated_until_reviewed_and_only_approved_is_publishable(tmp_path):
    assert run_main(tmp_path, FakeBuilder(), n=1) == 0
    rec = journal(tmp_path)[0]
    assert rec["status"] == "validated" and rec["image_id"] == "sha256:img1"
    assert b.publishable(b.load_results(tmp_path / "r.jsonl"), tmp_path / "e") == []
    (tmp_path / "r.jsonl").unlink()
    run_main(tmp_path, FakeBuilder(verdict="keep"), n=1, )
    assert journal(tmp_path)[-1]["status"] == "approved"
    assert len(b.publishable(b.load_results(tmp_path / "r.jsonl"), tmp_path / "e")) == 1


def test_state_function():
    assert verify.env_state({"FAIL_TO_PASS": [], "quality_verdict": "keep"}) == "built"
    assert verify.env_state({"FAIL_TO_PASS": ["t"], "quality_verdict": "unreviewed"}) == "validated"
    assert verify.env_state({"FAIL_TO_PASS": ["t"], "quality_verdict": "keep-flagged"}) == "approved"
    assert verify.is_publishable({"FAIL_TO_PASS": ["t"], "quality_verdict": "keep"}) and not verify.is_publishable({"FAIL_TO_PASS": ["t"]})


def test_exit_zero_without_an_artifact_or_image_id_is_a_failure(tmp_path):
    run_main(tmp_path, FakeBuilder(write=False), n=1)
    assert journal(tmp_path)[0]["status"] == "failed"
    (tmp_path / "r.jsonl").unlink()
    run_main(tmp_path, FakeBuilder(image_id=""), n=1)
    assert journal(tmp_path)[0]["status"] == "failed" and "image id" in journal(tmp_path)[0]["why"]


def test_refused_failed_and_timeout_statuses(tmp_path):
    rec = {"id": "getmoto__moto-7365", "repo": "getmoto/moto"}
    assert b.run_one(rec, tmp_path, 5, FakeBuilder(1, out="x") if False else FakeBuilder(rc=1, out="refused: AI-tool marker in the issue"))["status"] == "refused"
    assert b.run_one(rec, tmp_path, 5, FakeBuilder(rc=1, out="docker build failed"))["status"] == "failed"
    assert "timeout" in b.run_one(rec, tmp_path, 5, FakeBuilder(timeout=True))["why"]
    assert b.run_one({"id": "bad"}, tmp_path, 5, FakeBuilder())["status"] == "refused"


# --- resume key and artifact check ----------------------------------------------------------------

def test_resume_skips_only_matching_key_with_intact_files(tmp_path, capsys):
    fb = FakeBuilder(verdict="keep")
    run_main(tmp_path, fb)
    assert len(fb.calls) == 3
    fb2 = FakeBuilder(verdict="keep")
    run_main(tmp_path, fb2)
    assert fb2.calls == [] and "0 to run" in capsys.readouterr().out.splitlines()[-2]


def test_changed_artifact_file_or_missing_file_forces_a_rebuild(tmp_path):
    run_main(tmp_path, FakeBuilder(), n=2)
    (tmp_path / "e" / "a__b-1" / "gold.patch").write_text("tampered")
    (tmp_path / "e" / "a__b-2" / "env.json").unlink()
    fb = FakeBuilder()
    run_main(tmp_path, fb, n=2)
    assert len(fb.calls) == 2


@pytest.mark.parametrize("change", ["commit", "builder", "spec", "digest"])
def test_key_covers_commits_builder_files_spec_and_base_digest(tmp_path, change, monkeypatch):
    run_main(tmp_path, FakeBuilder(), n=1)
    fb = FakeBuilder()
    args = {}
    extra = []
    if change == "commit":
        args["base_commit"] = "other"
    elif change == "builder":
        monkeypatch.setattr(b, "builder_hashes", lambda root=b.HERE: {"make_env.py": "changed"})
    elif change == "spec":
        extra = ["--python", "3.9"]
    else:
        DIGESTS["python:3.10-slim"] = "sha256:bbb"
    try:
        run_main(tmp_path, fb, *extra, n=1, **args)
    finally:
        DIGESTS["python:3.10-slim"] = "sha256:aaa"
    if change == "commit":
        pass
    assert len(fb.calls) == 1


def test_failed_is_retried_only_with_the_flag(tmp_path):
    run_main(tmp_path, FakeBuilder(rc=1, out="boom"), n=1)
    fb = FakeBuilder()
    run_main(tmp_path, fb, n=1)
    assert fb.calls == []
    assert run_main(tmp_path, fb, "--retry-failed", n=1) == 0 and len(fb.calls) == 1


def test_dry_run_lists_work(tmp_path, capsys):
    assert run_main(tmp_path, FakeBuilder(), "--dry-run") == 0
    assert "3 to run" in capsys.readouterr().out


# --- journal: torn tail ---------------------------------------------------------------------------

def test_torn_last_line_is_quarantined_and_does_not_block_restart(tmp_path):
    run_main(tmp_path, FakeBuilder(), n=1)
    with open(tmp_path / "r.jsonl", "a") as f:
        f.write('{"id": "a__b-9", "status": "va')  # crash in the middle of a write
    fb = FakeBuilder()
    assert run_main(tmp_path, fb, n=2) == 0
    assert len(fb.calls) == 1  # only a__b-2; a__b-1 is intact and skipped
    q = (tmp_path / "r.jsonl.quarantine").read_text()
    assert 'a__b-9' in q
    assert all("id" in r for r in journal(tmp_path))
    assert len(journal(tmp_path)) == 2


# --- process control ------------------------------------------------------------------------------

def test_timeout_kills_the_process_group_and_the_labelled_containers(tmp_path):
    marker = tmp_path / "pid"
    prog = ("import os, subprocess, sys, time\n"
            f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\nopen({str(marker)!r}, 'w').write(str(p.pid))\ntime.sleep(60)\n")
    cleaned = []
    with pytest.raises(subprocess.TimeoutExpired):
        b.run_group([sys.executable, "-c", prog], timeout=2)
    pid = int(marker.read_text())
    for _ in range(50):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    else:
        raise AssertionError("grandchild survived the timeout")
    rec = {"id": "a__b-1", "repo": "a/b"}
    out = b.run_one(rec, tmp_path, 1, FakeBuilder(timeout=True), cleanup=cleaned.append)
    assert out["status"] == "failed" and len(cleaned) == 1


def test_cancel_cleans_up_and_reraises(tmp_path):
    cleaned = []

    def runner(cmd, timeout=None, env=None):
        raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        b.run_one({"id": "a__b-1", "repo": "a/b"}, tmp_path, 5, runner, cleanup=cleaned.append)
    assert len(cleaned) == 1


def test_the_batch_id_reaches_the_builder_and_labels_test_containers(tmp_path):
    fb = FakeBuilder()
    b.run_one({"id": "a__b-1", "repo": "a/b"}, tmp_path, 5, fb, cleanup=lambda i: None)
    assert fb.calls[0][1]["G10_SWE_BATCH_ID"]
    assert "g10swe-batch" in Path(verify.__file__).read_text()


def test_a_moved_image_tag_is_refused_when_env_json_records_an_id(tmp_path, monkeypatch):
    def fake_run(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 0, "sha256:other\n", "")
    monkeypatch.setattr(verify.subprocess, "run", fake_run)
    monkeypatch.setattr(verify, "PLATFORM", None)
    env = {"image": "g10-swe/x:v1", "image_id": "sha256:recorded"}
    with pytest.raises(RuntimeError, match="records sha256:recorded"):
        verify.ensure_image(tmp_path, env)
    assert verify.ensure_image(tmp_path, {"image": "g10-swe/x:v1"}) == "sha256:other"  # older envs have no id: unchanged


def test_make_env_builds_in_staging_and_records_the_image_id():
    src = (Path(__file__).resolve().parent / "make_env.py").read_text()
    assert '".staging"' in src and "image_id=image_id" in src and src.index("env_dir.mkdir") < src.index("os.replace(env_dir, final_dir)")
