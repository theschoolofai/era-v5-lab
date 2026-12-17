import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import batch_make_envs as b


def test_parse_candidate_reads_owner_repo_and_pr():
    assert b.parse_candidate({"id": "getmoto__moto-7365", "repo": "getmoto/moto"}) == ("getmoto/moto", 7365)
    assert b.parse_candidate({"instance_id": "python-poetry__tomlkit-236"}) == ("python-poetry/tomlkit", 236)


@pytest.mark.parametrize("rec", [{"id": "nonsense"}, {"id": "a__b-x"}, {"id": "a__b-1", "repo": "other/b"}, {}])
def test_parse_candidate_refuses_a_bad_row(rec):
    with pytest.raises(ValueError):
        b.parse_candidate(rec)


class Fake:
    def __init__(self, rc=0, out="", timeout=False):
        self.rc, self.out, self.timeout, self.calls = rc, out, timeout, []

    def __call__(self, cmd, **kw):
        self.calls.append(cmd)
        if self.timeout:
            raise subprocess.TimeoutExpired(cmd, 1)
        return subprocess.CompletedProcess(cmd, self.rc, self.out, "")


def test_run_one_statuses(tmp_path):
    rec = {"id": "getmoto__moto-7365", "repo": "getmoto/moto"}
    assert b.run_one(rec, tmp_path, 5, Fake(0))["status"] == "ok"
    assert b.run_one(rec, tmp_path, 5, Fake(1, "refused: AI-tool marker in the issue"))["status"] == "refused"
    assert b.run_one(rec, tmp_path, 5, Fake(1, "docker build failed"))["status"] == "failed"
    assert "timeout" in b.run_one(rec, tmp_path, 5, Fake(timeout=True))["why"]
    assert b.run_one({"id": "bad"}, tmp_path, 5, Fake(0))["status"] == "refused"


def test_command_uses_make_env_with_repo_and_pr(tmp_path):
    cmd = b.command("getmoto/moto", 7365, tmp_path, "py")
    assert cmd[0] == "py" and cmd[1].endswith("make_env.py") and cmd[2:6] == ["--repo", "getmoto/moto", "--pr", "7365"]


def test_dry_run_lists_work_and_resume_skips_finished(tmp_path, capsys):
    cands = tmp_path / "c.jsonl"
    cands.write_text("".join(json.dumps({"id": f"a__b-{i}", "repo": "a/b"}) + "\n" for i in range(1, 5)))
    res = tmp_path / "r.jsonl"
    res.write_text(json.dumps({"id": "a__b-1", "status": "ok"}) + "\n" + json.dumps({"id": "a__b-2", "status": "failed"}) + "\n")
    assert b.main(["--candidates", str(cands), "--out-dir", str(tmp_path / "e"), "--results", str(res), "--dry-run"]) == 0
    assert "2 to run" in capsys.readouterr().out          # 3 and 4; 1 is ok, 2 failed (not retried by default)
    assert b.main(["--candidates", str(cands), "--out-dir", str(tmp_path / "e"), "--results", str(res), "--dry-run", "--retry-failed"]) == 0
    assert "3 to run" in capsys.readouterr().out
