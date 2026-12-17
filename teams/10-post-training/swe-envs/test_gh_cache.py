import json, os, pathlib, sys
import pytest
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import make_env as m
import fetch_gh_cache as f


@pytest.fixture
def fake_gh(monkeypatch):
    calls = []

    def sh(cmd, **kw):
        calls.append(cmd)
        if "graphql" in cmd:
            return json.dumps({"data": {"repository": {"pullRequest": {"closingIssuesReferences": {"nodes": [{"number": 7}]}}}}})
        return json.dumps({"called": cmd[-1]})
    monkeypatch.setattr(m, "sh", sh)
    return calls


def test_no_cache_env_calls_gh_every_time(fake_gh, monkeypatch):
    monkeypatch.delenv("G10_GH_CACHE", raising=False)
    m.gh_json("repos/a/b/pulls/1"); m.gh_json("repos/a/b/pulls/1")
    assert len(fake_gh) == 2


def test_cache_saves_then_serves_without_gh(fake_gh, monkeypatch, tmp_path):
    monkeypatch.setenv("G10_GH_CACHE", str(tmp_path))
    assert m.gh_json("repos/a/b/pulls/1") == {"called": "repos/a/b/pulls/1"}
    assert m.gh_graphql_issues("a", "b", 1) == [{"number": 7}]
    n = len(fake_gh)
    monkeypatch.setenv("G10_GH_OFFLINE", "1")
    assert m.gh_json("repos/a/b/pulls/1") == {"called": "repos/a/b/pulls/1"} and m.gh_graphql_issues("a", "b", 1) == [{"number": 7}]
    assert len(fake_gh) == n


def test_offline_with_a_missing_answer_is_an_error_not_a_call(fake_gh, monkeypatch, tmp_path):
    monkeypatch.setenv("G10_GH_CACHE", str(tmp_path)); monkeypatch.setenv("G10_GH_OFFLINE", "1")
    with pytest.raises(RuntimeError, match="offline"):
        m.gh_json("repos/a/b/pulls/2")
    assert fake_gh == []


def test_fetch_script_saves_the_four_answers_and_skips_bad_lines(fake_gh, monkeypatch, tmp_path, capsys):
    cand = tmp_path / "c.jsonl"
    cand.write_text(json.dumps({"id": "pallets__click-1934"}) + "\n" + "{bad json\n")
    assert f.main(["--candidates", str(cand), "--cache-dir", str(tmp_path / "gc")]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["saved"] == 1 and out["skipped"] == 1
    assert len(list((tmp_path / "gc").glob("*.json"))) == 4
    monkeypatch.setenv("G10_GH_CACHE", str(tmp_path / "gc")); monkeypatch.setenv("G10_GH_OFFLINE", "1")
    assert m.gh_json("repos/pallets/click/pulls/1934/commits")


def test_image_digest_falls_back_to_the_pulled_image_when_buildx_is_missing(monkeypatch):
    seen = []

    def sh(cmd, **kw):
        seen.append(cmd[:3])
        if cmd[:2] == ["docker", "buildx"]:
            raise m.subprocess.CalledProcessError(1, cmd)
        if cmd[:2] == ["docker", "pull"]:
            return ""
        return json.dumps(["python@sha256:" + "ab" * 32])
    monkeypatch.setattr(m, "sh", sh)
    assert m.image_digest("python:3.10-slim") == "sha256:" + "ab" * 32
    assert seen[0][:2] == ["docker", "buildx"] and seen[1][:2] == ["docker", "pull"]


def test_image_digest_uses_buildx_when_present(monkeypatch):
    monkeypatch.setattr(m, "sh", lambda cmd, **kw: "Name: x\nDigest:   sha256:" + "cd" * 32 + "\n")
    assert m.image_digest("python:3.10-slim") == "sha256:" + "cd" * 32
