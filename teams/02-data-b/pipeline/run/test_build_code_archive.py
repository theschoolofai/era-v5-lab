"""build_code_archive.sh: the same commit gives the same bytes, the commit is written into the archive, and a tree without the native shard reader is refused (review a91c74fc).
The archive holds the commit's own bytes whatever the builder's git does to line ends: core.autocrlf=true (Git for Windows' default) gave every text file CRLF, so
the archive was not the commit's code and its sha256 not the one other machines build; an attribute or filter that changes, adds or leaves out a file refuses the build."""
import hashlib
import os
import subprocess
import tarfile
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "build_code_archive.sh"


def git(repo, *a):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()


def make_repo(tmp_path, with_loader=True, extra=(), attributes=None):
    r = tmp_path / "repo"
    files = ["teams/02-data-b/pipeline/run/run_manifest.py", "teams/02-data-b/pipeline/stream_v1.py", "teams/01-data-a/shards/shard_writer.py"] + (["teams/06-performance/dataio/loader.py"] if with_loader else []) + list(extra)
    for f in files:
        (r / f).parent.mkdir(parents=True, exist_ok=True)
        (r / f).write_text("# " + f + "\n")
    if attributes is not None:  # a .gitattributes committed in the tree
        (r / "teams" / ".gitattributes").write_text(attributes)
    git(r, "init", "-q")
    git(r, "add", "-A")
    git(r, "commit", "-q", "-m", "x")
    return r, git(r, "rev-parse", "HEAD")


def build(r, commit, out, env=None):
    return subprocess.run(["bash", str(SCRIPT), str(r), commit, str(out)], capture_output=True, text=True, env=env)


def with_git_config(**config):
    """The environment of a builder whose git has these settings (GIT_CONFIG_COUNT: as if in their global config)."""
    env = dict(os.environ, GIT_CONFIG_COUNT=str(len(config)))
    for i, (k, v) in enumerate(config.items()):
        env[f"GIT_CONFIG_KEY_{i}"], env[f"GIT_CONFIG_VALUE_{i}"] = k.replace("_", "."), v
    return env


def test_the_same_commit_gives_the_same_bytes_and_carries_its_commit(tmp_path):
    r, c = make_repo(tmp_path)
    (r / "untracked.txt").write_text("not in the commit")
    a, b = tmp_path / "a.tgz", tmp_path / "b.tgz"
    ra = build(r, c, a)
    assert ra.returncode == 0 and f"BUNDLE_COMMIT {c}" in ra.stdout
    assert build(r, c, b).returncode == 0 and a.read_bytes() == b.read_bytes()
    assert f"CODE_SHA256 {hashlib.sha256(a.read_bytes()).hexdigest()}" in ra.stdout
    with tarfile.open(a) as t:
        assert t.extractfile("teams/BUNDLE_COMMIT").read().decode() == c and not any("untracked" in n for n in t.getnames())


def test_a_tree_without_the_native_shard_reader_or_a_bad_commit_is_refused(tmp_path):
    r, c = make_repo(tmp_path, with_loader=False)
    out = build(r, c, tmp_path / "x.tgz")
    assert out.returncode == 2 and "dataio/loader.py" in out.stderr
    assert build(r, "abc", tmp_path / "y.tgz").returncode == 2


BUILDERS = {   # a builder's git settings, and the .gitattributes of the tree they act on
    "core.autocrlf=true": ({"core_autocrlf": "true"}, None),
    "core.eol=crlf, the tree text=auto": ({"core_eol": "crlf"}, "* text=auto\n"),
}


@pytest.mark.parametrize("case", BUILDERS)
def test_a_builder_whose_git_writes_crlf_gets_the_commits_bytes(tmp_path, case):
    config, attributes = BUILDERS[case]
    r, c = make_repo(tmp_path, attributes=attributes)
    a, b = tmp_path / "a.tgz", tmp_path / "b.tgz"
    assert build(r, c, a).returncode == 0
    out = build(r, c, b, env=with_git_config(**config))
    assert out.returncode == 0, out.stderr
    assert b.read_bytes() == a.read_bytes() and f"CODE_SHA256 {hashlib.sha256(a.read_bytes()).hexdigest()}" in out.stdout
    with tarfile.open(b) as t:
        assert b"\r" not in t.extractfile("teams/02-data-b/pipeline/run/run_manifest.py").read()


CHANGED = {   # what this machine's git does to the archive: the attribute (in .git/info/attributes) and the repo's config
    "an eol attribute": ("* text eol=crlf\n", {}),
    "a smudge filter": ("*.py filter=up\n", {"filter.up.smudge": "tr a-z A-Z"}),
    "export-ignore": ("teams/README.md export-ignore\n", {}),
}


@pytest.mark.parametrize("case", CHANGED)
def test_an_archive_whose_files_are_not_the_commits_is_refused(tmp_path, case):
    attributes, config = CHANGED[case]
    r, c = make_repo(tmp_path, extra=["teams/README.md"])
    (r / ".git" / "info").mkdir(exist_ok=True)
    (r / ".git" / "info" / "attributes").write_text(attributes)
    for k, v in config.items():
        git(r, "config", k, v)
    out = build(r, c, tmp_path / "x.tgz")
    assert out.returncode == 2 and f"refused: the extracted tree is not {c}'s" in out.stderr, out.stderr
    assert not (tmp_path / "x.tgz").exists()
