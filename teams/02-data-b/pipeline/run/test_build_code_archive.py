"""build_code_archive.sh: the same commit gives the same bytes, the commit is written into the archive, and a tree without the native shard reader is refused (review a91c74fc)."""
import hashlib
import subprocess
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "build_code_archive.sh"


def git(repo, *a):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()


def make_repo(tmp_path, with_loader=True):
    r = tmp_path / "repo"
    files = ["teams/02-data-b/pipeline/run/run_manifest.py", "teams/02-data-b/pipeline/stream_v1.py", "teams/01-data-a/shards/shard_writer.py"] + (["teams/06-performance/dataio/loader.py"] if with_loader else [])
    for f in files:
        (r / f).parent.mkdir(parents=True, exist_ok=True)
        (r / f).write_text("# " + f + "\n")
    git(r, "init", "-q")
    git(r, "add", "-A")
    git(r, "commit", "-q", "-m", "x")
    return r, git(r, "rev-parse", "HEAD")


def build(r, commit, out):
    return subprocess.run(["bash", str(SCRIPT), str(r), commit, str(out)], capture_output=True, text=True)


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
