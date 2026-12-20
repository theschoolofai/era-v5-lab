"""Build many SWE environments from a candidate list (the output of rl-data/build_hub_tasks.py for swe_gym, swe_rebench or swe_rebench_v2).

A candidate is only a discovery row. This driver turns each one into the call `make_env.py --repo OWNER/REPO --pr N`, runs the calls in parallel with a time limit each, and
appends one journal line per finished candidate to a results file. make_env.py does the gold check itself and refuses what it cannot rebuild; this file never loosens a rule.

Resume key. Each candidate gets key = sha256 of: the candidate's input commits (and its id), the sha256 of every builder file (make_env.py, verify.py,
import_pool.py, fetch_gh_cache.py), the environment spec (python, deps, targets, build-tools date, platform) and the digests of the base images the build could
use. A journal line carries its key. A candidate is skipped only when a line with the SAME key exists and, for a built artifact, every artifact file is still on
disk with the recorded size and sha256. Change a builder file, the spec, a commit or a base image digest and the candidate is built again.

States. refused / failed: the journal says why. built: the folder is complete and has an image id but no FAIL_TO_PASS test. validated: the gold check found
one. approved: validated and quality_verdict is keep or keep-flagged. Process exit 0 alone is none of these: the artifact is read back and its state comes from
env.json. Only approved is publishable (`publishable()`). make_env.py builds in `.staging/` and moves a folder into place only after validation.

Journal. One line per COMPLETE artifact (or per refusal or failure), appended and fsynced after the artifact exists. A torn or unreadable line is moved to
`<results>.quarantine` and the journal is rewritten without it, so a crash in the middle of a write never blocks a restart.

Time limit and cancel. Each build runs in its own process group; on timeout, Ctrl-C or any error the whole group is killed, and so are the test containers the
build started (they carry the label g10swe-batch=<id>).

usage: python3 batch_make_envs.py --candidates swe_gym.jsonl --out-dir ENVS --results results.jsonl [--workers 4] [--limit N] [--timeout 1800] [--retry-failed] [--dry-run]
       [--python 3.10] [--deps "x y"] [--build-tools-date D] [--platform linux/amd64] [--base-digests digests.json]
needs: Docker, network, and `gh` logged in on the machine that runs it (make_env.py reads the PR and the issue from GitHub).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ID = re.compile(r"^(?P<owner>[^/\s]+?)__(?P<repo>[^/\s]+)-(?P<pr>\d+)$")
BUILDER_FILES = ("make_env.py", "verify.py", "import_pool.py", "fetch_gh_cache.py")
COMMIT_FIELDS = ("base_commit", "pr_head_commit", "head_commit", "head_sha", "merge_commit", "merge_commit_sha")
ARTIFACT_FILES = ("env.json", "Dockerfile", "gold.patch", "test.patch", "issue.md", "requirements.lock")
SPEC_FIELDS = ("python", "deps", "targets", "build_tools_date", "platform")
BASE_IMAGE_TAGS = ("python:3.8-slim", "python:3.9-slim", "python:3.10-slim", "golang:1.21-bookworm")


def parse_candidate(rec: dict) -> tuple[str, int]:
    """(owner/repo, pr number) of a candidate row. The id is OWNER__REPO-N (SWE-bench style); the repo field must agree with it."""
    m = ID.match(rec.get("id") or rec.get("instance_id") or "")
    if not m:
        raise ValueError(f"id {rec.get('id')!r} is not OWNER__REPO-N")
    repo = f"{m['owner']}/{m['repo']}"
    if rec.get("repo") and rec["repo"].lower() != repo.lower():
        raise ValueError(f"repo {rec['repo']!r} does not match the id {rec.get('id')!r}")
    return repo, int(m["pr"])


def instance_id(rec: dict) -> str:
    repo, pr = parse_candidate(rec)
    return f"{repo.replace('/', '__')}-{pr}".lower()


def command(repo: str, pr: int, out_dir: Path, python: str = sys.executable, spec: dict | None = None) -> list[str]:
    cmd = [python, str(HERE / "make_env.py"), "--repo", repo, "--pr", str(pr), "--out-dir", str(out_dir)]
    spec = spec or {}
    for field, flag in (("python", "--python"), ("deps", "--deps"), ("targets", "--targets"), ("build_tools_date", "--build-tools-date"),
                        ("platform", "--platform")):
        if spec.get(field):
            cmd += [flag, str(spec[field])]
    return cmd


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def builder_hashes(root: Path = HERE) -> dict[str, str]:
    return {f: file_sha256(root / f) for f in BUILDER_FILES if (root / f).exists()}


def candidate_key(rec: dict, spec: dict, hashes: dict[str, str], base_digests: dict[str, str]) -> str:
    commits = {f: rec[f] for f in COMMIT_FIELDS if rec.get(f)}
    body = {"id": rec.get("id") or rec.get("instance_id"), "commits": commits, "builders": hashes,
            "spec": {f: spec.get(f) or "" for f in SPEC_FIELDS}, "base_digests": base_digests}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def resolve_base_digests(spec: dict, digest_fn: Callable[[str], str] | None = None) -> dict[str, str]:
    """Digests of the base images this spec could use (the one python version when it is pinned, else all)."""
    if digest_fn is None:
        import make_env
        digest_fn = make_env.image_digest
    py = spec.get("python")
    tags = [f"python:{py}-slim"] if py else list(BASE_IMAGE_TAGS)
    return {t: digest_fn(t) for t in tags}


def describe_artifact(env_dir: Path) -> dict:
    files = {}
    for name in ARTIFACT_FILES:
        p = env_dir / name
        if p.exists():
            files[name] = {"size": p.stat().st_size, "sha256": file_sha256(p)}
    return files


def artifact_intact(out_dir: Path, rec: dict) -> bool:
    """True if the folder named in a journal record still has every recorded file with the recorded size and sha256."""
    files = rec.get("artifact", {}).get("files")
    if not files or "env.json" not in files:
        return False
    d = out_dir / rec["instance_id"]
    for name, meta in files.items():
        p = d / name
        if not p.is_file() or p.stat().st_size != meta["size"] or file_sha256(p) != meta["sha256"]:
            return False
    return True


# --- process control ----------------------------------------------------------------------------

def _kill_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def kill_labelled_containers(batch_id: str, runner=subprocess.run) -> None:
    """Kill test containers a killed build left behind (docker run survives the death of its client)."""
    try:
        ids = runner(["docker", "ps", "-q", "--filter", f"label=g10swe-batch={batch_id}"], capture_output=True, text=True, timeout=30).stdout.split()
        if ids:
            runner(["docker", "kill", *ids], capture_output=True, text=True, timeout=60)
    except Exception:  # noqa: BLE001  (docker missing or slow: nothing more to do)
        pass


def run_group(cmd: list[str], timeout: int, env: dict | None = None) -> subprocess.CompletedProcess:
    """Run cmd in its own process group; kill the whole group on timeout and on any interruption."""
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env, start_new_session=True)
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill_group(proc)
        proc.communicate()
        raise
    except BaseException:
        _kill_group(proc)
        proc.communicate()
        raise
    finally:
        _kill_group(proc)  # a build that exited but left children behind
    return subprocess.CompletedProcess(cmd, proc.returncode, out, err)


# --- one candidate ----------------------------------------------------------------------------

def run_one(rec: dict, out_dir: Path, timeout: int, runner=run_group, spec: dict | None = None, key: str = "",
            cleanup: Callable[[str], None] = kill_labelled_containers) -> dict:
    spec = spec or {}
    try:
        repo, pr = parse_candidate(rec)
    except ValueError as exc:
        return {"id": rec.get("id"), "key": key, "status": "refused", "why": str(exc)}
    base = {"id": rec["id"], "key": key, "repo": repo, "pr": pr, "instance_id": instance_id(rec)}
    batch_id = uuid.uuid4().hex[:12]
    env = {**os.environ, "G10_SWE_BATCH_ID": batch_id}
    try:
        p = runner(command(repo, pr, out_dir, spec=spec), timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        cleanup(batch_id)
        return {**base, "status": "failed", "why": f"timeout after {timeout}s"}
    except BaseException:
        cleanup(batch_id)
        raise
    cleanup(batch_id)
    tail = ((p.stdout or "") + (p.stderr or "")).strip().splitlines()[-1:] or [""]
    if p.returncode != 0:
        # make_env.py exits non-zero when it refuses a PR (a rule) and when something broke; the last line says which
        status = "refused" if re.search(r"refus|not allowed|marker|licen[cs]e|benchmark", tail[0], re.I) else "failed"
        return {**base, "status": status, "why": tail[0][:300]}
    # exit 0 is not a result: read the artifact back
    env_dir = out_dir / base["instance_id"]
    try:
        import verify
        env_json = verify.load_env(env_dir)
    except (OSError, ValueError) as exc:
        return {**base, "status": "failed", "why": f"exit 0 but no readable env.json: {exc}"}
    state = verify.env_state(env_json)
    if not env_json.get("image_id"):
        return {**base, "status": "failed", "why": "exit 0 but env.json records no image id"}
    return {**base, "status": state, "why": "", "artifact": {"files": describe_artifact(env_dir)},
            "image_id": env_json["image_id"], "image": env_json.get("image"), "base_image": env_json.get("base_image")}


# --- journal -------------------------------------------------------------------------------------

def load_results(path: Path) -> dict[str, dict]:
    """id -> last good record. A line that is not a JSON object with an id goes to <path>.quarantine, and the journal is rewritten without it."""
    out: dict[str, dict] = {}
    if not path.exists():
        return out
    good, bad = [], []
    for raw in path.read_bytes().split(b"\n"):
        if not raw.strip():
            continue
        try:
            r = json.loads(raw)
            if not isinstance(r, dict) or "id" not in r:
                raise ValueError("not a record")
            good.append(raw)
            out[r["id"]] = r
        except ValueError:
            bad.append(raw)
    if bad:
        with open(path.with_name(path.name + ".quarantine"), "ab") as q:
            for raw in bad:
                q.write(raw + b"\n")
            q.flush()
            os.fsync(q.fileno())
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "wb") as f:
            f.write(b"".join(g + b"\n" for g in good))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    return out


def append_record(f, rec: dict) -> None:
    f.write(json.dumps(rec, sort_keys=True) + "\n")
    f.flush()
    os.fsync(f.fileno())


def is_done(prev: dict | None, key: str, out_dir: Path, retry_failed: bool) -> bool:
    if not prev or prev.get("key") != key:
        return False
    st = prev.get("status")
    if st == "refused":
        return True
    if st == "failed":
        return not retry_failed
    if st in ("built", "validated", "approved"):
        return artifact_intact(out_dir, prev)
    return False


def publishable(results: dict[str, dict], out_dir: Path) -> list[dict]:
    """Only approved artifacts whose files still match the journal."""
    return [r for r in results.values() if r.get("status") == "approved" and artifact_intact(out_dir, r)]


def main(argv=None, runner=run_group, digest_fn: Callable[[str], str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidates", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--retry-failed", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--python")
    ap.add_argument("--deps", default="")
    ap.add_argument("--targets", default="")
    ap.add_argument("--build-tools-date", dest="build_tools_date")
    ap.add_argument("--platform")
    ap.add_argument("--base-digests", type=Path, help="JSON {image tag: sha256 digest}; skips asking the registry")
    a = ap.parse_args(argv)
    spec = {f: getattr(a, f) for f in SPEC_FIELDS}
    recs = [json.loads(l) for l in a.candidates.read_text(encoding="utf-8").splitlines() if l.strip()]
    hashes = builder_hashes()
    if a.base_digests:
        base_digests = json.loads(a.base_digests.read_text(encoding="utf-8"))
    elif a.dry_run:
        base_digests = {"(not resolved in a dry run)": ""}
    else:
        base_digests = resolve_base_digests(spec, digest_fn)
    done = load_results(a.results)
    todo, keys = [], {}
    for r in recs:
        keys[r.get("id")] = candidate_key(r, spec, hashes, base_digests)
        if not is_done(done.get(r.get("id")), keys[r.get("id")], a.out_dir, a.retry_failed):
            todo.append(r)
    if a.limit:
        todo = todo[: a.limit]
    print(f"{len(recs)} candidates, {len(recs) - len(todo)} already done or beyond --limit, {len(todo)} to run")
    if a.dry_run:
        for r in todo[:5]:
            print(" ".join(command(*parse_candidate(r), a.out_dir, spec=spec)))
        return 0
    a.out_dir.mkdir(parents=True, exist_ok=True)
    a.results.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    with a.results.open("a", encoding="utf-8") as f, ThreadPoolExecutor(a.workers) as ex:
        def work(r):
            res = run_one(r, a.out_dir, a.timeout, runner, spec, keys[r.get("id")])
            with lock:
                append_record(f, res)  # one durable record per finished candidate, written after its artifact exists
            print(res["status"], res["id"], res.get("why", "")[:100], flush=True)
            return res
        futures = [ex.submit(work, r) for r in todo]
        try:
            for fu in futures:
                fu.result()
        except BaseException:
            for fu in futures:
                fu.cancel()
            raise
    final = load_results(a.results)
    counts = {s: sum(1 for r in final.values() if r["status"] == s) for s in ("approved", "validated", "built", "refused", "failed")}
    counts["publishable"] = len(publishable(final, a.out_dir))
    print(json.dumps(counts))
    return 0 if counts["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
