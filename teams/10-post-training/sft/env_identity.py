"""Environment identity of SWE and terminal records (acceptance check TOOL-04).

Every record built from an environment-bound source carries {image_digest, repo_commit, task_id, backend_kind}:
  image_digest  sha256:<64 lowercase hex> of the container image the task ran in (a tag is not an identity)
  repo_commit   the 40-hex commit of the repository the task starts from
  task_id       the source's task or instance id (letters, digits, _ . : @ / -, at most 200)
  backend_kind  recorded_transcript (the record is a stored transcript of a past run) or runnable_backend (a backend can run the task
                again). There is no default: a record that does not say which it is, is refused.
Missing or malformed values raise EnvIdentityError; callers turn that into a counted skip.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

KINDS = ("recorded_transcript", "runnable_backend")
DIGEST_RE = re.compile(r"sha256:[0-9a-f]{64}")
COMMIT_RE = re.compile(r"[0-9a-f]{40}")
TASK_RE = re.compile(r"[A-Za-z0-9_.:@/-]{1,200}")
_IMAGE_DIGEST_RE = re.compile(r"@(sha256:[0-9a-f]{64})")
KEYS = ("image_digest", "repo_commit", "task_id", "backend_kind")

# Where a source row keeps each value: first present key wins. SWE-bench names first (the swe-envs folders use them).
COLUMNS = {
    "task_id": ("instance_id", "task_id"),
    "repo_commit": ("base_commit", "repo_commit", "commit"),
    "image_digest": ("image_digest", "image_name", "docker_image", "image"),
}


class EnvIdentityError(ValueError):
    pass


def _digest(value: object) -> str:
    if not isinstance(value, str) or not value:
        raise EnvIdentityError("image_digest is missing")
    if DIGEST_RE.fullmatch(value):
        return value
    m = _IMAGE_DIGEST_RE.search(value)          # an image reference pinned by digest: name@sha256:...
    if m and _IMAGE_DIGEST_RE.fullmatch(value[m.start():]):
        return m.group(1)
    raise EnvIdentityError("image_digest must be sha256:<64 lowercase hex> or an image reference pinned with @sha256:<64 hex> (a tag is not an identity)")


def make(image_digest: str, repo_commit: str, task_id: str, backend_kind: str) -> dict:
    """backend_kind has no default."""
    if backend_kind not in KINDS or not isinstance(backend_kind, str):
        raise EnvIdentityError(f"backend_kind must be one of {KINDS}")
    if not isinstance(repo_commit, str) or not COMMIT_RE.fullmatch(repo_commit):
        raise EnvIdentityError("repo_commit must be 40 lowercase hex characters")
    if not isinstance(task_id, str) or not TASK_RE.fullmatch(task_id):
        raise EnvIdentityError("task_id must match [A-Za-z0-9_.:@/-]{1,200}")
    return {"image_digest": _digest(image_digest), "repo_commit": repo_commit, "task_id": task_id, "backend_kind": backend_kind}


def validate(identity: object) -> dict:
    if not isinstance(identity, dict) or set(identity) != set(KEYS):
        raise EnvIdentityError(f"an environment identity is an object with exactly the keys {KEYS}")
    return make(identity["image_digest"], identity["repo_commit"], identity["task_id"], identity["backend_kind"])


def from_row(row: dict, backend_kind: str, columns: dict | None = None) -> dict:
    """The identity of a source row, read from its columns (see COLUMNS). A missing value names the field."""
    cols = columns or COLUMNS
    got = {}
    for field in ("task_id", "repo_commit", "image_digest"):
        for key in cols[field]:
            if row.get(key) is not None:
                got[field] = row[key]
                break
        else:
            raise EnvIdentityError(f"{field} is missing (looked for {', '.join(cols[field])})")
    return make(got["image_digest"], got["repo_commit"], got["task_id"], backend_kind)


def from_swe_env_dir(folder) -> dict:
    """A runnable SWE environment folder (swe-envs/<instance_id>/): env.json for the task and commit, the Dockerfile's FROM line for the
    image digest. The base image must be pinned by digest."""
    folder = Path(folder)
    env = json.loads((folder / "env.json").read_text(encoding="utf-8"))
    digest = None
    for line in (folder / "Dockerfile").read_text(encoding="utf-8").splitlines():
        if line.strip().upper().startswith("FROM "):
            m = _IMAGE_DIGEST_RE.search(line)
            digest = m.group(1) if m else None
            break
    if digest is None:
        raise EnvIdentityError("the Dockerfile's FROM line has no pinned image digest")
    return make(digest, env.get("base_commit"), env.get("instance_id"), "runnable_backend")
