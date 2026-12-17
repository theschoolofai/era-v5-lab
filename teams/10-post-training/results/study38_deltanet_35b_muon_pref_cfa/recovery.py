"""Durable restore boundary around the original Study 15B learner."""
from pathlib import Path
import json
import os
import stat
import time

from study_io import digest, json_bytes


def require_private(path, mode):
    info = path.lstat()
    if info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) != mode or path.is_symlink():
        raise RuntimeError("checkpoint permissions failed")


def prepare(root):
    root.mkdir(mode=0o700, exist_ok=False)
    require_private(root, 0o700)


def write_private(path, payload):
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as handle:
        handle.write(payload)


class Checkpoint:
    def __init__(self, root, arm):
        self.root = Path(root)
        self.state = self.root / f"{arm}.pt"
        self.manifest = self.root / f"{arm}.json"

    def stage(self, learner, identity, training):
        require_private(self.root, 0o700)
        if self.state.exists() or self.manifest.exists():
            raise RuntimeError("checkpoint already exists")
        learner.save(self.state)
        self.state.chmod(0o600)
        sha = digest(self.state)
        size = self.state.stat().st_size
        write_private(self.manifest, json_bytes({
            "identity": identity, "sha256": sha, "bytes": size, "training": training,
        }))
        return sha, size

    def restore(self, learner, identity, expected_sha=None):
        require_private(self.root, 0o700)
        for file in (self.manifest, self.state):
            require_private(file, 0o600)
        record = json.loads(self.manifest.read_text())
        sha = digest(self.state)
        if (record["identity"] != identity or record["sha256"] != sha
                or record["bytes"] != self.state.stat().st_size
                or (expected_sha is not None and sha != expected_sha)):
            raise RuntimeError("checkpoint identity or content mismatch")
        learner.load(self.state)
        return record

    def remove(self, commit):
        self.state.unlink()
        self.manifest.unlink()
        commit()


def durable_restore(checkpoint, learner, identity, training, commit, reload):
    start = time.monotonic()
    sha, size = checkpoint.stage(learner, identity, training)
    saved = time.monotonic()
    commit()
    committed = time.monotonic()
    reload()
    reloaded = time.monotonic()
    checkpoint.restore(learner, identity, sha)
    restored = time.monotonic()
    return {
        "sha256": sha, "bytes": size, "verified": True,
        "save_seconds": saved - start, "commit_seconds": committed - saved,
        "reload_seconds": reloaded - committed, "restore_seconds": restored - reloaded,
    }
