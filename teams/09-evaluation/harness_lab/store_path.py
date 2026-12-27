"""The folder of a run in Team 7's checkpoint store: a local or mounted path, or ``s3://bucket/prefix/<run_id>``.

In simple words: ``eval_watcher.py`` and ``run_lab_ckpt.py`` read a few small files of a run (``commits.jsonl``,
``latest.json``, ``MANIFEST.json``). ``run_folder()`` gives them a ``Path`` for a folder on disk, as before, and an
``S3Path`` for an S3 store. An S3Path has the few read calls of ``Path`` those scripts use, so they need no second code
path. The weights are not read here: Team 7's ``export_safetensors()`` downloads and checks them, from either store.

It reads through Team 7's ``open_store()`` (``07-infrastructure/ckpt/store.py``), so the endpoint, region and keys come
from the same ``V5_S3_*`` settings as the trainer's, and else from the node's role. It never writes and never lists.

A missing object and a store that did not answer are kept apart, as for a mount: a missing one is ``exists()`` False or
FileNotFoundError; everything else (no network, no access, throttling after the retries) is an OSError.
"""
from __future__ import annotations

import sys
from pathlib import Path

TEAM07 = Path(__file__).resolve().parents[2] / "07-infrastructure"
S3 = "s3://"


class S3Path:
    """One object, or the run folder itself, in an S3 store. Read-only."""

    def __init__(self, root: str, store, key: str = ""):
        self._root, self._store, self._key = root, store, key

    def __truediv__(self, name) -> "S3Path":
        return S3Path(self._root, self._store, f"{self._key}/{name}" if self._key else str(name))

    def as_posix(self) -> str:
        return f"{self._root}/{self._key}" if self._key else self._root

    __str__ = as_posix

    def __repr__(self) -> str:
        return f"S3Path({self.as_posix()!r})"

    @property
    def name(self) -> str:
        return self.as_posix().rsplit("/", 1)[1]

    def resolve(self) -> "S3Path":
        return self

    def exists(self) -> bool:
        try:
            return self._store.exists(self._key)
        except Exception as e:  # noqa: BLE001 - whatever the S3 library raised, the store did not answer the question
            raise OSError(f"{self}: {type(e).__name__}: {e}") from e

    def read_if_changed(self, version=None) -> tuple:
        """(bytes, version), or (None, version) when the object still has the version of an earlier read. One request,
        with no body when nothing changed."""
        try:
            raw, now = self._store.get_bytes_if_changed(self._key, version)
        except Exception as e:  # noqa: BLE001 - as above
            raise OSError(f"{self}: {type(e).__name__}: {e}") from e
        if now is None:
            raise FileNotFoundError(f"{self} not found")
        return raw, now

    def read_bytes(self) -> bytes:
        return self.read_if_changed()[0]

    def read_text(self, encoding: str = "utf-8") -> str:
        return self.read_bytes().decode(encoding)


def run_folder(given: str | Path) -> Path | S3Path:
    """``<remote_root>/<run_id>`` as the caller wrote it. Give it the string: ``Path`` would turn s3:// into s3:/.
    ValueError for an s3:// address without a bucket and a run id; ImportError when boto3 is not installed."""
    text = str(given)
    if not text.startswith(S3):
        return Path(text)
    parts = text[len(S3):].rstrip("/").split("/")
    if len(parts) < 2 or not all(parts):
        raise ValueError(f"{text!r} is not s3://<bucket>/[<prefix>/]<run_id>")
    if str(TEAM07) not in sys.path:
        sys.path.append(str(TEAM07))
    from ckpt.store import open_store

    root = S3 + "/".join(parts)
    return S3Path(root, open_store(root))
