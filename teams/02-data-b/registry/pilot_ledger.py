"""Durable pilot ledger (V2-PK-006): one ceiling per PILOT dataset, shared by every queue build and worker.

A JSON file under an exclusive file lock. It holds, per dataset:
  reserved  {file key: bytes}   a file is reserved once, keyed by revision, path and sha256; asking again is a no-op
                                (idempotent), so repeated or concurrent queue builds never double-reserve content
  attempts  {file key: n}       every tried part adds one here; a retry is cost, never new supply
  tokens    {part id: n}        kept native tokens of finished parts, charged once per part, after encoding
Byte reservations stop at the dataset's byte ceiling; token charges stop at its token ceiling. Promotion of a pilot is an
explicit edit of the registry ceilings, never a side effect.
"""
import contextlib
import fcntl
import json
import os
from pathlib import Path


class PilotExhausted(ValueError):
    pass


@contextlib.contextmanager
def _locked(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path) + ".lock", os.O_CREAT | os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        yield data
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    finally:
        os.close(fd)


def file_key(row):
    return f"{row['revision']}:{row['path']}:{row['sha256']}"


def _ds(data, dataset):
    return data.setdefault(dataset, {"reserved": {}, "attempts": {}, "tokens": {}})


def reserve(path, dataset, ceiling_bytes, rows):
    """Reserve `rows` (in list order) against the dataset's byte ceiling. Returns the rows that are reserved (new or
    already so). The cut is a prefix: nothing after the first row that does not fit."""
    kept = []
    with _locked(path) as data:
        d = _ds(data, dataset)
        used = sum(d["reserved"].values())
        for r in rows:
            k, n = file_key(r), int(r["bytes"])
            if k in d["reserved"]:
                kept.append(r)
                continue
            if used + n > ceiling_bytes:
                break
            d["reserved"][k] = n
            used += n
            kept.append(r)
    return kept


def attempt(path, dataset, key):
    with _locked(path) as data:
        d = _ds(data, dataset)
        d["attempts"][key] = d["attempts"].get(key, 0) + 1
        return d["attempts"][key]


def charge_tokens(path, dataset, part, tokens, ceiling_tokens):
    """Charge a finished part's kept native tokens once. Refuses (PilotExhausted) when the dataset total would pass the
    token ceiling; the part is then not charged."""
    with _locked(path) as data:
        d = _ds(data, dataset)
        if part in d["tokens"]:
            return sum(d["tokens"].values())
        total = sum(d["tokens"].values()) + int(tokens)
        if ceiling_tokens is not None and total > ceiling_tokens:
            raise PilotExhausted(f"pilot {dataset}: part {part} has {int(tokens):,} tokens; {total - int(tokens):,} are already charged "
                                 f"and the token ceiling is {ceiling_tokens:,}")
        d["tokens"][part] = int(tokens)
        return total
