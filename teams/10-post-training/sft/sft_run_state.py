"""Durable state of one native SFT conversion (review POST-004, POST-005, POST-006): a run namespace that cannot be reused by another input, an exclusive owner,
committed parts with receipts, bounded verification state, and one disk quota shared by every set.

  fingerprint(...)   sha256 of everything that changes the output: set, source pin and file spec, route identity (dictionary and encoder), the code that converts and checks,
                     the part size, the row limit, the staged-source receipt. A changed input, config or codec is a DIFFERENT namespace: <out>/<set>/<fingerprint[:16]>/.
  RunLock            one writer per namespace (O_EXCL file with pid and host; a stale lock of a dead local process is taken over, any other is refused).
  commit_part        a finished plain part -> gzip to .gz.tmp -> fsync -> read back against the plain bytes -> rename -> receipt (written LAST, atomically). Only a part with a
                     receipt that matches its .gz counts as committed; every other file of the namespace is an uncommitted tail and is removed on restart, never published.
  committed_parts    the contiguous committed parts of a namespace, verified against their receipts (bytes and sha256).
  IdIndex            exact duplicate-id detection across parts in a sqlite file: memory does not grow with the row count.
  Quota              one ledger for ALL sets under a root: reserve(set, bytes) fails when reserved + already written + this would pass the global cap; charge/release keep it exact.
  publish            the manifest of the committed parts is written last, then the CURRENT pointer of the set; nothing outside the manifest is part of the release.
"""
import contextlib
import gzip
import hashlib
import json
import os
import socket
import sqlite3
import time
from pathlib import Path

HOST = socket.gethostname()


class StateRefused(SystemExit):
    pass


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def fingerprint(parts: dict) -> str:
    """parts: any JSON-able identity of the run (see the module docstring). Same dict, same fingerprint."""
    return hashlib.sha256(json.dumps(parts, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")).hexdigest()


def write_atomic(path, data: bytes):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_json(path, obj):
    write_atomic(path, (json.dumps(obj, indent=1, sort_keys=True) + "\n").encode("utf-8"))


def _alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


class RunLock:
    def __init__(self, folder, fingerprint_hex):
        self.path = Path(folder) / "RUN.lock"
        self.fp = fingerprint_hex

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        body = json.dumps({"pid": os.getpid(), "host": HOST, "fingerprint": self.fp, "at": time.time()}).encode()
        for _ in range(2):
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                try:
                    cur = json.loads(self.path.read_text())
                except (OSError, ValueError):
                    cur = {}
                if cur.get("host") == HOST and isinstance(cur.get("pid"), int) and not _alive(cur["pid"]):
                    self.path.unlink(missing_ok=True)   # the owner is gone: take over
                    continue
                raise StateRefused(f"{self.path.parent} is being written by another process ({cur.get('host')} pid {cur.get('pid')}): one writer per namespace")
            with os.fdopen(fd, "wb") as f:
                f.write(body)
                f.flush()
                os.fsync(f.fileno())
            return self
        raise StateRefused(f"cannot take the lock {self.path}")

    def __exit__(self, *exc):
        with contextlib.suppress(OSError):
            self.path.unlink()


def receipt_path(gz):
    return Path(f"{gz}.receipt.json")


def commit_part(plain: Path, cursor_sidecar: Path | None = None) -> dict:
    """gzip a finished plain part and commit it. The receipt is the commit; a crash before it leaves an uncommitted tail."""
    gz = Path(f"{plain}.gz")
    tmp = Path(f"{gz}.tmp")
    plain_h, size = hashlib.sha256(), 0
    with open(plain, "rb") as src, open(tmp, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=6, mtime=0) as dst:
        for block in iter(lambda: src.read(1 << 22), b""):
            plain_h.update(block)
            dst.write(block)
            size += len(block)
    with open(tmp, "rb") as f:
        os.fsync(f.fileno())
    back = hashlib.sha256()
    with gzip.open(tmp, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            back.update(block)
    if back.hexdigest() != plain_h.hexdigest():
        tmp.unlink(missing_ok=True)
        raise StateRefused(f"{gz.name}: the compressed part does not decompress to the written bytes")
    os.replace(tmp, gz)
    rec = {"name": gz.name, "plain_bytes": size, "plain_sha256": plain_h.hexdigest(), "gz_bytes": gz.stat().st_size, "gz_sha256": sha256_file(gz)}
    if cursor_sidecar is not None and Path(cursor_sidecar).exists():
        rec["cursor"] = json.loads(Path(cursor_sidecar).read_text())
    write_json(receipt_path(gz), rec)   # LAST: the part counts only from here
    plain.unlink()
    if cursor_sidecar is not None:
        Path(cursor_sidecar).unlink(missing_ok=True)
    return rec


def committed_parts(folder, set_id) -> list:
    """Receipts of the contiguous committed parts <set>.partNNNN.jsonl.gz (0, 1, 2 ...), each verified against its .gz. A gap, a bad hash or a missing receipt ends the run."""
    out = []
    for n in range(10 ** 6):
        gz = Path(folder) / f"{set_id}.part{n:04d}.jsonl.gz"
        rp = receipt_path(gz)
        if not (gz.is_file() and rp.is_file()):
            break
        try:
            rec = json.loads(rp.read_text())
        except ValueError:
            break
        if rec.get("name") != gz.name or gz.stat().st_size != rec.get("gz_bytes") or sha256_file(gz) != rec.get("gz_sha256"):
            break
        out.append(rec)
    return out


def remove_uncommitted(folder, set_id, keep: int) -> list:
    """Delete every file of the namespace that is not one of the first `keep` committed parts' files (tmp parts, plain parts, a gz without a receipt, a later part)."""
    kept = {f"{set_id}.part{n:04d}.jsonl.gz" for n in range(keep)} | {f"{set_id}.part{n:04d}.jsonl.gz.receipt.json" for n in range(keep)}
    kept |= {f"{set_id}.part{n:04d}.jsonl.gz.check.json" for n in range(keep)} | {f"{set_id}.manifest.json", f"{set_id}.PARTS.json", "RUN_STATUS.json", "RUN.lock", "fingerprint.json", "ids.sqlite", "ids.sqlite-journal", "progress.json", "convert.log"}
    gone = []
    for f in sorted(Path(folder).iterdir()):
        if f.is_file() and f.name not in kept and not f.name.startswith("cursor."):
            f.unlink()
            gone.append(f.name)
    return gone


class IdIndex:
    """Exact duplicate ids across parts, on disk. add(part, ids) returns how many of them were already present (in this part or an earlier one)."""

    def __init__(self, path):
        self.db = sqlite3.connect(str(path))
        self.db.execute("PRAGMA journal_mode=DELETE")
        self.db.execute("CREATE TABLE IF NOT EXISTS ids (id TEXT PRIMARY KEY, part TEXT NOT NULL) WITHOUT ROWID")
        self.db.execute("CREATE INDEX IF NOT EXISTS ids_part ON ids(part)")     # the per-part delete and count were a full scan each
        self.db.commit()

    def add(self, part, ids) -> int:
        self.db.execute("DELETE FROM ids WHERE part = ?", (part,))   # a recheck of one part replaces its rows
        dup = 0
        cur = self.db.cursor()
        for i in ids:
            try:
                cur.execute("INSERT INTO ids VALUES (?, ?)", (i, part))
            except sqlite3.IntegrityError:
                dup += 1
        self.db.commit()
        return dup

    def count_part(self, part) -> int:
        return self.db.execute("SELECT COUNT(*) FROM ids WHERE part = ?", (part,)).fetchone()[0]

    def count(self) -> int:
        return self.db.execute("SELECT COUNT(*) FROM ids").fetchone()[0]

    def close(self):
        self.db.close()


def length_hist(lengths) -> dict:
    h = {}
    for x in lengths:
        h[str(int(x))] = h.get(str(int(x)), 0) + 1
    return h


def hist_percentile(hist: dict, q: float):
    """The same value `percentile(sorted_array, q)` gives: sorted[min(n-1, int(q*n))]."""
    n = sum(hist.values())
    if not n:
        return None
    k = min(n - 1, int(q * n))
    seen = 0
    for length in sorted(int(x) for x in hist):
        seen += hist[str(length)]
        if k < seen:
            return length


def _tree_bytes(base, skip=None) -> int:
    """Bytes of every file under base. A file that appears or vanishes while the scan runs (the converter renames its temporary parts) counts for what is left."""
    total = 0
    for f in Path(base).rglob("*"):
        if skip and skip in f.parts:
            continue
        try:
            if f.is_file():
                total += f.stat().st_size
        except FileNotFoundError:
            pass
    return total


class Quota:
    """A disk allowance shared by every set that writes under `root`. All numbers are bytes. Reservations survive a crash (they are in the ledger file)."""

    def __init__(self, root, global_cap_bytes):
        self.dir = Path(root) / ".quota"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path, self.cap = self.dir / "QUOTA.json", int(global_cap_bytes)

    @contextlib.contextmanager
    def _locked(self):
        import fcntl
        with open(self.dir / "lock", "a+") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lk, fcntl.LOCK_UN)

    def _load(self):
        try:
            return json.loads(self.path.read_text())
        except (OSError, ValueError):
            return {"reserved": {}}

    def used_on_disk(self, root=None):
        base = Path(root) if root else self.dir.parent
        return _tree_bytes(base, skip=".quota")

    def reserve(self, owner, nbytes, hold=0) -> bool:
        """Reserve nbytes for `owner` (a set's namespace). The cap covers: bytes already on disk + every OTHER owner's unspent reservation + this one."""
        with self._locked():
            led = self._load()
            on_disk = self.used_on_disk()
            others = sum(max(0, v - self._owner_disk(o)) for o, v in led["reserved"].items() if o != owner)
            if on_disk + others + max(0, nbytes - self._owner_disk(owner)) > self.cap:
                return False
            led["reserved"][owner] = int(nbytes)
            write_json(self.path, led)
            return True

    def _owner_disk(self, owner):
        d = self.dir.parent / owner
        return _tree_bytes(d) if d.exists() else 0

    def headroom_signed(self, owner) -> int:
        """Like headroom, but NEGATIVE when the owner wrote past its reservation or past the global cap (by how much)."""
        with self._locked():
            led = self._load()
            mine = led["reserved"].get(owner, 0) - self._owner_disk(owner)
            others = sum(max(0, v - self._owner_disk(o)) for o, v in led["reserved"].items() if o != owner)
            return min(mine, self.cap - self.used_on_disk() - others)

    def headroom(self, owner) -> int:
        """Bytes this owner may still write: its reservation minus what it already wrote, and not more than the global cap leaves."""
        return max(0, self.headroom_signed(owner))

    def release(self, owner):
        with self._locked():
            led = self._load()
            led["reserved"].pop(owner, None)
            write_json(self.path, led)


def publish(folder, set_id, receipts, fingerprint_hex, extra=None) -> dict:
    """The manifest of exactly the committed parts, then the CURRENT pointer of the set. Everything else in the folder is not part of the release."""
    folder = Path(folder)
    man = {"set": set_id, "fingerprint": fingerprint_hex, "parts": [{k: r[k] for k in ("name", "plain_bytes", "plain_sha256", "gz_bytes", "gz_sha256")} for r in receipts], **(extra or {})}
    for p in man["parts"]:
        if sha256_file(folder / p["name"]) != p["gz_sha256"]:
            raise StateRefused(f"{p['name']} changed after its commit")
    write_json(folder / f"{set_id}.PARTS.json", man)
    write_json(folder.parent / "CURRENT", {"set": set_id, "fingerprint": fingerprint_hex, "folder": folder.name, "manifest": f"{folder.name}/{set_id}.PARTS.json"})
    return man
