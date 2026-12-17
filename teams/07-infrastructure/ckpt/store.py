"""Where committed checkpoints live: a shared file system (the default) or an S3-compatible object store (ADR 0001 §2).

In simple words: the checkpoint code only talks to this small interface: put a file, get a file, read and
write a small JSON, list, delete. Which store is used depends only on the path, so the same code runs on bare
metal and on any cloud:
- a plain path is a folder on a file system that every node mounts (NFS, Lustre, GPFS, CephFS, or one disk in a
  test). Fencing uses `flock` on a persistent lock file. For a shared folder, the mounted filesystem must
  propagate advisory locks between nodes; `ckpt.py probe-store` checks conditional writes at launch.
- `s3://bucket/prefix` is any S3-compatible object store (a self-hosted one such as MinIO on bare metal, or a
  cloud's), reached with the S3 API.
Both are tested: every unit test runs on the folder store, the checkpoint tests also against an S3 emulator, and
the Docker drills run on either (`run_sim.py --store folder|s3`).

    open_store("/shared/ckpt")             -> LocalStore (a shared file system)
    open_store("s3://bucket/prefix")       -> S3Store (endpoint from V5_S3_ENDPOINT)

S3 specifics handled here:
- no rename and no append: JSON pointers are overwritten whole; commits.jsonl is read-modify-written by rank 0
  only, which is the one writer;
- every object carries its sha256 in metadata, and S3 is asked to store a SHA256 checksum it verifies on
  upload. verify(key) either re-reads the object and hashes it ("full") or compares the stored checksum
  ("head", cheap for TB-size checkpoints);
- multipart upload above 64 MB, retries with backoff (botocore standard mode handles 503 SlowDown);
- conditional writes (fencing, ADR 0001 §3): put_json_if writes only if the object is still the version we
  read, else it raises Conflict. S3 does this itself (If-Match / If-None-Match on PutObject); the folder
  version uses a lock file and compares the file's sha256. commits.jsonl is appended the same way, so two
  writers can never lose each other's line.
- reads fail closed: only "no such object" (NoSuchKey, or 404 on a HEAD) means missing. Any other error
  (AccessDenied, throttling after the retries, a network error) raises StoreReadError, never "missing", so a
  restart cannot read a store it failed to reach as "no checkpoints" and start fresh, a checksum read that
  failed is not taken for a damaged file, and retention cannot drop the protection of latest.json.
"""
import base64
import contextlib
import errno
import hashlib
import json
import os
import shutil
import time


class Conflict(Exception):
    """A conditional write lost: the object changed since we read it (another writer got there first)."""


class StoreReadError(Exception):
    """The store answered a read with an error that is not "no such object". The object may well exist, so
    the caller must not act as if it were missing. Restore lets it end the attempt (a crash: the supervisor
    restarts it, and holds the job with 78 after 3 crashes in 30 min)."""


# The error codes that mean "this key does not exist". A HEAD has no body, so S3 gives only the status, "404".
# NoSuchBucket is not here: a missing bucket is a wrong store, not an empty one.
_MISSING = ("NoSuchKey", "404", "NotFound")


def _s3_read_error(e, key: str):
    """None if the ClientError e means the key is missing; else the StoreReadError to raise."""
    code = str(e.response.get("Error", {}).get("Code", ""))
    if code in _MISSING:
        return None
    hint = ""
    if code in ("403", "AccessDenied"):
        hint = (" S3 answers 403 instead of 404 for a missing key when the role lacks s3:ListBucket on the"
                " bucket; grant it, or the run cannot tell 'no checkpoint yet' from 'no access'.")
    return StoreReadError(f"{key}: the store answered {code or 'an error'} ({e}); not treated as missing.{hint}")


def _sha_file(path: str) -> tuple:
    h = hashlib.sha256()
    n = 0
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
            n += len(chunk)
    return h.hexdigest(), n


class LocalStore:
    kind = "local"

    def __init__(self, root: str):
        self.root = root
        os.makedirs(root, exist_ok=True)

    def _p(self, key):
        return os.path.join(self.root, key)

    def put_file(self, src: str, key: str) -> tuple:
        """Copy through a temp name, so a reader never sees half a file. Returns (sha256, bytes)."""
        dst = self._p(key)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        h = hashlib.sha256()
        n = 0
        tmp = dst + ".part"
        with open(src, "rb") as fi, open(tmp, "wb") as fo:
            for chunk in iter(lambda: fi.read(1 << 20), b""):
                h.update(chunk)
                fo.write(chunk)
                n += len(chunk)
            fo.flush()
            os.fsync(fo.fileno())
        os.replace(tmp, dst)
        return h.hexdigest(), n

    def get_file(self, key: str, dst: str) -> tuple:
        os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
        shutil.copyfile(self._p(key), dst)
        return _sha_file(dst)

    def sha256(self, key: str, mode: str = "full") -> str:
        return _sha_file(self._p(key))[0] if self.exists(key) else None

    def exists(self, key: str) -> bool:
        return os.path.exists(self._p(key))

    def get_json(self, key: str):
        with open(self._p(key)) as f:
            return json.load(f)

    @contextlib.contextmanager
    def _lock(self, key: str, timeout_s: float = 60.0):
        """Serialize writers for `key` using an advisory lock on a persistent file.

        The lock is released by the OS when the process closes the descriptor or exits, so no age-based
        stale-lock deletion is needed. Shared filesystems must support cross-node `flock` semantics.
        """
        import fcntl

        lock_dir = os.path.join(self.root, ".locks")
        os.makedirs(lock_dir, exist_ok=True)
        lock_name = hashlib.sha256(key.encode("utf-8")).hexdigest() + ".lock"
        lk = os.path.join(lock_dir, lock_name)
        fd = os.open(lk, os.O_CREAT | os.O_RDWR, 0o666)
        deadline = time.monotonic() + timeout_s
        try:
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except OSError as exc:
                    if exc.errno not in (errno.EACCES, errno.EAGAIN):
                        raise
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError(f"lock {lk} still held after {timeout_s:.0f} s") from exc
                    time.sleep(min(0.01, remaining))
            yield
        finally:
            with contextlib.suppress(OSError):
                fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

    def get_json_ver(self, key: str) -> tuple:
        """(object, version), or (None, None) if it does not exist. The version is the file's sha256."""
        if not self.exists(key):
            return None, None
        with open(self._p(key), "rb") as f:
            b = f.read()
        return json.loads(b), hashlib.sha256(b).hexdigest()

    def put_json_if(self, key: str, obj, ver) -> str:
        """Write only if `key` is still at version `ver` (None: only if it does not exist). Returns the new
        version; raises Conflict if someone else wrote it first."""
        with self._lock(key):
            now = self.get_json_ver(key)[1]
            if now != ver:
                raise Conflict(f"{key}: expected version {ver}, found {now}")
            self.put_json(key, obj)
            return self.get_json_ver(key)[1]

    def put_json(self, key: str, obj) -> None:
        p = self._p(key)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        tmp = f"{p}.tmp.{os.getpid()}"
        with open(tmp, "w") as f:
            json.dump(obj, f, indent=1, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, p)

    def get_text(self, key: str) -> str:
        with open(self._p(key)) as f:
            return f.read()

    def get_bytes(self, key: str) -> bytes:
        with open(self._p(key), "rb") as f:
            return f.read()

    def append_line(self, key: str, line: str) -> None:
        """Append a line after discarding any unfinished line left by an interrupted writer."""
        p = self._p(key)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with self._lock(key), open(p, "a+b") as f:
            end = f.seek(0, os.SEEK_END)
            cursor = end
            # A healthy log needs only one byte read. Scan backwards in bounded
            # blocks only when the previous write did not finish its record.
            if end:
                f.seek(end - 1)
            if end and f.read(1) != b"\n":
                while cursor:
                    start = max(0, cursor - 65536)
                    f.seek(start)
                    newline = f.read(cursor - start).rfind(b"\n")
                    if newline >= 0:
                        cursor = start + newline + 1
                        break
                    cursor = start
                f.truncate(cursor)
            f.write((line.rstrip("\n") + "\n").encode("utf-8"))
            f.flush()
            os.fsync(f.fileno())

    def list(self, prefix: str = "") -> list:
        """Every object under prefix as [{key, size, mtime}], excluding lock metadata and legacy .lock files."""
        base = self._p(prefix)
        out = []
        lock_dir = os.path.abspath(os.path.join(self.root, ".locks"))
        base_abs = os.path.abspath(base)
        if os.path.commonpath((lock_dir, base_abs)) == lock_dir:
            return out
        for dp, dirs, files in os.walk(base):
            # Persistent flock files are synchronization metadata, not store objects.
            dirs[:] = [name for name in dirs if os.path.abspath(os.path.join(dp, name)) != lock_dir]
            for n in files:
                # Ignore abandoned lock markers left by the pre-flock implementation.
                if n.endswith(".lock"):
                    continue
                full = os.path.join(dp, n)
                out.append({"key": os.path.relpath(full, self.root), "size": os.path.getsize(full),
                            "mtime": os.path.getmtime(full)})
        return out

    def delete_prefix(self, prefix: str) -> None:
        shutil.rmtree(self._p(prefix), ignore_errors=True)

    def corrupt_for_test(self, key: str, offset: int = 100) -> None:
        with open(self._p(key), "r+b") as f:
            f.seek(offset)
            b = f.read(1)
            f.seek(offset)
            f.write(bytes([b[0] ^ 0xFF]))

    def local_path(self, key: str):
        """A real path DCP can read directly, or None (S3)."""
        return self._p(key)


class S3Store:
    kind = "s3"

    def __init__(self, url: str):
        import boto3
        from botocore.config import Config
        rest = url[len("s3://"):]
        self.bucket, _, self.prefix = rest.partition("/")
        self.prefix = self.prefix.strip("/")
        # S3 API, any S3-compatible store. Endpoint, region and keys are optional settings; unset, the library's
        # default chain applies (on a cloud node: the node's own role, so no key is ever written down).
        opt = {"endpoint_url": os.environ.get("V5_S3_ENDPOINT"), "region_name": os.environ.get("V5_S3_REGION"),
               "aws_access_key_id": os.environ.get("V5_S3_ACCESS_KEY"),
               "aws_secret_access_key": os.environ.get("V5_S3_SECRET_KEY")}
        self.s3 = boto3.client("s3", **{k: v for k, v in opt.items() if v},
                               config=Config(retries={"max_attempts": 10, "mode": "standard"}))
        from boto3.s3.transfer import TransferConfig
        self.tx = TransferConfig(multipart_threshold=64 * 2 ** 20, multipart_chunksize=64 * 2 ** 20,
                                 max_concurrency=int(os.environ.get("V5_S3_CONCURRENCY", "16")))

    def _k(self, key):
        return f"{self.prefix}/{key}" if self.prefix else key

    def put_file(self, src: str, key: str) -> tuple:
        sha, n = _sha_file(src)
        self.s3.upload_file(src, self.bucket, self._k(key), Config=self.tx,
                            ExtraArgs={"Metadata": {"sha256": sha}, "ChecksumAlgorithm": "SHA256"})
        return sha, n

    def get_file(self, key: str, dst: str) -> tuple:
        os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
        self.s3.download_file(self.bucket, self._k(key), dst, Config=self.tx)
        return _sha_file(dst)

    def sha256(self, key: str, mode: str = "full") -> str:
        """full: stream the object and hash it. head: trust the sha256 stored at upload (cheap)."""
        from botocore.exceptions import ClientError
        try:
            if mode == "head":
                return self.s3.head_object(Bucket=self.bucket, Key=self._k(key))["Metadata"].get("sha256")
            body = self.s3.get_object(Bucket=self.bucket, Key=self._k(key))["Body"]
            h = hashlib.sha256()
            for chunk in iter(lambda: body.read(1 << 20), b""):
                h.update(chunk)
            return h.hexdigest()
        except ClientError as e:
            err = _s3_read_error(e, key)
            if err:
                raise err from e
            return None      # missing: the caller compares with the manifest and reports a damaged checkpoint

    def exists(self, key: str) -> bool:
        from botocore.exceptions import ClientError
        try:
            self.s3.head_object(Bucket=self.bucket, Key=self._k(key))
            return True
        except ClientError as e:
            err = _s3_read_error(e, key)
            if err:
                raise err from e
            return False

    def get_json(self, key: str):
        return json.loads(self.get_text(key))

    def _get_ver(self, key: str, unless=None) -> tuple:
        """(bytes, ETag), or (None, None) if the object does not exist. With `unless`, an ETag read earlier: (None,
        unless) if the object still has it (S3 answers 304 with no body)."""
        from botocore.exceptions import ClientError
        cond = {"IfNoneMatch": unless} if unless else {}
        try:
            r = self.s3.get_object(Bucket=self.bucket, Key=self._k(key), **cond)
        except ClientError as e:
            if cond and e.response.get("ResponseMetadata", {}).get("HTTPStatusCode") == 304:
                return None, unless
            err = _s3_read_error(e, key)
            if err:
                raise err from e
            return None, None
        return r["Body"].read(), r["ETag"]

    def _put_if(self, key: str, body: bytes, ver) -> str:
        """PutObject with If-Match (or If-None-Match: * for a new object). S3 answers 412 if the object
        changed since we read it, and 409 if another conditional write to it is in progress."""
        from botocore.exceptions import ClientError
        cond = {"IfMatch": ver} if ver else {"IfNoneMatch": "*"}
        try:
            r = self.s3.put_object(Bucket=self.bucket, Key=self._k(key), Body=body, **cond,
                                   ChecksumSHA256=base64.b64encode(hashlib.sha256(body).digest()).decode())
        except ClientError as e:
            code = e.response["Error"]["Code"]
            if code in ("PreconditionFailed", "ConditionalRequestConflict") or \
                    e.response["ResponseMetadata"].get("HTTPStatusCode") in (409, 412):
                raise Conflict(f"{key}: {code} (expected version {ver})") from e
            raise
        return r["ETag"]

    def get_bytes_if_changed(self, key: str, ver=None) -> tuple:
        """For a reader that polls one object: (bytes, version) when its version is not `ver`, (None, ver) when it
        still is, (None, None) when the object does not exist. One request, with no body when nothing changed. Any
        other answer raises StoreReadError, as every read here. ver None: read it whatever its version."""
        return self._get_ver(key, unless=ver)

    def get_json_ver(self, key: str) -> tuple:
        body, ver = self._get_ver(key)
        return (None, None) if body is None else (json.loads(body), ver)

    def put_json_if(self, key: str, obj, ver) -> str:
        return self._put_if(key, json.dumps(obj, indent=1, sort_keys=True).encode(), ver)

    def put_json(self, key: str, obj) -> None:
        body = json.dumps(obj, indent=1, sort_keys=True).encode()
        self.s3.put_object(Bucket=self.bucket, Key=self._k(key), Body=body,
                           ChecksumSHA256=base64.b64encode(hashlib.sha256(body).digest()).decode())

    def get_text(self, key: str) -> str:
        return self.s3.get_object(Bucket=self.bucket, Key=self._k(key))["Body"].read().decode()

    def append_line(self, key: str, line: str) -> None:
        """S3 has no append: read, add, write back only if nobody wrote in between (else read again).
        A plain read-modify-write would drop the other writer's line."""
        for i in range(20):
            old, ver = self._get_ver(key)
            try:
                self._put_if(key, (old or b"") + (line.rstrip("\n") + "\n").encode(), ver)
                return
            except Conflict:
                time.sleep(0.05 * (i + 1))
        raise Conflict(f"{key}: append lost 20 times in a row")

    def list(self, prefix: str = "") -> list:
        out = []
        pfx = self._k(prefix)
        for page in self.s3.get_paginator("list_objects_v2").paginate(Bucket=self.bucket, Prefix=pfx):
            for o in page.get("Contents", []):
                key = o["Key"][len(self.prefix) + 1:] if self.prefix else o["Key"]
                out.append({"key": key, "size": o["Size"], "mtime": o["LastModified"].timestamp()})
        return out

    def delete_prefix(self, prefix: str) -> None:
        keys = [{"Key": self._k(o["key"])} for o in self.list(prefix.rstrip("/") + "/")]
        for i in range(0, len(keys), 1000):
            self.s3.delete_objects(Bucket=self.bucket, Delete={"Objects": keys[i:i + 1000], "Quiet": True})

    def corrupt_for_test(self, key: str, offset: int = 100) -> None:
        body = bytearray(self.s3.get_object(Bucket=self.bucket, Key=self._k(key))["Body"].read())
        body[offset] ^= 0xFF
        meta = self.s3.head_object(Bucket=self.bucket, Key=self._k(key))["Metadata"]
        self.s3.put_object(Bucket=self.bucket, Key=self._k(key), Body=bytes(body), Metadata=meta)

    def local_path(self, key: str):
        return None


def open_store(url: str):
    return S3Store(url) if url.startswith("s3://") else LocalStore(url)


def read_commit_log(store) -> tuple[list[tuple[int, dict]], bool]:
    """Read numbered commit records and report an unfinished local tail.

    A newline terminates each local record. Split the bytes before decoding so a
    cut inside a UTF-8 sequence can be distinguished from a malformed complete
    line. S3 replaces whole objects and keeps its existing parsing rules.
    Callers decide whether their operation is safe with an unfinished tail.
    """
    key = "commits.jsonl"
    if store.kind == "local":
        data = store.get_bytes(key)
        *lines, tail = data.split(b"\n")
        partial = bool(tail)
    else:
        lines = store.get_text(key).splitlines()
        partial = False
    records = []
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except ValueError as exc:
            raise StoreReadError(f"{key} line {number} is invalid JSON: {exc}") from exc
        if not isinstance(record, dict):
            raise StoreReadError(f"{key} line {number} is not a JSON object")
        records.append((number, record))
    return records, partial


def join(*parts) -> str:
    return "/".join(p.strip("/") for p in parts if p)


def wait_for(fn, timeout_s: float, poll_s: float = 0.05):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        v = fn()
        if v:
            return v
        time.sleep(poll_s)
    return None
