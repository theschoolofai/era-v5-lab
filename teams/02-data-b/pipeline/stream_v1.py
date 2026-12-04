#!/usr/bin/env python3
"""stream_v1.py - T02 R1: a streaming orchestrator for the data pipeline (TSAI's production-readiness task 1, 3 Dec).

A part is one or more files with known bytes and sha256 (one raw Hub file, or one shard's three files). For each part:

  queue     the parts come from a JSON-lines file, one part per line: {"part": id, "files": [{"name", "url", "bytes",
            "sha256"}]}. The file is read again whenever the parts in hand are done, so parts can be added while it runs.
            `make_queue` builds it from T02 R2's file list (source_list_v1_files.csv) or from a folder with SHA256SUMS.
  claim     claims/<part>.json: a worker claims a part with a conditional put (If-None-Match) before it downloads, so two
            workers do not process the same part, as long as every worker's claim stays live: it has an expiry (--claim-ttl),
            is renewed at each phase and by a heartbeat every ttl/4 s, and is released when the part fails for good. A
            part claimed by another worker is skipped and looked at again later. One --work folder per worker: its
            .worker-id is the default worker id, so a restart on the same folder takes back its own claims.
  state     state/<part>.json in the store: status (downloaded, processed, uploaded, failed), attempt, outputs, error.
            done/<part>.json is written last, after every output is uploaded and verified. A part with a done marker is
            skipped, so a restart, or a second run over the same queue, redoes nothing that finished: idempotent. A part
            without one is done again from the download on.
  download  part N+1 is downloaded, and its files' bytes and sha256 checked, in a background thread while part N is
            processed. An http(s) download resumes with an HTTP Range request after an error or a restart, and retries
            with a growing wait; a part whose download still fails is marked failed and the run goes on (--part-retries
            puts it back for another try later in the run; a failing stage is not tried again).
  process   the stages: commands from a JSON file, run in order in the part's work folder, with {in} (the folder of
            the downloaded files, or of the previous stage's output), {out} (this stage's output folder), {part},
            {python} and {here} (this folder) filled in. Team 1's stages are commands like any other
            (stages_team1_template.json).
  upload    every file of the last stage's output to out/<part>/<name> in the store, then read back: the upload counts
            only when the stored object's bytes and sha256 are the file's.
  delete    the downloaded raw files and the local outputs are deleted only after every upload of the part is verified.
  idle      when no part is left to do for --idle-shutdown seconds, the run stops, and runs --on-idle (for example a
            shutdown command) if one is given.

Store: a local folder, or s3://bucket/prefix (boto3; credentials come from the environment, never from files or
arguments). --dry-run prints the plan (parts, downloads, stages, store keys) and reads or writes nothing in the store.

Usage:
    python3 -I stream_v1.py make-queue --sha256sums <folder with SHA256SUMS> --out queue.jsonl
    python3 -I stream_v1.py make-queue --source-list ../supply/source_list_v1_files.csv --pack ind-pa-fw2 --out q.jsonl
    python3 -I stream_v1.py run --queue queue.jsonl --stages stages_sample1pct.json --store <dir or s3://b/p> \
        --work <scratch dir> [--idle-shutdown 300] [--poll 30] [--on-idle "<command>"] [--dry-run] \
        [--worker-id <id>] [--claim-ttl 240] [--download-attempts 8] [--part-retries 2]
"""
import argparse
import csv
import hashlib
import http.client
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHUNK = 1 << 20
SINGLE_PUT_LIMIT = 5 * 1024 ** 3  # S3's largest single PUT


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(CHUNK), b""):
            h.update(b)
    return h.hexdigest()


# ---- stores -------------------------------------------------------------------------------------------------------
class LocalStore:
    """The store in a local folder (tests and rehearsals). Keys are relative paths."""

    def __init__(self, root):
        self.root = Path(root)

    def _p(self, key):
        return self.root / key

    def exists(self, key):
        return self._p(key).exists()

    def get_json(self, key):
        return json.loads(self._p(key).read_text(encoding="utf-8"))

    def put_json(self, key, obj):
        p = self._p(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps(obj, sort_keys=True), encoding="utf-8")
        tmp.replace(p)  # a reader sees the old or the new file, never half of one

    def put_file(self, key, path, sha256):
        p = self._p(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, p)

    def stat(self, key):
        """(bytes, sha256) of the stored object, read back from the store itself."""
        p = self._p(key)
        return p.stat().st_size, sha256_file(p)

    # conditional writes, for the part claims. The etag of an object is the sha256 of its stored bytes. put_json_if_absent
    # and replace_json_if return the new etag (a non-empty string) when they wrote, and False when the condition failed.
    def get_json_etag(self, key):
        """(object, etag), or (None, None) when the key is missing."""
        try:
            raw = self._p(key).read_bytes()
        except FileNotFoundError:
            return None, None
        return json.loads(raw.decode("utf-8")), hashlib.sha256(raw).hexdigest()

    def _write_tmp(self, p, obj):
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(f"{p.name}.{uuid.uuid4().hex}.tmp")
        data = json.dumps(obj, sort_keys=True).encode("utf-8")
        fd = os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        return tmp, hashlib.sha256(data).hexdigest()

    def put_json_if_absent(self, key, obj):
        """Create the object only if the key does not exist; its etag if this call created it, else False. The file is
        written in full first and then linked into place, which fails if the key exists, so no reader sees half a file."""
        p = self._p(key)
        tmp, etag = self._write_tmp(p, obj)
        try:
            os.link(tmp, p)
            return etag
        except FileExistsError:
            return False
        finally:
            tmp.unlink()

    def replace_json_if(self, key, obj, etag):
        """Replace the object only if its etag is still `etag`; the new etag if replaced, else False. One contender
        wins: the check and the swap are done under a file lock."""
        import fcntl
        p = self._p(key)
        lock = p.with_name(p.name + ".lock")
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(lock, "a+") as lf:
            fcntl.flock(lf, fcntl.LOCK_EX)
            try:
                raw = p.read_bytes()
            except FileNotFoundError:
                return False
            if hashlib.sha256(raw).hexdigest() != etag:
                return False
            tmp, new = self._write_tmp(p, obj)
            tmp.replace(p)
            return new


class S3Store:
    """The store in s3://bucket/prefix. Uploads carry the file's sha256 as S3's own checksum (ChecksumSHA256), and
    stat() reads it back with head_object, so a verified upload is S3's checksum, not a value this program keeps."""

    def __init__(self, url, client=None):
        bucket, _, prefix = url[len("s3://"):].partition("/")
        self.bucket, self.prefix = bucket, prefix.strip("/")
        claims_client = None
        if client is None:
            import boto3  # only when an S3 store is used
            from botocore.config import Config
            client = boto3.client("s3")
            claims_client = boto3.client("s3", config=Config(connect_timeout=5, read_timeout=15,
                                                             retries={"mode": "standard", "max_attempts": 2}))
        self.s3 = client
        self.claims_s3 = claims_client or client  # short timeouts for the claim calls: 3 attempts in all (botocore counts max_attempts=2 as 2 retries), so a stuck call ends within about a minute
        meta = getattr(client, "meta", None)  # a stub client has none: nothing to check
        if meta is not None:
            members = meta.service_model.operation_model("PutObject").input_shape.members
            if "IfMatch" not in members or "IfNoneMatch" not in members:
                raise RuntimeError("this boto3/botocore cannot send conditional writes (IfMatch, IfNoneMatch on "
                                   "PutObject), which the part claims need: upgrade to botocore >= 1.35.69")

    def _k(self, key):
        return f"{self.prefix}/{key}" if self.prefix else key

    def exists(self, key):
        try:
            self.s3.head_object(Bucket=self.bucket, Key=self._k(key))
            return True
        except Exception as e:  # botocore's ClientError: 404 means missing; anything else is a real error
            if getattr(e, "response", {}).get("Error", {}).get("Code") in ("404", "NoSuchKey", "NotFound"):
                return False
            raise

    def get_json(self, key):
        return json.loads(self.s3.get_object(Bucket=self.bucket, Key=self._k(key))["Body"].read().decode("utf-8"))

    def put_json(self, key, obj):
        self.s3.put_object(Bucket=self.bucket, Key=self._k(key), Body=json.dumps(obj, sort_keys=True).encode("utf-8"))

    def put_file(self, key, path, sha256):
        import base64
        if os.path.getsize(path) > SINGLE_PUT_LIMIT:
            raise ValueError(f"{path}: over 5 GiB, more than one S3 PUT takes; write smaller outputs (multipart upload "
                             "is not implemented here, because its checksum is not the file's sha256)")
        with open(path, "rb") as f:
            self.s3.put_object(Bucket=self.bucket, Key=self._k(key), Body=f,
                               ChecksumSHA256=base64.b64encode(bytes.fromhex(sha256)).decode("ascii"))

    def stat(self, key):
        import base64
        h = self.s3.head_object(Bucket=self.bucket, Key=self._k(key), ChecksumMode="ENABLED")
        checksum = h.get("ChecksumSHA256") or ""
        return int(h["ContentLength"]), (base64.b64decode(checksum).hex() if checksum else "")

    # conditional writes, for the part claims (S3 conditional writes: If-None-Match and If-Match on a PUT)
    @staticmethod
    def _code(e):
        return getattr(e, "response", {}).get("Error", {}).get("Code")

    def get_json_etag(self, key):
        """(object, etag), or (None, None) when the key is missing. HEAD or GET on a missing key needs s3:ListBucket."""
        try:
            r = self.claims_s3.get_object(Bucket=self.bucket, Key=self._k(key))
        except Exception as e:
            if self._code(e) in ("404", "NoSuchKey", "NotFound"):
                return None, None
            raise
        return json.loads(r["Body"].read().decode("utf-8")), r["ETag"]

    def _put_conditional(self, key, obj, **cond):
        """The new etag (or True, if the client did not return one) if written. False if the condition failed: 412 PreconditionFailed, 404 NoSuchKey (an IfMatch on a key
        that is gone) or, after one retry, 409 ConditionalRequestConflict (another write to the key is in flight)."""
        for attempt in (0, 1):
            try:
                resp = self.claims_s3.put_object(Bucket=self.bucket, Key=self._k(key),
                                                 Body=json.dumps(obj, sort_keys=True).encode("utf-8"), **cond)
                return (resp.get("ETag") if isinstance(resp, dict) else None) or True
            except Exception as e:
                code = self._code(e)
                if code in ("ConditionalRequestConflict", "409") and "IfMatch" in cond and attempt == 0:
                    continue  # the racing write has finished by now: the etag test says who is right
                if code in ("PreconditionFailed", "ConditionalRequestConflict", "412", "409", "NoSuchKey", "404"):
                    return False
                raise
        return False

    def put_json_if_absent(self, key, obj):
        return self._put_conditional(key, obj, IfNoneMatch="*")

    def replace_json_if(self, key, obj, etag):
        return self._put_conditional(key, obj, IfMatch=etag)


def open_store(spec):
    return S3Store(spec) if spec.startswith("s3://") else LocalStore(spec)


# ---- queue --------------------------------------------------------------------------------------------------------
def read_queue(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def queue_from_sha256sums(folder):
    """One part per shard: the files of a folder's SHA256SUMS ('<sha256>  <relative path>'), grouped by the shard id
    (the file name before its first '.'). Each file's url is its local path."""
    folder = Path(folder).resolve()
    parts = defaultdict(list)
    for line in (folder / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        sha, rel = line.split(None, 1)
        rel = rel.strip().lstrip("*")
        p = folder / rel
        if p.parent == folder:  # README, manifest: not part of a shard
            continue
        parts[p.name.split(".")[0]].append({"name": p.name, "url": str(p), "bytes": p.stat().st_size, "sha256": sha})
    return [{"part": k, "files": sorted(v, key=lambda f: f["name"])} for k, v in sorted(parts.items())]


def queue_from_source_list(csv_path, packs=None):
    """One part per file of a T02 R2 file list (source_list_v1_files*.csv), downloaded from the row's `url` (a Hub file
    at its pinned revision, or a file of a source that is not on the Hub, such as HPLT). A list without `url` (#1295)
    gives the Hub URL from hub_id, revision and path."""
    out = []
    with open(csv_path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if packs and r["pack_id"] not in packs:
                continue
            url = r.get("url") or f"https://huggingface.co/datasets/{r['hub_id']}/resolve/{r['revision']}/{r['path']}"
            name = r["path"].replace("/", "__")
            out.append({"part": f"{r['pack_id']}--{name}", "files": [
                {"name": Path(r["path"]).name, "url": url, "bytes": int(r["bytes"]), "sha256": r["sha256"]}]})
    return out


# ---- one part -----------------------------------------------------------------------------------------------------
USER_AGENT = "era-v5-data-b-stream"


def fetch(url, dest):
    """Copy a local path, or download an http(s) url, to dest (one request, no resume: see fetch_resumable)."""
    if url.startswith(("http://", "https://")):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
            shutil.copyfileobj(r, f, CHUNK)
    else:
        shutil.copyfile(url[len("file://"):] if url.startswith("file://") else url, dest)


class _Retry(Exception):
    """One attempt of a download ended early (a restart of the file, or a short body); try again."""


class _DiskError(Exception):
    """A write to dest failed (full disk, permission): not a network error, so not retried."""


def _http_attempt(url, dest, size, expected, timeout, opener):
    """One request: from byte `size` on (a Range request), appended to dest. Returns when the body ends or dest holds
    `expected` bytes; True if the server says the file on disk is the whole file. Network errors propagate; so do disk
    errors (they are not retried)."""
    headers = {"User-Agent": USER_AGENT}
    if size:
        headers["Range"] = f"bytes={size}-"
    try:
        r = opener(urllib.request.Request(url, headers=headers), timeout=timeout)
    except urllib.error.HTTPError as e:
        try:
            if e.code == 416 and size:
                m = re.match(r"bytes \*/(\d+)", e.headers.get("Content-Range", "") if e.headers else "")
                if m and int(m.group(1)) == size:
                    return True  # the server says the file is exactly what is on disk: complete (the caller checks)
                dest.unlink()  # the file on disk is not a prefix of what the server has: start again
                raise _Retry("HTTP 416 for a partial file") from e
            raise
        finally:
            e.close()  # free the connection
    with r:
        status = getattr(r, "status", None) or r.getcode()
        if status == 206:
            m = re.match(r"bytes (\d+)-", r.headers.get("Content-Range", "") or "")
            if not m or int(m.group(1)) != size:
                dest.unlink(missing_ok=True)
                raise _Retry(f"206 with Content-Range {r.headers.get('Content-Range')!r}, asked for byte {size}")
            mode = "ab"
        elif status == 200:
            mode, size = "wb", 0  # the server ignored Range: the body is the whole file
        else:
            raise _Retry(f"HTTP {status}")
        try:
            f = open(dest, mode)
        except OSError as e:
            raise _DiskError() from e
        try:
            while size < expected:
                chunk = r.read(min(CHUNK, expected - size))  # any error here is a network error: it propagates
                if not chunk:
                    return
                try:
                    f.write(chunk)
                except OSError as e:
                    raise _DiskError() from e
                size += len(chunk)
        finally:
            try:
                f.close()
            except OSError as e:
                raise _DiskError() from e


def fetch_resumable(url, dest, expected_bytes, *, attempts=8, backoff=2.0, max_backoff=60, timeout=120,
                    sleep=time.sleep, opener=urllib.request.urlopen, log=None):
    """Download an http(s) url to dest, resuming from the bytes already in dest with an HTTP Range request (a partial
    file from an earlier attempt or process is continued, not restarted). Any network error, a 5xx or 429, or a short
    body is retried after a wait that doubles from `backoff` up to `max_backoff` seconds. `attempts` counts only
    consecutive tries that added no bytes: a try that wrote bytes resets the count, so a very large file over a bad
    link still finishes. A 4xx other than 416 and 429 raises at once. A server that ignores Range (200) is written from
    byte 0; a 206 whose Content-Range does not start where asked, or a 416 for a partial file, restarts the file.
    Returns True if dest held bytes at the start or any request resumed it (so a checksum failure may be a splice of
    two versions of the file), else False. A local path is copied as fetch() does."""
    dest = Path(dest)
    if not url.startswith(("http://", "https://")):
        fetch(url, dest)
        return False
    expected = int(expected_bytes)
    dest.parent.mkdir(parents=True, exist_ok=True)
    size = dest.stat().st_size if dest.exists() else 0
    if size > expected:
        dest.unlink()
        size = 0
    resumed = size > 0
    if expected == 0:
        dest.touch()
    failures = 0
    while size < expected:
        before, err = size, None
        try:
            if _http_attempt(url, dest, size, expected, timeout, opener):
                break
        except urllib.error.HTTPError as e:
            if e.code != 429 and e.code < 500:
                raise  # 404, 403 and the like: retrying will not help
            err = e
        except _DiskError as e:
            raise e.__cause__
        except (_Retry, OSError, http.client.HTTPException) as e:  # URLError, timeouts, resets, IncompleteRead...
            err = e
        size = dest.stat().st_size if dest.exists() else 0
        if size >= expected:
            break
        failures = 0 if size > before else failures + 1
        if failures >= attempts:
            raise RuntimeError(f"{url}: no progress in {attempts} tries at {size} of {expected} bytes; last error: "
                               f"{err or 'the body ended early'}")
        wait = min(backoff * 2 ** max(failures - 1, 0), max_backoff)
        if log:
            log(f"download of {dest.name}: {err or 'body ended early'}; {size}/{expected} bytes; retry in {wait:g} s")
        sleep(wait)
        resumed = resumed or size > 0  # the next request is a Range request
    return resumed


def download(part, folder, fetcher=fetch, **dl):
    """The part's files in folder, each checked against its bytes and sha256 (ValueError on a mismatch); a file whose
    source publishes no sha256 (empty: HPLT, Nemotron-CC, gated Hub files) is checked against its bytes only. An http(s)
    file is fetched with fetch_resumable (`dl`: its attempts, backoff, sleep, opener, log), so a partial file already in
    folder is continued; a file already complete with the right sha256 is not fetched again. If a file that was
    resumed fails its check, it is deleted and fetched once more from byte 0 before the error is raised."""
    folder.mkdir(parents=True, exist_ok=True)
    for f in part["files"]:
        dest = folder / f["name"]
        want = int(f["bytes"])
        if dest.exists() and dest.stat().st_size == want:
            if not f["sha256"] or sha256_file(dest) == f["sha256"]:
                continue  # an earlier run finished this file
            dest.unlink()  # the right size and the wrong content: not worth resuming
        remote = fetcher is fetch and f["url"].startswith(("http://", "https://"))
        for rnd in (0, 1):
            if remote:
                resumed = fetch_resumable(f["url"], dest, want, **dl)
            else:
                fetcher(f["url"], dest)
                resumed = False
            size, sha = dest.stat().st_size, sha256_file(dest)
            if size == want and (not f["sha256"] or sha == f["sha256"]):
                break
            if rnd == 0 and remote and resumed:
                dest.unlink()  # a resumed file may splice two versions of the file at the server: once more from zero
                continue
            raise ValueError(f"{part['part']}/{f['name']}: got {size} bytes, sha256 {sha[:12]}; expected "
                             f"{f['bytes']} bytes, sha256 {f['sha256'][:12]}")
    return folder


def fill(arg, subs):
    """Replace only the named placeholders, so a command may hold other braces (a dict in an inline script)."""
    for k, v in subs.items():
        arg = arg.replace(k, v)
    return arg


def run_stages(part, raw, work, stages, python=sys.executable):
    """Run the stages in order; returns the last stage's output folder."""
    src = raw
    for i, st in enumerate(stages):
        out = work / f"{i:02d}-{st['name']}"
        out.mkdir(parents=True, exist_ok=True)
        cmd = [fill(a, {"{in}": str(src), "{out}": str(out), "{part}": part["part"], "{python}": python,
                        "{here}": str(HERE)}) for a in st["cmd"]]
        with open(work / f"{i:02d}-{st['name']}.log", "w", encoding="utf-8") as log:
            r = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
        if r.returncode != 0:
            raise RuntimeError(f"{part['part']}: stage {st['name']} exited {r.returncode} (log {log.name})")
        src = out
    return src


def upload_verified(part, out, store, keep_going=None):
    """Upload every file of out, then read each back from the store; returns the outputs list. `keep_going()` is asked
    before each upload: when it says False (the part's claim is lost), ClaimLost stops the upload."""
    outputs = []
    for p in sorted(x for x in out.rglob("*") if x.is_file()):
        rel = p.relative_to(out).as_posix()
        size, sha = p.stat().st_size, sha256_file(p)
        key = f"out/{part['part']}/{rel}"
        if keep_going is not None and not keep_going():
            raise ClaimLost(f"the claim on {part['part']} was lost before the upload of {key}")
        store.put_file(key, p, sha)
        got = store.stat(key)
        if got != (size, sha):
            raise ValueError(f"{key}: stored {got[0]} bytes, sha256 {got[1][:12]}; local {size}, {sha[:12]}")
        outputs.append({"key": key, "bytes": size, "sha256": sha})
    if not outputs:
        raise ValueError(f"{part['part']}: the last stage wrote no file")
    return outputs


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# ---- claims -------------------------------------------------------------------------------------------------------
class ClaimedElsewhere(Exception):
    """Another worker holds this part's claim."""


class ClaimLost(Exception):
    """This worker's claim ran out and another worker took the part: stop working on it."""


class PartDone(Exception):
    """The part's done marker appeared while it was being claimed."""


class Counts(dict):
    """The run's counts (done, failed, skipped, claimed_elsewhere), plus `.held`: {part: (worker, expires)} for the parts
    left held by other workers when the run stopped."""
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.held = {}


class Claims:
    """Claims by conditional put: claims/<part>.json = {"part", "worker", "run", "at", "expires" (epoch seconds),
    "status": "claimed" | "released"}. `run` is a random id of this process, so a claim can be told to be ours even if
    the worker id is shared. A part is taken with put-if-absent. An existing claim is taken over, with a put that
    carries its etag (so one contender wins), when it is released, expired, or this worker's own id (a restarted
    worker). The claim is renewed between the phases of a part, and by a Heartbeat every ttl/4 seconds, so it stays live
    while this process runs. One lock per part keeps the Heartbeat's and the loop's renewals, and forget(), from
    racing; the lock order is always the part's lock, then self.lock.

    The store's put_json_if_absent and replace_json_if return the new etag (a string), or True when the store cannot
    say it (then the claim is read back), or False when the condition failed."""

    def __init__(self, store, worker, ttl, wall=time.time, log=None):
        self.store, self.worker, self.ttl, self.wall, self.log = store, worker, float(ttl), wall, log or (lambda m: None)
        self.run = uuid.uuid4().hex
        self.held = {}  # part -> etag of this worker's claim object
        self.lock = threading.Lock()
        self.plocks = {}

    @staticmethod
    def _key(pid):
        return f"claims/{pid}.json"

    def _plock(self, pid):
        with self.lock:
            return self.plocks.setdefault(pid, threading.Lock())

    def _obj(self, pid, status="claimed"):
        return {"part": pid, "worker": self.worker, "run": self.run, "at": now(), "status": status,
                "expires": self.wall() + self.ttl if status == "claimed" else 0}

    def _mine(self, cur):
        return bool(cur) and cur.get("worker") == self.worker and cur.get("run") == self.run \
            and cur.get("status") == "claimed"

    def _hold(self, pid, written):
        """After a write of ours: keep the etag the store gave, or read the claim back for it. False if the claim is
        not ours any more."""
        if isinstance(written, str):
            with self.lock:
                self.held[pid] = written
            return True
        cur, etag = self.store.get_json_etag(self._key(pid))
        with self.lock:
            if not self._mine(cur):
                self.held.pop(pid, None)
                return False
            self.held[pid] = etag
        return True

    def acquire(self, pid):
        key, mine = self._key(pid), self._obj(pid)
        with self._plock(pid):
            for _ in range(2):  # twice: the claim may be deleted between the failed create and the read
                written = self.store.put_json_if_absent(key, mine)
                if written:
                    return self._hold(pid, written)
                cur, etag = self.store.get_json_etag(key)
                if cur is None:
                    continue
                live = cur.get("status") != "released" and float(cur.get("expires", 0)) >= self.wall()
                if live and cur.get("worker") != self.worker:
                    return False
                if live and pid not in self.held:
                    self.log(f"warning: taking over a live claim on {pid} that has this worker's own id "
                             f"({self.worker[:8]}...): a restart of this worker, or a second process with the same id")
                written = self.store.replace_json_if(key, mine, etag)
                return bool(written) and self._hold(pid, written)
        return False

    def renew(self, pid, heartbeat=False):
        """Push the expiry forward. False if the claim is no longer ours (another worker took it over). From the
        Heartbeat (heartbeat=True) a part that is not held any more is not an error. A refused or failed put is not
        taken to mean "lost": our own earlier write may have applied while its answer was lost, so the claim is read,
        and if it is ours (worker, run and status) the put is tried once more with the etag read."""
        with self._plock(pid):
            with self.lock:
                etag = self.held.get(pid)
            if etag is None:
                return heartbeat
            key, obj = self._key(pid), self._obj(pid)
            try:
                written = self.store.replace_json_if(key, obj, etag)
            except Exception:
                written = False  # the put may or may not have applied: look at the claim
            if not written:
                cur, cur_etag = self.store.get_json_etag(key)  # a failure here is raised: the claim is unknown
                if self._mine(cur):
                    written = self.store.replace_json_if(key, obj, cur_etag)
                if not written:
                    with self.lock:
                        self.held.pop(pid, None)
                    return False
            return self._hold(pid, written)

    def release(self, pid):
        """Mark the claim released so another worker can take the part. Does nothing if we do not hold it."""
        with self._plock(pid):
            with self.lock:
                etag = self.held.pop(pid, None)
            if etag is not None:
                self.store.replace_json_if(self._key(pid), self._obj(pid, "released"), etag)

    def forget(self, pid):
        """The part is done: stop renewing its claim, and leave the claim as it is (the done marker governs). Takes the
        part's lock, so a renewal in progress finishes first and cannot put the part back into `held` afterwards."""
        with self._plock(pid), self.lock:
            self.held.pop(pid, None)


class Heartbeat:
    """A background thread that renews every claim this worker holds, every `interval` seconds, until the with-block
    ends. It keeps a claim live through a long download or stage, so the claim's ttl need not cover the longest phase,
    only a gap in the heartbeat (a store outage). A renewal that fails is logged; the loop finds the claim lost at its
    next renewal. Nothing in a beat, not even the log call, can end the thread."""

    def __init__(self, claims, interval, log=print):
        self.claims, self.interval, self.log = claims, max(float(interval), 0.01), log
        self.stop, self.thread = threading.Event(), None

    def __enter__(self):
        self.thread = threading.Thread(target=self._loop, name="claim-heartbeat", daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()

    def _say(self, msg):
        try:
            self.log(msg)
        except Exception:
            pass

    def _loop(self):
        while not self.stop.wait(self.interval):
            try:
                with self.claims.lock:
                    pids = list(self.claims.held)
                for pid in pids:
                    try:
                        if not self.claims.renew(pid, heartbeat=True):
                            self._say(f"heartbeat: the claim on {pid} is no longer ours")
                    except Exception as e:  # a store error: try again at the next beat
                        self._say(f"heartbeat: could not renew the claim on {pid}: {e}")
            except Exception:
                pass


# ---- the loop -----------------------------------------------------------------------------------------------------
DEFAULT_CLAIM_TTL = 240  # s; the heartbeat renews every 60 s, and a dead worker's parts free up before the idle shutdown
DEFAULT_IDLE_SHUTDOWN = 300  # s
CLAIM_ERROR_LIMIT = 3  # passes in which the claim step of one part may fail before the run stops asking for it


def run(queue_path, store, stages, work, *, fetcher=fetch, idle_shutdown=DEFAULT_IDLE_SHUTDOWN, poll=30, on_idle=None,
        clock=time.monotonic, sleep=time.sleep, log=print, worker_id=None, claim_ttl=DEFAULT_CLAIM_TTL, part_retries=2,
        download_attempts=8, download_opts=None):
    """Process every part of the queue that has no done marker, then wait for new parts; stop after idle_shutdown
    seconds with nothing to do. A part is claimed (claims/<part>.json) before its download; a part claimed by another
    worker is skipped and looked at again on the next pass. A part whose download fails is put back and tried again
    after the other parts, up to part_retries more times, then counted failed (its claim released); a part whose stage
    or upload fails is counted failed at once. `worker_id` defaults to an id kept in <work>/.worker-id (one work folder
    per worker). Returns {"done", "failed", "skipped", "claimed_elsewhere"}; the last is the parts that are not done
    and not failed when the run stops and are held by other workers (also logged, with the claim's expiry). A part whose
    claim step failed in CLAIM_ERROR_LIMIT passes is counted failed (no state is written for it)."""
    work = Path(work)
    missing = [m for m in ("get_json_etag", "put_json_if_absent", "replace_json_if") if not hasattr(store, m)]
    if missing:
        raise TypeError(f"the store ({type(store).__name__}) needs the claim methods {', '.join(missing)}: "
                        "get_json_etag(key) -> (obj, etag), put_json_if_absent(key, obj), replace_json_if(key, obj, etag)")
    if float(claim_ttl) <= 0:
        raise ValueError("claim_ttl must be more than 0 seconds")
    claims = Claims(store, worker_id or _work_worker_id(work), claim_ttl, log=log)
    dl = dict(download_opts or {}, attempts=download_attempts)
    dl.setdefault("log", log)
    counts = Counts(done=0, failed=0, claimed_elsewhere=0,
                    skipped=sum(1 for p in read_queue(queue_path) if store.exists(f"done/{p['part']}.json")))
    failed, tries, claim_errors = set(), {}, {}
    idle_since = None
    with Heartbeat(claims, claims.ttl / 4, log), ThreadPoolExecutor(max_workers=1) as pool:
        while True:
            queue = read_queue(queue_path)
            todo = [p for p in queue
                    if p["part"] not in failed and not store.exists(f"done/{p['part']}.json")]
            worked = False  # did this pass do any part itself, or was every part left to another worker?
            if todo:
                nxt = pool.submit(_download_state, todo[0], work, store, fetcher, claims, dl)
            for i, part in enumerate(todo):
                pid, pwork = part["part"], work / part["part"]
                try:
                    raw = nxt.result()
                except Exception as e:
                    raw = e
                if i + 1 < len(todo):  # part N+1 downloads while part N is processed
                    nxt = pool.submit(_download_state, todo[i + 1], work, store, fetcher, claims, dl)
                if isinstance(raw, (ClaimedElsewhere, ClaimLost, PartDone)):
                    if isinstance(raw, PartDone):
                        counts["skipped"] += 1
                    else:
                        worked = worked or isinstance(raw, ClaimLost)
                    if isinstance(raw, ClaimLost):
                        shutil.rmtree(pwork, ignore_errors=True)  # the part is another worker's now: free the disk
                    log(f"left to another worker: {pid} ({raw})")
                    continue
                if isinstance(raw, Exception) and pid not in claims.held:
                    # the claim step itself failed (a store error): nothing was claimed, so no state is written; it is
                    # asked for again next pass, and counts as failed after CLAIM_ERROR_LIMIT passes
                    claim_errors[pid] = claim_errors.get(pid, 0) + 1
                    if claim_errors[pid] >= CLAIM_ERROR_LIMIT:
                        failed.add(pid)
                        counts["failed"] += 1
                        log(f"FAILED to claim {pid} ({claim_errors[pid]} passes): {raw}")
                    else:
                        log(f"could not claim {pid} (try {claim_errors[pid]} of {CLAIM_ERROR_LIMIT}): {raw}")
                    continue
                worked = True
                state = _state(store, pid)
                try:
                    if isinstance(raw, Exception):
                        raise raw
                    _renew(claims, pid, "start")  # the part may have waited in the prefetch slot behind another
                    out = run_stages(part, raw, pwork, stages)
                    _renew(claims, pid, "processed, before upload")
                    store.put_json(f"state/{pid}.json", dict(state, status="processed", updated=now()))
                    outputs = upload_verified(part, out, store, lambda: pid in claims.held)
                    store.put_json(f"state/{pid}.json", dict(state, status="uploaded", outputs=outputs, updated=now()))
                    shutil.rmtree(pwork)  # raw data and local outputs go only after every upload is verified
                    _renew(claims, pid, "uploaded")
                    store.put_json(f"done/{pid}.json", {"part": pid, "outputs": outputs, "at": now()})
                    claims.forget(pid)
                    counts["done"] += 1
                    log(f"done {pid}: {len(outputs)} files uploaded and verified")
                except ClaimLost as e:  # no done marker: the part is the other worker's now (its outputs, if any were
                    # uploaded, are the same bytes that the other worker will write)
                    shutil.rmtree(pwork, ignore_errors=True)
                    log(f"stopped {pid}: {e}")
                except Exception as e:
                    store.put_json(f"state/{pid}.json", dict(state, status="failed", error=str(e)[:500], updated=now()))
                    tries[pid] = tries.get(pid, 0) + 1
                    if not isinstance(raw, Exception) or tries[pid] > part_retries:
                        # a failing stage or upload is not tried again in this run; a failing download is, part_retries times
                        failed.add(pid)
                        counts["failed"] += 1
                        _release(claims, pid, log)
                        log(f"FAILED {pid}: {e}")
                    else:
                        log(f"failed {pid} (try {tries[pid]} of {part_retries + 1}), will retry after the other parts: {e}")
            if worked:
                idle_since = None
                continue
            idle_since = idle_since if idle_since is not None else clock()
            if clock() - idle_since >= idle_shutdown:
                log(f"idle for {idle_shutdown} s: stopping")
                _held_by_others(queue_path, store, claims, failed, counts, log)
                if on_idle:
                    subprocess.run(shlex.split(on_idle))
                return counts
            sleep(poll)


def _held_by_others(queue_path, store, claims, failed, counts, log):
    """The parts that are not done and not failed and whose claim belongs to another worker: logged with the claim's
    expiry, and counted as claimed_elsewhere."""
    held = {}
    for p in read_queue(queue_path):
        pid = p["part"]
        if pid in failed or store.exists(f"done/{pid}.json"):
            continue
        cur, _ = store.get_json_etag(f"claims/{pid}.json")
        if cur and cur.get("status") == "claimed" and cur.get("worker") != claims.worker:
            held[pid] = (cur.get("worker"), float(cur.get("expires", 0)))
    counts["claimed_elsewhere"], counts.held = len(held), held
    for pid, (worker, exp) in held.items():
        left = exp - claims.wall()
        log(f"not done, held by another worker: {pid} (worker {str(worker)[:8]}..., claim expires "
            f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(exp))}, " +
            (f"in {left:.0f} s)" if left > 0 else "already expired: a worker that runs on takes it)"))


def _work_worker_id(work):
    """This work folder's worker id: made once, kept in <work>/.worker-id, so a restart on the same folder takes back
    its own claims at once. One work folder per worker."""
    p = Path(work) / ".worker-id"
    try:
        wid = p.read_text(encoding="utf-8").strip()
        if wid:
            return wid
    except FileNotFoundError:
        pass
    p.parent.mkdir(parents=True, exist_ok=True)
    wid = uuid.uuid4().hex
    try:
        fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:  # made by another process meanwhile (or a crash left it empty)
        return p.read_text(encoding="utf-8").strip() or _rewrite_worker_id(p, wid)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(wid)
    return wid


def _rewrite_worker_id(p, wid):
    p.write_text(wid, encoding="utf-8")
    return wid


def _renew(claims, pid, phase):
    if not claims.renew(pid):
        raise ClaimLost(f"the claim on {pid} was taken by another worker (seen at {phase}); no done marker is "
                        "written for it")


def _release(claims, pid, log):
    try:
        claims.release(pid)
    except Exception as e:  # a failed release only delays another worker until the claim expires
        log(f"could not release the claim on {pid}: {e}")


def _state(store, pid):
    key = f"state/{pid}.json"
    return store.get_json(key) if store.exists(key) else {"part": pid, "attempt": 0}


def _download_state(part, work, store, fetcher, claims=None, dl=None):
    pid = part["part"]
    if claims is not None:
        if store.exists(f"done/{pid}.json"):
            raise PartDone(f"{pid} is done")
        if not claims.acquire(pid):
            raise ClaimedElsewhere(f"claims/{pid}.json is held by another worker")
        if store.exists(f"done/{pid}.json"):  # finished by another worker between the check and the claim
            raise PartDone(f"{pid} is done")
    state = _state(store, pid)
    state = dict(state, attempt=int(state.get("attempt", 0)) + 1, status="downloading", started=now(), error=None)
    store.put_json(f"state/{pid}.json", state)
    pwork = work / pid
    if pwork.exists():  # a leftover of an interrupted attempt: keep raw/ (a partial download resumes), drop the rest
        for child in pwork.iterdir():
            if child.name != "raw":
                shutil.rmtree(child) if child.is_dir() else child.unlink()
    keep = {f["name"] for f in part["files"]}
    if (pwork / "raw").is_dir():  # a file of an earlier queue entry for this part id must not reach the stages
        for child in (pwork / "raw").iterdir():
            if child.name not in keep:
                shutil.rmtree(child) if child.is_dir() else child.unlink()
    raw = download(part, pwork / "raw", fetcher, **(dl or {}))
    if claims is not None:
        _renew(claims, pid, "downloaded")
    store.put_json(f"state/{pid}.json", dict(state, status="downloaded", downloaded=now()))
    return raw


def dry_run(queue_path, stages, store_spec, log=print):
    """The plan, without reading or writing the store."""
    queue = read_queue(queue_path)
    log(f"dry run: {len(queue)} parts, {len(stages)} stages, store {store_spec}")
    for p in queue:
        log(f"part {p['part']}: download {len(p['files'])} file(s), {sum(int(f['bytes']) for f in p['files'])} bytes, "
            f"each checked against its sha256 (resumed with a Range request after an error); "
            f"claim claims/{p['part']}.json first (conditional put, If-None-Match); "
            f"stages {', '.join(s['name'] for s in stages)}; "
            f"upload to out/{p['part']}/, verify, delete local, then done/{p['part']}.json")
    return len(queue)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("make-queue")
    g = q.add_mutually_exclusive_group(required=True)
    g.add_argument("--sha256sums", help="a folder with a SHA256SUMS file (sample-1pct)")
    g.add_argument("--source-list", help="T02 R2's source_list_v1_files.csv")
    q.add_argument("--pack", action="append", help="only these packs (with --source-list)")
    q.add_argument("--out", required=True)
    r = sub.add_parser("run")
    r.add_argument("--queue", required=True)
    r.add_argument("--stages", required=True)
    r.add_argument("--store", required=True, help="a local folder or s3://bucket/prefix")
    r.add_argument("--work", required=True, help="local scratch folder for downloads and stage outputs")
    r.add_argument("--idle-shutdown", type=float, default=DEFAULT_IDLE_SHUTDOWN)
    r.add_argument("--poll", type=float, default=30)
    r.add_argument("--on-idle", help="command to run when the run stops idle, e.g. a shutdown command")
    r.add_argument("--worker-id", help="this worker's id in the part claims (default: a random id made once and kept in "
                   "<work>/.worker-id, so use one --work folder per worker); give each worker slot a stable id so that "
                   "a worker restarted, even on a new machine or folder, takes back its own claims")
    r.add_argument("--claim-ttl", type=float, default=DEFAULT_CLAIM_TTL, help="seconds a claim lasts without renewal (default 240); "
                   "a background heartbeat renews it every ttl/4 s (60 s) while the worker runs; --idle-shutdown should "
                   "be longer than this, so a dead worker's parts are taken over before the others stop")
    r.add_argument("--download-attempts", type=int, default=8, help="consecutive download tries that add no bytes "
                   "before the download fails (default 8; a try that adds bytes resets the count)")
    r.add_argument("--part-retries", type=int, default=2, help="how many more times a failed part is tried, after the "
                   "other parts, before it counts as failed (default 2)")
    r.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "make-queue":
        parts = queue_from_sha256sums(a.sha256sums) if a.sha256sums else queue_from_source_list(a.source_list, a.pack)
        with open(a.out, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(p, sort_keys=True) + "\n" for p in parts)
        print(f"wrote {a.out}: {len(parts)} parts, {sum(len(p['files']) for p in parts)} files")
        return 0
    if a.claim_ttl <= 0:
        ap.error("--claim-ttl must be more than 0 seconds")
    stages = json.loads(Path(a.stages).read_text(encoding="utf-8"))["stages"]
    if a.dry_run:
        dry_run(a.queue, stages, a.store)
        return 0
    if a.idle_shutdown <= a.claim_ttl:
        print(f"warning: --idle-shutdown {a.idle_shutdown:g} s is not longer than --claim-ttl {a.claim_ttl:g} s: if another "
              "worker dies, the parts it held stay claimed for up to the ttl, and this worker may stop before they "
              "can be taken over. (A longer idle shutdown is needed but not enough: if the last holder dies late in this "
              "worker's idle window, its parts are listed in the summary as claimed by another worker, and a worker "
              "must be run again.)", file=sys.stderr)
    t0 = time.time()
    c = run(a.queue, open_store(a.store), stages, a.work, idle_shutdown=a.idle_shutdown, poll=a.poll,
            on_idle=a.on_idle, worker_id=a.worker_id, claim_ttl=a.claim_ttl, part_retries=a.part_retries,
            download_attempts=a.download_attempts)
    held = ""
    if c.held:
        first = min(exp for _, exp in c.held.values())
        held = f" (the first claim expires {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(first))})"
    print(f"done {c['done']}, failed {c['failed']}, skipped (already done) {c['skipped']}, claimed by another worker "
          f"{c['claimed_elsewhere']}{held}; {time.time() - t0:.1f} s")
    return 1 if c["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
