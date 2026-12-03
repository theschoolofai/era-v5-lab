#!/usr/bin/env python3
"""stream_v1.py - T02 R1: a streaming orchestrator for the data pipeline (TSAI's production-readiness task 1, 3 Dec).

A part is one or more files with known bytes and sha256 (one raw Hub file, or one shard's three files). For each part:

  queue     the parts come from a JSON-lines file, one part per line: {"part": id, "files": [{"name", "url", "bytes",
            "sha256"}]}. The file is read again whenever the parts in hand are done, so parts can be added while it runs.
            `make_queue` builds it from T02 R2's file list (source_list_v1_files.csv) or from a folder with SHA256SUMS.
  state     state/<part>.json in the store: status (downloaded, processed, uploaded, failed), attempt, outputs, error.
            done/<part>.json is written last, after every output is uploaded and verified. A part with a done marker is
            skipped, so a restart, or a second run over the same queue, redoes nothing that finished: idempotent. A part
            without one is done again from the download on.
  download  part N+1 is downloaded, and its files' bytes and sha256 checked, in a background thread while part N is
            processed.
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
        --work <scratch dir> [--idle-shutdown 300] [--poll 30] [--on-idle "<command>"] [--dry-run]
"""
import argparse
import csv
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
import urllib.request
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


class S3Store:
    """The store in s3://bucket/prefix. Uploads carry the file's sha256 as S3's own checksum (ChecksumSHA256), and
    stat() reads it back with head_object, so a verified upload is S3's checksum, not a value this program keeps."""

    def __init__(self, url, client=None):
        bucket, _, prefix = url[len("s3://"):].partition("/")
        self.bucket, self.prefix = bucket, prefix.strip("/")
        if client is None:
            import boto3  # only when an S3 store is used
            client = boto3.client("s3")
        self.s3 = client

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
    """One part per file of T02 R2's source_list_v1_files.csv, downloaded from the Hub at its pinned revision."""
    out = []
    with open(csv_path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if packs and r["pack_id"] not in packs:
                continue
            url = f"https://huggingface.co/datasets/{r['hub_id']}/resolve/{r['revision']}/{r['path']}"
            name = r["path"].replace("/", "__")
            out.append({"part": f"{r['pack_id']}--{name}", "files": [
                {"name": Path(r["path"]).name, "url": url, "bytes": int(r["bytes"]), "sha256": r["sha256"]}]})
    return out


# ---- one part -----------------------------------------------------------------------------------------------------
def fetch(url, dest):
    """Copy a local path, or download an http(s) url, to dest."""
    if url.startswith(("http://", "https://")):
        req = urllib.request.Request(url, headers={"User-Agent": "era-v5-data-b-stream"})
        with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
            shutil.copyfileobj(r, f, CHUNK)
    else:
        shutil.copyfile(url[len("file://"):] if url.startswith("file://") else url, dest)


def download(part, folder, fetcher=fetch):
    """The part's files in folder, each checked against its bytes and sha256 (ValueError on a mismatch)."""
    folder.mkdir(parents=True, exist_ok=True)
    for f in part["files"]:
        dest = folder / f["name"]
        fetcher(f["url"], dest)
        size, sha = dest.stat().st_size, sha256_file(dest)
        if size != int(f["bytes"]) or sha != f["sha256"]:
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


def upload_verified(part, out, store):
    """Upload every file of out, then read each back from the store; returns the outputs list."""
    outputs = []
    for p in sorted(x for x in out.rglob("*") if x.is_file()):
        rel = p.relative_to(out).as_posix()
        size, sha = p.stat().st_size, sha256_file(p)
        key = f"out/{part['part']}/{rel}"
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


# ---- the loop -----------------------------------------------------------------------------------------------------
def run(queue_path, store, stages, work, *, fetcher=fetch, idle_shutdown=300, poll=30, on_idle=None,
        clock=time.monotonic, sleep=time.sleep, log=print):
    """Process every part of the queue that has no done marker, then wait for new parts; stop after idle_shutdown
    seconds with nothing to do. Returns {"done": n, "failed": n, "skipped": n}."""
    work = Path(work)
    counts = {"done": 0, "failed": 0,
              "skipped": sum(1 for p in read_queue(queue_path) if store.exists(f"done/{p['part']}.json"))}
    failed = set()
    idle_since = None
    with ThreadPoolExecutor(max_workers=1) as pool:
        while True:
            queue = read_queue(queue_path)
            todo = [p for p in queue if p["part"] not in failed and not store.exists(f"done/{p['part']}.json")]
            if not todo:
                idle_since = idle_since if idle_since is not None else clock()
                if clock() - idle_since >= idle_shutdown:
                    log(f"idle for {idle_shutdown} s: stopping")
                    if on_idle:
                        subprocess.run(shlex.split(on_idle))
                    return counts
                sleep(poll)
                continue
            idle_since = None
            nxt = pool.submit(_download_state, todo[0], work, store, fetcher)
            for i, part in enumerate(todo):
                pid, pwork = part["part"], work / part["part"]
                try:
                    raw = nxt.result()
                except Exception as e:
                    raw = e
                if i + 1 < len(todo):  # part N+1 downloads while part N is processed
                    nxt = pool.submit(_download_state, todo[i + 1], work, store, fetcher)
                state = _state(store, pid)
                try:
                    if isinstance(raw, Exception):
                        raise raw
                    out = run_stages(part, raw, pwork, stages)
                    store.put_json(f"state/{pid}.json", dict(state, status="processed", updated=now()))
                    outputs = upload_verified(part, out, store)
                    store.put_json(f"state/{pid}.json", dict(state, status="uploaded", outputs=outputs, updated=now()))
                    shutil.rmtree(pwork)  # raw data and local outputs go only after every upload is verified
                    store.put_json(f"done/{pid}.json", {"part": pid, "outputs": outputs, "at": now()})
                    counts["done"] += 1
                    log(f"done {pid}: {len(outputs)} files uploaded and verified")
                except Exception as e:
                    store.put_json(f"state/{pid}.json", dict(state, status="failed", error=str(e)[:500], updated=now()))
                    failed.add(pid)
                    counts["failed"] += 1
                    log(f"FAILED {pid}: {e}")


def _state(store, pid):
    key = f"state/{pid}.json"
    return store.get_json(key) if store.exists(key) else {"part": pid, "attempt": 0}


def _download_state(part, work, store, fetcher):
    pid = part["part"]
    state = _state(store, pid)
    state = dict(state, attempt=int(state.get("attempt", 0)) + 1, status="downloading", started=now(), error=None)
    store.put_json(f"state/{pid}.json", state)
    pwork = work / pid
    if pwork.exists():
        shutil.rmtree(pwork)  # a leftover of an interrupted attempt: start the part again from the download
    raw = download(part, pwork / "raw", fetcher)
    store.put_json(f"state/{pid}.json", dict(state, status="downloaded", downloaded=now()))
    return raw


def dry_run(queue_path, stages, store_spec, log=print):
    """The plan, without reading or writing the store."""
    queue = read_queue(queue_path)
    log(f"dry run: {len(queue)} parts, {len(stages)} stages, store {store_spec}")
    for p in queue:
        log(f"part {p['part']}: download {len(p['files'])} file(s), {sum(int(f['bytes']) for f in p['files'])} bytes, "
            f"each checked against its sha256; stages {', '.join(s['name'] for s in stages)}; "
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
    r.add_argument("--idle-shutdown", type=float, default=300)
    r.add_argument("--poll", type=float, default=30)
    r.add_argument("--on-idle", help="command to run when the run stops idle, e.g. a shutdown command")
    r.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "make-queue":
        parts = queue_from_sha256sums(a.sha256sums) if a.sha256sums else queue_from_source_list(a.source_list, a.pack)
        with open(a.out, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(p, sort_keys=True) + "\n" for p in parts)
        print(f"wrote {a.out}: {len(parts)} parts, {sum(len(p['files']) for p in parts)} files")
        return 0
    stages = json.loads(Path(a.stages).read_text(encoding="utf-8"))["stages"]
    if a.dry_run:
        dry_run(a.queue, stages, a.store)
        return 0
    t0 = time.time()
    c = run(a.queue, open_store(a.store), stages, a.work, idle_shutdown=a.idle_shutdown, poll=a.poll,
            on_idle=a.on_idle)
    print(f"done {c['done']}, failed {c['failed']}, skipped (already done) {c['skipped']}; {time.time() - t0:.1f} s")
    return 1 if c["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
