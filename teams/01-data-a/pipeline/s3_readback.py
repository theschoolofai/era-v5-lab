"""R3 (TSAI, 3 Dec): read back every shard from S3 and compare sha256 before raw data is deleted.

  python -I teams/01-data-a/pipeline/s3_readback.py --shards <run>/shards --s3 s3://<bucket>/<prefix> --out <receipt.json>
         [--dry-run] [--layout flat|pack-split] [--workers 8] [--check-local]
  python -I teams/01-data-a/pipeline/s3_readback.py --gate <receipt.json> --shards <run>/shards      # before deleting raw

WHAT IS READ BACK
  For every shard that shards_summary.json lists as written: its manifest (<shard_id>.json, compared with the local file's
  sha256) and the four files the manifest hashes: payload .bin (payload_sha256, payload_bytes), index .idx.npy
  (index_sha256), sample metadata .docs.parquet (sample_metadata_sha256) and quality report (quality_report_sha256). Plus
  shards_summary.json and cleaning_pipeline.json themselves. Each object is streamed from S3 and hashed in memory: nothing
  is written to disk. The expected hashes come from the local shard folder the writer made, not from S3.
KEYS
  --layout flat (default): <prefix>/<file>, the writer's own relative URIs. pack-split: <prefix>/<pack>/<split>/<file>, the
  layout of shard_manifest_v1.template.json. A manifest URI that is already s3://... is used as it is.
RECEIPT (--out, JSON): every object (key, expected and read sha256, bytes, status), the counts, the sha256 of the local
  shards_summary.json and of the manifest list, "verified" and "raw_deletion_allowed". Deletion is allowed only when this
  was not a dry run, every written shard is covered, and every object read back with the expected sha256 and size.
GATE (--gate): the step that deletes raw data runs this first. It re-reads the local shard folder and refuses unless the
  receipt allows deletion and still describes these shards (same summary and manifest-list sha256, same shard set).
DRY RUN (--dry-run): no network and no AWS library needed. It builds the same plan (keys, expected sha256, bytes to read),
  checks the local folder (every written shard has its manifest; with --check-local, every local file's sha256 is the
  manifest's), writes the receipt with "dry_run": true and "raw_deletion_allowed": false, and exits 0 if the plan is sound.
CREDENTIALS: boto3's default chain (role, environment or profile). No keys are read or written by this file.
EXIT: 0 verified (or a sound dry-run plan; or the gate allows deletion), 1 otherwise.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse

sys.dont_write_bytecode = True

CHUNK = 8 * 1024 * 1024
FILES = (("payload_uri", "payload_sha256", "payload_bytes"), ("index_uri", "index_sha256", None),
         ("sample_metadata_uri", "sample_metadata_sha256", None), ("quality_report_uri", "quality_report_sha256", None))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def _manifest_sha(items):
    return hashlib.sha256("\n".join(f"{sid} {sha}" for sid, sha in sorted(items)).encode()).hexdigest()


def plan(shards_dir, s3, layout="flat", check_local=False):
    """The objects to read back, with their expected sha256 and size; and the problems with the local folder."""
    shards_dir = Path(shards_dir)
    parsed = urlparse(s3)
    if parsed.scheme != "s3" or not parsed.netloc:
        raise ValueError("--s3 must be s3://<bucket>/<prefix>")
    bucket, prefix = parsed.netloc, parsed.path.strip("/")
    summary_path = shards_dir / "shards_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    written = {x["shard_id"]: name for name, e in summary["parts"].items() if e.get("status") == "written" for x in e["shards"]}
    problems, objects, manifests = [], [], []

    def key_for(uri, pack, split):
        if uri.startswith("s3://"):
            u = urlparse(uri)
            return u.netloc, u.path.lstrip("/")
        name = Path(uri).name
        parts = [prefix] + ([pack, split] if layout == "pack-split" else []) + [name]
        return bucket, "/".join(p for p in parts if p)

    for sid in sorted(written):
        mpath = shards_dir / f"{sid}.json"
        if not mpath.is_file():
            problems.append(f"shard {sid}: listed as written but has no local manifest")
            continue
        m = json.loads(mpath.read_text(encoding="utf-8"))
        if m.get("shard_id") != sid:
            problems.append(f"shard {sid}: manifest names shard {m.get('shard_id')}")
            continue
        msha = sha256_file(mpath)
        manifests.append((sid, msha))
        b, k = key_for(mpath.name, m.get("pack_id"), m.get("split"))
        objects.append({"shard_id": sid, "file": mpath.name, "bucket": b, "key": k, "sha256": msha,
                        "bytes": mpath.stat().st_size})
        for uri_field, sha_field, bytes_field in FILES:
            uri, sha = m.get(uri_field), m.get(sha_field)
            if not uri or not sha:
                problems.append(f"shard {sid}: manifest lacks {uri_field} or {sha_field}")
                continue
            local = shards_dir / Path(uri).name
            size = m.get(bytes_field) if bytes_field else (local.stat().st_size if local.is_file() else None)
            b, k = key_for(uri, m.get("pack_id"), m.get("split"))
            objects.append({"shard_id": sid, "file": Path(uri).name, "bucket": b, "key": k, "sha256": sha, "bytes": size})
            if check_local:
                if not local.is_file():
                    problems.append(f"shard {sid}: local {local.name} missing")
                elif sha256_file(local) != sha:
                    problems.append(f"shard {sid}: local {local.name} sha256 differs from the manifest")
    for extra in ("shards_summary.json", "cleaning_pipeline.json"):
        path = shards_dir / extra
        if path.is_file():
            b, k = key_for(extra, None, None)
            objects.append({"shard_id": None, "file": extra, "bucket": b, "key": k, "sha256": sha256_file(path),
                            "bytes": path.stat().st_size})
        elif extra == "cleaning_pipeline.json":
            problems.append("local cleaning_pipeline.json missing")
    on_disk = {p.name[:-5] for p in shards_dir.glob("*.json")
               if p.name not in ("shards_summary.json", "cleaning_pipeline.json") and not p.name.endswith(".quality_report.json")}
    if on_disk - set(written):
        problems.append(f"manifests on disk not listed as written in shards_summary.json: {sorted(on_disk - set(written))}")
    identity = {"shards_summary_sha256": sha256_file(summary_path), "manifest_list_sha256": _manifest_sha(manifests),
                "shards": sorted(written)}
    return objects, identity, problems


def read_back(obj, client):
    """Stream one object and hash it in memory."""
    try:
        body = client.get_object(Bucket=obj["bucket"], Key=obj["key"])["Body"]
        h, n = hashlib.sha256(), 0
        for chunk in body.iter_chunks(CHUNK):
            h.update(chunk)
            n += len(chunk)
    except Exception as e:  # missing object, access denied, network: recorded per object, never fatal for the others
        return dict(obj, read_sha256=None, read_bytes=None, status=f"error: {type(e).__name__}: {str(e)[:160]}")
    ok = h.hexdigest() == obj["sha256"] and (obj["bytes"] is None or n == obj["bytes"])
    status = "ok" if ok else ("sha256 mismatch" if h.hexdigest() != obj["sha256"] else "size mismatch")
    return dict(obj, read_sha256=h.hexdigest(), read_bytes=n, status=status)


def verify(shards_dir, s3, *, client=None, dry_run=False, layout="flat", workers=8, check_local=False):
    objects, identity, problems = plan(shards_dir, s3, layout, check_local)
    if dry_run:
        results = [dict(o, read_sha256=None, read_bytes=None, status="planned") for o in objects]
    else:
        if client is None:
            import boto3  # only for a real run; the dry run and the tests need no AWS library
            client = boto3.client("s3")
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            results = list(pool.map(lambda o: read_back(o, client), objects))
        problems += [f"{r['bucket']}/{r['key']}: {r['status']}" for r in results if r["status"] != "ok"]
    covered = {r["shard_id"] for r in results if r["shard_id"]}
    missing = sorted(set(identity["shards"]) - covered)
    if missing:
        problems.append(f"written shards not covered: {missing}")
    verified = not dry_run and not problems and all(r["status"] == "ok" for r in results)
    return {"tool": "s3_readback.py", "code_sha256": hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
            "s3": s3, "layout": layout, "dry_run": dry_run, **identity,
            "counts": {"shards": len(identity["shards"]), "objects": len(results),
                       "ok": sum(r["status"] == "ok" for r in results),
                       "failed": sum(r["status"] not in ("ok", "planned") for r in results),
                       "bytes": sum(r["bytes"] or 0 for r in results)},
            "verified": verified, "raw_deletion_allowed": verified, "problems": problems, "objects": results}


def gate(receipt_path, shards_dir):
    """Problems that forbid deleting raw data; an empty list allows it."""
    r = json.loads(Path(receipt_path).read_text(encoding="utf-8"))
    problems = []
    if r.get("dry_run"):
        problems.append("the receipt is from a dry run")
    if not (r.get("verified") and r.get("raw_deletion_allowed")):
        problems.append("the receipt does not allow deletion")
    objects, identity, local_problems = plan(shards_dir, r["s3"], r.get("layout", "flat"))
    problems += [f"local shard folder: {p}" for p in local_problems]
    for field in ("shards_summary_sha256", "manifest_list_sha256", "shards"):
        if r.get(field) != identity[field]:
            problems.append(f"the receipt's {field} is not the local shard folder's: the shards changed after the read-back")
    read = {(o["bucket"], o["key"], o["sha256"]) for o in r.get("objects", []) if o.get("status") == "ok"}
    unread = [o["key"] for o in objects if (o["bucket"], o["key"], o["sha256"]) not in read]
    if unread:
        problems.append(f"{len(unread)} object(s) not read back with the expected sha256, e.g. {unread[:3]}")
    return problems


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shards", type=Path, required=True, help="the local shard folder run_shards.py wrote")
    ap.add_argument("--s3", help="s3://<bucket>/<prefix> the shards were uploaded to")
    ap.add_argument("--out", type=Path, help="the receipt (JSON)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--layout", choices=("flat", "pack-split"), default="flat")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--check-local", action="store_true", help="also hash every local file against its manifest")
    ap.add_argument("--gate", type=Path, help="a receipt: check it allows deleting the raw data of these shards")
    a = ap.parse_args(argv)
    if a.gate:
        problems = gate(a.gate, a.shards)
        print(json.dumps({"raw_deletion_allowed": not problems, "problems": problems}, indent=1))
        return 0 if not problems else 1
    if not (a.s3 and a.out):
        ap.error("--s3 and --out are required (or --gate)")
    receipt = verify(a.shards, a.s3, dry_run=a.dry_run, layout=a.layout, workers=a.workers, check_local=a.check_local)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(receipt, f, indent=1, sort_keys=True)
        f.write("\n")
    print(json.dumps({k: receipt[k] for k in ("s3", "dry_run", "counts", "verified", "raw_deletion_allowed")}, indent=1))
    for p in receipt["problems"][:50]:
        print("FAIL", p, file=sys.stderr)
    return 0 if (receipt["verified"] or (a.dry_run and not receipt["problems"])) else 1


if __name__ == "__main__":
    sys.exit(main())
