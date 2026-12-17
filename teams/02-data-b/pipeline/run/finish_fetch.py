"""finish_fetch.py - fetch exactly the WINNING objects of a pack for the finish step, resumably, within an explicit scratch budget (FL-005, FL-006).

The old finish_all.sh synced every attempt folder of a pack (out/<part>/<attempt>/ of losers and orphans too), deleted the local copy after any failure, and needed a disk nobody
had provisioned. Here:
  plan     reads the pack's done markers (small JSON), refuses a pack with a part that has none, lists the exact objects the markers name (key, bytes, sha256) and their total, and
           REFUSES before any transfer when the scratch folder's filesystem cannot hold them plus a margin. The marker's `outputs` are the committed inventory; nothing else is fetched.
  fetch    streams each object, hashes it while it streams and compares size and sha256 with the marker's. A verified object gets a receipt; on a later run an object whose file and receipt
           still match is not fetched again, so a late failure repeats only the failed objects. A mismatching object is removed and reported, and the command exits 1.
  receipt  checks a finish receipt: production accepts only status complete AND completion s3_verified; a rehearsal also accepts local_only and says so.
  free-gb  prints the free space of a folder.

  finish_fetch.py plan    --store S --queue Q --local L [--margin 1.1] [--free-bytes N]
  finish_fetch.py fetch   --store S --local L [--workers 8]
  finish_fetch.py receipt --file finish_receipt.json [--rehearsal]
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import stream_v1  # noqa: E402


class FinishRefused(ValueError):
    pass


def plan(store, queue, local, margin=1.1, free_bytes=None):
    parts = [p["part"] for p in queue]
    listed = {n[:-5] for n in store.names("done/") if n.endswith(".json")}
    missing = [p for p in parts if p not in listed]
    if missing:
        raise FinishRefused(f"{len(missing)} of {len(parts)} parts have no done marker (first: {missing[0]}): the pack is not finished, there is nothing to verify yet")
    objects, markers = [], {}
    for pid in parts:
        m = store.get_json(f"done/{pid}.json")
        markers[pid] = m
        outs = m.get("outputs") or []
        if not outs or m.get("attempt") is None:
            raise FinishRefused(f"{pid}: the done marker names no winning attempt or no output objects")
        for o in outs:
            if not (o.get("key", "").startswith(f"out/{pid}/{m['attempt']}/") and isinstance(o.get("bytes"), int) and len(o.get("sha256", "")) == 64):
                raise FinishRefused(f"{pid}: output {o.get('key')!r} is not under the winning attempt {m['attempt']} or lacks bytes/sha256")
            objects.append({"key": o["key"], "bytes": o["bytes"], "sha256": o["sha256"], "part": pid})
    total = sum(o["bytes"] for o in objects)
    Path(local).mkdir(parents=True, exist_ok=True)
    free = free_bytes if free_bytes is not None else shutil.disk_usage(local).free
    already = sum(o["bytes"] for o in objects if _have(local, o))   # verified objects of an earlier try are already there
    need = int((total - already) * margin)
    out = {"parts": len(parts), "object_count": len(objects), "bytes": total, "bytes_already_here": already, "scratch_needed": need, "scratch_free": free, "fits": need <= free}
    if need > free:
        raise FinishRefused(f"this pack's winning objects need {need / 1e9:.1f} GB more scratch (incl. margin); {free / 1e9:.1f} GB is free in {local}. Provision the finish disk or run the finish on a node that has it; nothing was fetched")
    for pid, m in markers.items():
        _put(Path(local) / "done" / f"{pid}.json", json.dumps(m, sort_keys=True).encode())
    _put(Path(local) / "winning_plan.json", json.dumps({"objects": objects, **{k: v for k, v in out.items() if k != 'fits'}}, indent=1).encode())
    return out


def _put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _receipt_path(local, key):
    return Path(local) / ".fetched" / (hashlib.sha256(key.encode()).hexdigest() + ".json")


def _have(local, o):
    f, r = Path(local) / o["key"], _receipt_path(local, o["key"])
    try:
        rec = json.loads(r.read_text())
        return f.is_file() and f.stat().st_size == o["bytes"] and rec == {"key": o["key"], "bytes": o["bytes"], "sha256": o["sha256"]}
    except (OSError, ValueError):
        return False


def _stream(store, key):
    """Yield the object's bytes in blocks: boto3 for S3, a file read for a local store."""
    if hasattr(store, "s3"):
        body = store.s3.get_object(Bucket=store.bucket, Key=store._k(key))["Body"]
        for block in iter(lambda: body.read(1 << 20), b""):
            yield block
    else:
        with open(store._p(key), "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                yield block


def fetch_one(store, local, o):
    if _have(local, o):
        return o["key"], "reused"
    dest = Path(local) / o["key"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    h, n = hashlib.sha256(), 0
    try:
        with open(tmp, "wb") as f:
            for block in _stream(store, o["key"]):
                h.update(block)
                n += len(block)
                f.write(block)
            f.flush()
            os.fsync(f.fileno())
    except Exception as e:  # noqa: BLE001
        tmp.unlink(missing_ok=True)
        return o["key"], f"error: {type(e).__name__}: {str(e)[:120]}"
    if n != o["bytes"] or h.hexdigest() != o["sha256"]:
        tmp.unlink(missing_ok=True)
        return o["key"], f"mismatch: {n} bytes, sha256 {h.hexdigest()[:12]}; the marker has {o['bytes']} bytes, {o['sha256'][:12]}"
    os.replace(tmp, dest)
    _put(_receipt_path(local, o["key"]), json.dumps({"key": o["key"], "bytes": o["bytes"], "sha256": o["sha256"]}).encode())
    return o["key"], "fetched"


def fetch(store, local, workers=8):
    objects = json.loads((Path(local) / "winning_plan.json").read_text())["objects"]
    with ThreadPoolExecutor(workers) as ex:
        results = list(ex.map(lambda o: fetch_one(store, local, o), objects))
    counts = {}
    for _, r in results:
        counts[r.split(":")[0]] = counts.get(r.split(":")[0], 0) + 1
    bad = [(k, r) for k, r in results if r.split(":")[0] in ("error", "mismatch")]
    return counts, bad


def check_receipt(path, rehearsal=False):
    r = json.loads(Path(path).read_text(encoding="utf-8"))
    if r.get("status") != "complete":
        return False, f"status {r.get('status')!r}: {r.get('reason', '')}"
    if r.get("completion") == "s3_verified":
        return True, "s3_verified"
    if rehearsal and r.get("completion") == "local_only":
        return True, "local_only (REHEARSAL: not a production handover)"
    return False, f"completion {r.get('completion')!r}: only s3_verified is a production handover"


def summary(manifest, region, cls, results, out):
    """The finish result of ONE store (region and class): every manifest pack of that store must have an OK result with s3_verified (production) or a rehearsal completion."""
    import run_manifest as rm
    m = rm.load(manifest) if isinstance(manifest, (str, Path)) else manifest
    want = sorted(p for p, v in m["packs"].items() if v["region"] == region and v["class"] == cls)
    got = {}
    for line in Path(results).read_text().splitlines() if Path(results).exists() else []:
        pack, status, completion, rsha = (line.split("\t") + ["", "", ""])[:4]
        got[pack] = {"status": status, "completion": completion, "receipt_sha256": rsha}
    packs = {p: got.get(p, {"status": "MISSING", "completion": None, "receipt_sha256": None}) for p in want}
    extra = sorted(set(got) - set(want))
    ok = all(v["status"] == "OK" for v in packs.values()) and not extra
    res = {"manifest_digest": m["digest"], "run_id": m["run_id"], "region": region, "class": cls, "packs": packs, "unexpected": extra, "ok": ok}
    _put(Path(out), json.dumps(res, indent=1, sort_keys=True).encode())
    return res


def release(manifest, results, out, production=True):
    """The aggregate release receipt: every pack of the manifest, in every region and class, accepted exactly once with a remote-verified receipt."""
    import run_manifest as rm
    m = rm.load(manifest)
    seen, problems = {}, []
    for f in results:
        r = json.loads(Path(f).read_text())
        if r.get("manifest_digest") != m["digest"]:
            problems.append(f"{f}: made for another manifest")
            continue
        for p, v in r["packs"].items():
            if p in seen:
                problems.append(f"{p}: accepted twice")
            seen[p] = v
            if v["status"] != "OK" or (production and v["completion"] != "s3_verified"):
                problems.append(f"{p}: status {v['status']}, completion {v['completion']}")
    for p in sorted(set(m["packs"]) - set(seen)):
        problems.append(f"{p}: required by the manifest, in no finish result")
    res = {"manifest_digest": m["digest"], "run_id": m["run_id"], "production": production, "packs": len(m["packs"]), "accepted": len(seen), "problems": problems, "complete": not problems,
           "excluded": m.get("excluded", {}), "pack_receipts": {p: v.get("receipt_sha256") for p, v in sorted(seen.items())}}
    _put(Path(out), json.dumps(res, indent=1, sort_keys=True).encode())
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sm = sub.add_parser("summary")
    sm.add_argument("--manifest", required=True)
    sm.add_argument("--region", required=True)
    sm.add_argument("--class", dest="cls", required=True)
    sm.add_argument("--results", required=True)
    sm.add_argument("--out", required=True)
    rl = sub.add_parser("release")
    rl.add_argument("--manifest", required=True)
    rl.add_argument("--result", action="append", required=True)
    rl.add_argument("--out", required=True)
    rl.add_argument("--rehearsal", action="store_true")
    p = sub.add_parser("plan")
    p.add_argument("--store", required=True)
    p.add_argument("--queue", required=True)
    p.add_argument("--local", required=True)
    p.add_argument("--margin", type=float, default=1.1)
    p.add_argument("--free-bytes", type=int)
    f = sub.add_parser("fetch")
    f.add_argument("--store", required=True)
    f.add_argument("--local", required=True)
    f.add_argument("--workers", type=int, default=8)
    r = sub.add_parser("receipt")
    r.add_argument("--file", required=True)
    r.add_argument("--rehearsal", action="store_true")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "plan":
            out = plan(stream_v1.open_store(a.store), stream_v1.read_queue(a.queue), a.local, a.margin, a.free_bytes)
            print(json.dumps(out))
            return 0
        if a.cmd == "fetch":
            counts, bad = fetch(stream_v1.open_store(a.store), a.local, a.workers)
            print(json.dumps(counts))
            for k, why in bad[:20]:
                print("PROBLEM", k, why)
            return 1 if bad else 0
        if a.cmd == "summary":
            res = summary(a.manifest, a.region, a.cls, a.results, a.out)
            bad = [p for p, v in res["packs"].items() if v["status"] != "OK"]
            print(f"FINISH_SUMMARY region {a.region} class {a.cls}: ok {len(res['packs']) - len(bad)} not ok {len(bad)}" + (f" ({', '.join(bad[:10])})" if bad else ""))
            return 0 if res["ok"] else 1
        if a.cmd == "release":
            res = release(a.manifest, a.result, a.out, production=not a.rehearsal)
            print("RELEASE_" + ("COMPLETE" if res["complete"] else "INCOMPLETE"), f"accepted {res['accepted']} of {res['packs']}", *res["problems"][:5])
            return 0 if res["complete"] else 1
        ok, why = check_receipt(a.file, a.rehearsal)
        print(("FINISH_RECEIPT_OK " if ok else "FINISH_RECEIPT_REFUSED ") + why)
        return 0 if ok else 1
    except (FinishRefused, stream_v1.QueueRefused, OSError, ValueError, KeyError) as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
