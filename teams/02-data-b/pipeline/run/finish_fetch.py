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
import re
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


def plan(store, queue, local, margin=1.1, free_bytes=None, store_uri=None, region=None, cls=None):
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
    _put(Path(local) / "winning_plan.json", json.dumps({"objects": objects, "store": store_uri, "region": region, "class": cls, **{k: v for k, v in out.items() if k != 'fits'}}, indent=1).encode())
    return out


def _put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _receipt_path(local, key):
    return Path(local) / ".fetched" / (hashlib.sha256(key.encode()).hexdigest() + ".json")


def _sha256_file(f):
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def _have(local, o):
    """A cached object is reused only if its bytes still hash to the marker's sha256: the receipt and the size are claims, not evidence (a same-length edit passed both). A cached object
    that fails is removed with its receipt, so it is fetched again."""
    f, r = Path(local) / o["key"], _receipt_path(local, o["key"])
    try:
        rec = json.loads(r.read_text())
        if f.is_file() and f.stat().st_size == o["bytes"] and rec == {"key": o["key"], "bytes": o["bytes"], "sha256": o["sha256"]}:
            if _sha256_file(f) == o["sha256"]:
                return True
    except (OSError, ValueError):
        pass
    if f.exists() or r.exists():
        f.unlink(missing_ok=True)
        r.unlink(missing_ok=True)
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


HEX64 = re.compile(r"[0-9a-f]{64}")
ACCEPT_SCHEMA = "era-pack-accepted/1"


def _sha(path):
    return _sha256_file(path)


def accept(manifest, pack, queue, receipts, local, store_uri, region, cls, production=True):
    """Write the acceptance record of ONE finished pack, after its finish receipt passed and BEFORE its local copy is deleted. It binds the pack to this run's manifest, queue, store, finish
    receipt and the winning objects, and it keeps the committed catalog (d3_catalog.json: the winning objects with their store URI, region and class) so D3 can later re-open the
    winners from the permanent store when the scratch is gone. ACCEPTED.json is written LAST."""
    import run_manifest as rm
    m = rm.load(manifest) if isinstance(manifest, (str, Path)) else manifest
    v = m["packs"].get(pack)
    if v is None or v["region"] != region or v["class"] != cls:
        raise FinishRefused(f"{pack}: not a pack of {region}/{cls} in this manifest")
    if _sha(queue) != v["queue_sha256"]:
        raise FinishRefused(f"{pack}: the queue is not the manifest's queue")
    rpath = Path(receipts) / "finish" / "finish_receipt.json"
    ok, why = check_receipt(rpath, rehearsal=not production)
    if not ok:
        raise FinishRefused(f"{pack}: the finish receipt is refused: {why}")
    rec = json.loads(rpath.read_text(encoding="utf-8"))
    wp = Path(local) / "winning_plan.json"
    plan_doc = json.loads(wp.read_text(encoding="utf-8"))
    if plan_doc.get("store") != store_uri:
        raise FinishRefused(f"{pack}: the winning plan was made for store {plan_doc.get('store')!r}, not {store_uri!r}")
    if {o["part"] for o in plan_doc["objects"]} != set(v["part_ids"]):
        raise FinishRefused(f"{pack}: the winning objects do not cover exactly the manifest's parts")
    cat = Path(receipts) / "d3_catalog.json"
    _put(cat, json.dumps(plan_doc, indent=1, sort_keys=True).encode())
    doc = {"schema": ACCEPT_SCHEMA, "manifest_digest": m["digest"], "run_id": m["run_id"], "pack": pack, "region": region, "class": cls, "store": store_uri,
           "queue_sha256": v["queue_sha256"], "admission_digest": v["admission_digest"], "completion": rec.get("completion"), "finish_receipt_sha256": _sha(rpath),
           "finish_config_sha256": rec.get("config_sha256"), "code_sha256": rec.get("code_sha256"), "parts": len(v["part_ids"]),
           "objects": len(plan_doc["objects"]), "object_bytes": sum(o["bytes"] for o in plan_doc["objects"]), "winning_plan_sha256": _sha(wp), "d3_catalog": cat.name,
           "d3_catalog_sha256": _sha(cat)}
    _put(Path(receipts) / "ACCEPTED.json", json.dumps(doc, indent=1, sort_keys=True).encode())
    return doc


def check_accepted(path, m, pack, production=True):
    """Problems of one pack's acceptance record against the manifest: the file, its fields, the finish receipt and the catalog it names must all still be what it says."""
    p = Path(path)
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return [f"{pack}: no readable ACCEPTED.json at {p}"]
    v = m["packs"].get(pack)
    out = []
    if d.get("schema") != ACCEPT_SCHEMA or d.get("pack") != pack or v is None:
        return [f"{pack}: ACCEPTED.json is not this pack's acceptance record"]
    for k, want in (("manifest_digest", m["digest"]), ("run_id", m["run_id"]), ("region", v["region"]), ("class", v["class"]), ("queue_sha256", v["queue_sha256"]),
                    ("admission_digest", v["admission_digest"]), ("parts", v["parts"])):
        if d.get(k) != want:
            out.append(f"{pack}: {k} is {d.get(k)!r}, the manifest has {want!r}")
    if production and d.get("completion") != "s3_verified":
        out.append(f"{pack}: completion {d.get('completion')!r} is not s3_verified")
    store = d.get("store") or ""
    if not store.endswith("/corpus/" + ("private" if v["class"] == "tsai-only" else "shared")) or ("/" + m["run_id"] + "/") not in store:
        out.append(f"{pack}: store {store!r} is not this run's {v['class']} store")
    for f, key in (("finish/finish_receipt.json", "finish_receipt_sha256"), (d.get("d3_catalog", ""), "d3_catalog_sha256")):
        q = p.parent / f
        if not (HEX64.fullmatch(str(d.get(key) or "")) and q.is_file() and _sha(q) == d[key]):
            out.append(f"{pack}: {f or key} is missing or is not the file the acceptance record hashed")
    return out


def summary(manifest, region, cls, results, out, receipts=None, production=True):
    """The finish result of ONE store (region and class). A pack is OK only if it has an acceptance record whose hash is the recorded one and whose content matches the manifest. With `receipts`
    (the folder holding <pack>/ACCEPTED.json) the records are re-read and checked here; without it a pack cannot be OK."""
    import run_manifest as rm
    m = rm.load(manifest) if isinstance(manifest, (str, Path)) else manifest
    want = sorted(p for p, v in m["packs"].items() if v["region"] == region and v["class"] == cls)
    got = {}
    for line in Path(results).read_text().splitlines() if Path(results).exists() else []:
        pack, status, completion, rsha = (line.split("\t") + ["", "", ""])[:4]
        got[pack] = {"status": status, "completion": completion, "receipt_sha256": rsha}
    packs, problems = {}, []
    for p in want:
        v = got.get(p, {"status": "MISSING", "completion": None, "receipt_sha256": None})
        if v["status"] == "OK":
            bad = []
            if not HEX64.fullmatch(v["receipt_sha256"] or ""):
                bad.append(f"{p}: no receipt hash")
            elif receipts is None:
                bad.append(f"{p}: the acceptance record cannot be checked without --receipts")
            else:
                ap = Path(receipts) / p / "ACCEPTED.json"
                if not ap.is_file() or _sha(ap) != v["receipt_sha256"]:
                    bad.append(f"{p}: ACCEPTED.json is not the file the result recorded")
                else:
                    bad += check_accepted(ap, m, p, production)
            if bad:
                v = dict(v, status="REJECTED", reasons=bad)
                problems += bad
        packs[p] = v
    extra = sorted(set(got) - set(want))
    ok = all(v["status"] == "OK" for v in packs.values()) and not extra
    res = {"manifest_digest": m["digest"], "run_id": m["run_id"], "region": region, "class": cls, "packs": packs, "unexpected": extra, "problems": problems, "production": production,
           "receipts": str(receipts) if receipts is not None else None, "ok": ok}
    _put(Path(out), json.dumps(res, indent=1, sort_keys=True).encode())
    return res


def release(manifest, results, out, production=True, d3=None, d3_root=None, post=None, scope="all"):
    """The release receipt. Pretraining: the pack ids of the manifest equal the accepted pack ids (no extras, no repeats), every store result is ok and made for this manifest, and every pack's
    acceptance record is re-read and checked. scope=all (the default) ALSO needs the selected D3 (a verified selection manifest) and the post-training receipt, and joins everything into one
    root digest: a store result alone cannot certify all stages."""
    import hashlib as _h
    import run_manifest as rm
    m = rm.load(manifest)
    seen, problems = {}, []
    for f in results:
        r = json.loads(Path(f).read_text())
        if r.get("manifest_digest") != m["digest"] or r.get("run_id") != m["run_id"]:
            problems.append(f"{f}: made for another manifest or run")
            continue
        if r.get("ok") is not True or r.get("problems"):
            problems.append(f"{f}: the store result is not ok ({(r.get('problems') or ['ok is not true'])[0]})")
        if production and not r.get("production"):
            problems.append(f"{f}: a rehearsal result in a production release")
        for p, v in r["packs"].items():
            if p in seen:
                problems.append(f"{p}: accepted twice")
            seen[p] = v
            mp = m["packs"].get(p)
            if mp is None:
                problems.append(f"{p}: not a pack of this manifest")
            elif (mp["region"], mp["class"]) != (r.get("region"), r.get("class")):
                problems.append(f"{p}: accepted by the {r.get('region')}/{r.get('class')} store, the manifest puts it in {mp['region']}/{mp['class']}")
            if v["status"] != "OK" or (production and v["completion"] != "s3_verified") or not HEX64.fullmatch(v.get("receipt_sha256") or ""):
                problems.append(f"{p}: status {v['status']}, completion {v['completion']}, receipt {str(v.get('receipt_sha256'))[:12]}")
            elif r.get("receipts"):
                problems += check_accepted(Path(r["receipts"]) / p / "ACCEPTED.json", m, p, production)
    expected = set(m["packs"])
    for p in sorted(expected - set(seen)):
        problems.append(f"{p}: required by the manifest, in no finish result")
    for p in sorted(set(seen) - expected):
        problems.append(f"{p}: accepted but not in the manifest")
    parts = {"pretraining": _h.sha256(json.dumps({p: v.get("receipt_sha256") for p, v in sorted(seen.items())}, sort_keys=True).encode()).hexdigest()}
    if scope == "all":
        if not d3:
            problems.append("D3: no verified selection given: a global release needs the D3 stage")
        else:
            try:
                import d3_select
                dm = d3_select.verify(d3, d3_root, fetch=d3_root is None) if d3_root else d3_select.verify(d3, ".", fetch=True)
                parts["d3"] = dm["digest"]
            except SystemExit as e:
                problems.append(f"D3: {e}")
        if not post:
            problems.append("post-training: no post-training receipt given: a global release needs every selected post stage")
        else:
            pr = json.loads(Path(post).read_text())
            if pr.get("schema") != "era-post-receipt/1" or pr.get("complete") is not True or not HEX64.fullmatch(pr.get("digest") or ""):
                problems.append("post-training: the receipt is not a complete era-post-receipt/1")
            else:
                parts["post"] = pr["digest"]
    res = {"manifest_digest": m["digest"], "run_id": m["run_id"], "production": production, "scope": scope, "packs": len(m["packs"]), "accepted": len(seen), "problems": problems,
           "complete": not problems, "excluded": m.get("excluded", {}), "pack_receipts": {p: v.get("receipt_sha256") for p, v in sorted(seen.items())}, "stage_roots": parts}
    res["root"] = _h.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest() if not problems else None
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
    sm.add_argument("--receipts")
    sm.add_argument("--rehearsal", action="store_true")
    rl = sub.add_parser("release")
    rl.add_argument("--manifest", required=True)
    rl.add_argument("--result", action="append", required=True)
    rl.add_argument("--out", required=True)
    rl.add_argument("--rehearsal", action="store_true")
    rl.add_argument("--scope", choices=["all", "pretraining"], default="all")
    rl.add_argument("--d3", help="the D3 selection folder (selection.manifest.json)")
    rl.add_argument("--d3-root", help="local root of the selection's shards; without it the shards are re-opened from their permanent stores")
    rl.add_argument("--post", help="POST_RECEIPT.json from post_training_run.sh")
    ac = sub.add_parser("accept")
    for k in ("manifest", "pack", "queue", "receipts", "local", "store", "region", "class"):
        ac.add_argument("--" + k, required=True, dest="cls" if k == "class" else k)
    ac.add_argument("--rehearsal", action="store_true")
    p = sub.add_parser("plan")
    p.add_argument("--store", required=True)
    p.add_argument("--queue", required=True)
    p.add_argument("--local", required=True)
    p.add_argument("--margin", type=float, default=1.1)
    p.add_argument("--free-bytes", type=int)
    p.add_argument("--region")
    p.add_argument("--class", dest="cls")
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
            out = plan(stream_v1.open_store(a.store), stream_v1.read_queue(a.queue), a.local, a.margin, a.free_bytes, a.store, a.region, a.cls)
            print(json.dumps(out))
            return 0
        if a.cmd == "accept":
            d = accept(a.manifest, a.pack, a.queue, a.receipts, a.local, a.store, a.region, a.cls, production=not a.rehearsal)
            print("PACK_ACCEPTED", d["pack"], d["completion"], d["objects"], "objects")
            return 0
        if a.cmd == "fetch":
            counts, bad = fetch(stream_v1.open_store(a.store), a.local, a.workers)
            print(json.dumps(counts))
            for k, why in bad[:20]:
                print("PROBLEM", k, why)
            return 1 if bad else 0
        if a.cmd == "summary":
            res = summary(a.manifest, a.region, a.cls, a.results, a.out, a.receipts, production=not a.rehearsal)
            bad = [p for p, v in res["packs"].items() if v["status"] != "OK"]
            print(f"FINISH_SUMMARY region {a.region} class {a.cls}: ok {len(res['packs']) - len(bad)} not ok {len(bad)}" + (f" ({', '.join(bad[:10])})" if bad else ""))
            return 0 if res["ok"] else 1
        if a.cmd == "release":
            res = release(a.manifest, a.result, a.out, production=not a.rehearsal, d3=a.d3, d3_root=a.d3_root, post=a.post, scope=a.scope)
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
