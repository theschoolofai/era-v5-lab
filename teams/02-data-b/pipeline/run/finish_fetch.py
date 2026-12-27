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
import time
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


def _epoch(v):
    """A commit time as epoch seconds: a number as is, or the worker's UTC text 'YYYY-MM-DDTHH:MM:SSZ' (what stream_v1.now() writes). Anything else is None (unknown)."""
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        import calendar
        import time as _t
        try:
            return float(calendar.timegm(_t.strptime(v, "%Y-%m-%dT%H:%M:%SZ")))
        except ValueError:
            return None
    return None


def _server_times(store):
    """{part id: the store's LastModified of its done marker}, or None when the store cannot say (an old stub)."""
    fn = getattr(store, "modified_map", None)
    return {n[:-5]: t for n, t in fn("done/").items() if n.endswith(".json")} if fn else None


def load_fences(store):
    """{slot: document} from the class store's `_fleet/fence/` folder, as the controller wrote it. An empty folder is a run without a controller (no fencing). An unreadable or malformed record is refused: the
    finisher must not guess."""
    out = {}
    for n in store.names("_fleet/fence/"):
        if not n.endswith(".json"):
            continue
        try:
            d = store.get_json(f"_fleet/fence/{n.rsplit('/', 1)[-1]}")
        except Exception as e:  # noqa: BLE001
            raise FinishRefused(f"the fence record {n} cannot be read ({type(e).__name__}): the superseded-winner check cannot run")
        if not isinstance(d, dict) or not isinstance(d.get("attempt"), str) or not isinstance(d.get("history", []), list):
            raise FinishRefused(f"the fence record {n} is malformed")
        out[n.rsplit("/", 1)[-1][:-5]] = d
    return out


SKEW_S = 10.0     # controller clock vs the store's clock: a winner stored this close BEFORE a fence is ambiguous and is refused (its part is requeued)


def check_fenced_winners(markers, fences, expected_slots=None, server_times=None):
    """Post-hoc fencing. `fences` is {slot: {"attempt": current, "history": [{"attempt", "fenced_at"}...]}} as the controller wrote it. A winner whose `attempt_token` belongs to an attempt that was
    fenced is refused when it was committed at or after the fence second (a same-second commit is ambiguous and fails closed), or when its commit time cannot be read. A winner committed strictly
    before the fence stays valid (validated work is preserved). A marker with no attempt token (a run without a controller) is not judged."""
    fenced_at = {}
    for f in (fences or {}).values():
        for h in f.get("history") or []:
            if not isinstance(h, dict) or not isinstance(h.get("attempt"), str) or not h["attempt"]:
                raise FinishRefused(f"the fence history entry {h!r} names no attempt")
            t = _epoch(h.get("fenced_at"))
            if t is None:
                raise FinishRefused(f"the fence history entry {h!r} has no readable time")
            fenced_at[h["attempt"]] = min(t, fenced_at.get(h["attempt"], t))      # an attempt fenced twice counts from the EARLIER time
    out = []
    managed = expected_slots is not None
    if managed:
        extra = set(fences or {}) - set(expected_slots)
        if extra:
            return [f"unexpected slot records {sorted(extra)}: refused"]
        missing = sorted(set(expected_slots) - set(fences or {}))
        if missing or not expected_slots:
            raise FinishRefused(f"managed finalization: the fence record of {len(missing)} expected slot(s) is missing (first: {missing[:3]}): no completion can be certified")
    if managed:
        owner = {}
        for name, f in (fences or {}).items():
            if f.get("slot") not in (None, name):
                raise FinishRefused(f"the fence record {name} says it belongs to slot {f.get('slot')!r}: refused")
            hist = [h.get("attempt") for h in f.get("history") or []]
            if hist and any(t == f["attempt"] for t in hist):
                raise FinishRefused(f"the fence record {name} lists its own current attempt as superseded: refused")
            for tok in [f["attempt"], *hist]:
                if owner.setdefault(tok, name) != name:
                    raise FinishRefused(f"attempt {tok!r} is claimed by two slots ({owner[tok]}, {name}): refused")
    known = set(fenced_at) | {f["attempt"] for f in (fences or {}).values()} if managed else set()
    for pid, m in markers.items():
        tok = m.get("attempt_token")
        if managed and (tok is None or tok not in known):
            out.append(f"{pid}: its winner names attempt {tok!r}, which no fence record knows (managed run): refused")
            continue
        if tok not in fenced_at:
            continue
        at = (server_times or {}).get(pid)                       # the STORE's own LastModified of the done marker: one clock for every writer
        if at is None and managed:
            out.append(f"{pid}: attempt {tok} was fenced and the store gave no modification time for its winner (managed run): refused")
            continue
        if at is None:
            at = _epoch(m.get("at"))                             # controller-free fixtures only: the worker's own text time
        if at is None:
            out.append(f"{pid}: attempt {tok} was fenced and its winner has no readable commit time")
        elif at >= (fenced_at[tok] - SKEW_S if server_times else int(fenced_at[tok])):
            out.append(f"{pid}: its winner was committed at {at:.0f} by attempt {tok}, which was fenced at {fenced_at[tok]:.0f}")
    return out


def requeue_stale(store, queue, evidence, fences=None, expected_slots=None, apply=False):
    """Requeue the parts whose winner a fenced attempt committed (or whose order is ambiguous). For each: the exact marker (body, ETag, store time) is copied with the reason and the written
    evidence to `quarantine/done/<part>.<store time>.json`, the copy is read back, and only then is `done/<part>.json` deleted, CONDITIONALLY on the ETag that was read: if the object changed
    (a current worker published, or another repair ran) nothing is removed and the part is reported as changed. One repair at a time: a lock object is created before any write. Dry run unless
    `apply`. The directory is listed ONCE. Returns {part: reason}; skipped ones are reported with a `changed during repair` reason."""
    if len(str(evidence).strip()) < 20:
        raise FinishRefused("requeueing needs written evidence (at least 20 characters)")
    times = _server_times(store) or {}
    listed = set(store.names("done/"))
    markers, etags = {}, {}
    for p in queue:
        pid = p["part"]
        if f"{pid}.json" in listed:
            markers[pid], etags[pid] = store.get_json_etag(f"done/{pid}.json")
    markers = {k: v for k, v in markers.items() if v is not None}
    fences = fences if fences is not None else load_fences(store)
    raw = check_fenced_winners(markers, fences, expected_slots, times or None)
    if any(m.startswith("unexpected slot records") for m in raw):      # Data B review: a requeue over a fence folder with a foreign slot must not report "nothing stale"
        raise FinishRefused(next(m for m in raw if m.startswith("unexpected slot records")))
    flagged = {m.split(":", 1)[0]: m for m in raw}
    flagged = {pid: why for pid, why in flagged.items() if pid in markers}
    if not apply:
        return flagged
    lock = "quarantine/_repair.lock.json"
    if not store.put_json_if_absent(lock, {"evidence": str(evidence), "at": time.time(), "pid": os.getpid()}):
        raise FinishRefused("another repair holds quarantine/_repair.lock.json: repairs are exclusive (delete the lock only after checking that no repair is running)")
    out = {}
    try:
        for pid, why in flagged.items():
            qkey = f"quarantine/done/{pid}.{int(times.get(pid, 0))}.json"
            store.put_json(qkey, {"marker": markers[pid], "etag": etags[pid], "reason": why, "evidence": str(evidence), "store_time": times.get(pid)})
            if store.get_json(qkey)["marker"] != markers[pid]:
                raise FinishRefused(f"{pid}: the quarantine copy does not read back: the done marker is kept")
            if store.delete_if_etag(f"done/{pid}.json", etags[pid]):
                out[pid] = why
            else:
                out[pid] = "changed during repair: NOT removed (the object is not the version that was quarantined); restart the classification"
    finally:
        store.delete(lock)
    return out


def plan(store, queue, local, margin=1.1, free_bytes=None, store_uri=None, region=None, cls=None, fences=None, expected_slots=None):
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
    stale = check_fenced_winners(markers, fences if fences is not None else load_fences(store), expected_slots, _server_times(store))
    if stale:
        raise FinishRefused(f"{len(stale)} winner(s) were committed by a fenced attempt after its fence (first: {stale[0]}); they must be redone by the current attempt, nothing was fetched")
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


def finish_identities(m, receipts):
    """The identities this pack's finish ACTUALLY used (finish_pack.sh writes expect_pins.json and finish.json into the receipts folder) against the run manifest: the code commit, the dictionary,
    the encoder and the byte table. Returns (record, problems). Data A review: a valid-looking receipt made under changed pins is refused."""
    ids, out, rec = m["identities"], [], {}
    try:
        pins = json.loads((Path(receipts) / "expect_pins.json").read_text(encoding="utf-8"))
        cfg = json.loads((Path(receipts) / "finish.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}, ["the finish identities (expect_pins.json, finish.json) are missing or unreadable"]
    got = {"script_commit": pins.get("script_commit"), "dictionary_sha256": pins.get("dictionary_sha256"), "encoder_sha256": pins.get("encoder_sha256"),
           "byte_table_sha256": (cfg.get("shards") or {}).get("byte_table_sha256")}
    want = {"script_commit": m["code_commit"], "dictionary_sha256": ids.get("dictionary_sha256"), "encoder_sha256": ids.get("encoder_sha256"), "byte_table_sha256": ids.get("byte_table_sha256")}
    for k in want:
        rec[k] = got[k]
        if got[k] != want[k]:
            out.append(f"finish identity {k} is {got[k]!r}, the manifest has {want[k]!r}")
    return rec, out


def _part_oversized(pack, local, objs, pid):
    """(oversized_rows, claims_read, has_count) for ONE part `pid`. Reads from its fetched winning part manifest(s) (`clean.claim`,
    #2367) on the real path, from a fetched `claim.json` object in fixtures, or from `local/done/<pid>.json` (written by `plan()`).
    Fails closed (`FinishRefused`) when any candidate file cannot be read as JSON, gives a malformed `oversized_rows`, or when
    multiple manifests of `pid` disagree on whether `oversized_rows` is recorded."""
    base = Path(local)
    pm_total, pm_seen, pm_without = 0, 0, 0
    claim_total, claim_seen, claim_without = 0, 0, 0
    for o in objs:
        key = o["key"]
        if not key.endswith(".json") or key.endswith((".quality_report.json", "/cleaning_pipeline.json", "/shards_summary.json")):
            continue
        p = base / key
        if not p.is_file():
            continue
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            raise FinishRefused(f"{pack}: {key} cannot be read as JSON ({type(e).__name__})") from None
        if not isinstance(d, dict):
            continue
        if d.get("schema") == "part-provenance-v1":
            claim = (d.get("clean") or {}).get("claim")
            if isinstance(claim, dict) and "oversized_rows" in claim:
                n = claim["oversized_rows"]
                if not (type(n) is int and n >= 0):
                    raise FinishRefused(f"{pack}: {key} has malformed oversized_rows {n!r}")
                pm_total += n
                pm_seen += 1
            else:
                pm_without += 1
        elif key.endswith("/claim.json"):
            if "oversized_rows" in d:
                n = d["oversized_rows"]
                if not (type(n) is int and n >= 0):
                    raise FinishRefused(f"{pack}: {key} has malformed oversized_rows {n!r}")
                claim_total += n
                claim_seen += 1
            else:
                claim_without += 1
    if pm_seen and pm_without:
        raise FinishRefused(f"{pack}: {pid} has part manifests that disagree on oversized_rows")
    if pm_seen:
        return pm_total, pm_seen, True
    if claim_seen and claim_without:
        raise FinishRefused(f"{pack}: {pid} has claim.json objects that disagree on oversized_rows")
    if claim_seen:
        return claim_total, claim_seen, True
    done_path = base / "done" / f"{pid}.json"
    if done_path.is_file():
        try:
            d = json.loads(done_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            raise FinishRefused(f"{pack}: done/{pid}.json cannot be read as JSON ({type(e).__name__})") from None
        if isinstance(d, dict) and "oversized_rows" in d:
            n = d["oversized_rows"]
            if not (type(n) is int and n >= 0):
                raise FinishRefused(f"{pack}: done/{pid}.json has malformed oversized_rows {n!r}")
            return n, 1, True
    return 0, 0, False


def accept(manifest, pack, queue, receipts, local, store_uri, region, cls, production=True):
    """Write the acceptance record of ONE finished pack, after its finish receipt passed and BEFORE its local copy is deleted. It binds the pack to this run's manifest, queue, store, finish
    receipt and the winning objects, and it keeps the committed catalog (d3_catalog.json: the winning objects with their store URI, region and class) so D3 can later re-open the
    winners from the permanent store when the scratch is gone. `oversized_rows` sums the skipped over-long rows recorded across the pack's parts (`null` when no part records the key), and
    `claims_read` counts the claim records read for those counts (from each part's `part-provenance-v1` `clean.claim`, a `claim.json` object, or `local/done/<part>.json` written by `plan()`);
    a malformed count or parts that disagree on whether the key is present raise `FinishRefused`. ACCEPTED.json is written LAST."""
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
    fin_rec = {}
    if production:
        fin_rec, fin_bad = finish_identities(m, receipts)
        if fin_bad:
            raise FinishRefused(f"{pack}: " + "; ".join(fin_bad))
        if _sha(Path(receipts) / "finish.json") != rec.get("config_sha256"):
            raise FinishRefused(f"{pack}: finish.json is not the config the finish receipt hashed (config_sha256): a receipt made under another config is refused")
    by_part = {}
    for o in plan_doc["objects"]:
        by_part.setdefault(o["part"], []).append(o)
    over, seen_claims, parts_with_count = 0, 0, 0
    for pid in v["part_ids"]:
        p_over, p_seen, p_has = _part_oversized(pack, local, by_part.get(pid, ()), pid)
        over += p_over
        seen_claims += p_seen
        parts_with_count += int(p_has)
    if 0 < parts_with_count < len(v["part_ids"]):
        raise FinishRefused(f"{pack}: {parts_with_count} of {len(v['part_ids'])} parts record oversized_rows; all parts of a pack must agree")
    cat = Path(receipts) / "d3_catalog.json"
    _put(cat, json.dumps(plan_doc, indent=1, sort_keys=True).encode())
    doc = {"schema": ACCEPT_SCHEMA, "manifest_digest": m["digest"], "run_id": m["run_id"], "pack": pack, "region": region, "class": cls, "store": store_uri,
           "queue_sha256": v["queue_sha256"], "admission_digest": v["admission_digest"], "completion": rec.get("completion"), "finish_receipt_sha256": _sha(rpath),
           "finish_config_sha256": rec.get("config_sha256"), "code_sha256": rec.get("code_sha256"), "parts": len(v["part_ids"]),
           "objects": len(plan_doc["objects"]), "object_bytes": sum(o["bytes"] for o in plan_doc["objects"]), "winning_plan_sha256": _sha(wp), "d3_catalog": cat.name,
           "d3_catalog_sha256": _sha(cat), "oversized_rows": over if seen_claims else None, "claims_read": seen_claims, "finish_identities": fin_rec}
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
    if production:
        fi = d.get("finish_identities")
        want = {"script_commit": m["code_commit"], "dictionary_sha256": m["identities"].get("dictionary_sha256"), "encoder_sha256": m["identities"].get("encoder_sha256"),
                "byte_table_sha256": m["identities"].get("byte_table_sha256")}
        if not isinstance(fi, dict) or any(fi.get(k) != v for k, v in want.items()):
            out.append(f"{pack}: the finish identities in the acceptance record are not the manifest's")
    if production:
        try:
            rc = json.loads((p.parent / "finish" / "finish_receipt.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            rc = {}
        fj = p.parent / "finish.json"
        if not fj.is_file() or _sha(fj) != rc.get("config_sha256") or d.get("finish_config_sha256") != rc.get("config_sha256"):
            out.append(f"{pack}: finish.json is not the config the finish receipt hashed")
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
    packs, problems, oversized, oversized_known = {}, [], 0, 0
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
                    n_over = (json.loads(ap.read_text(encoding="utf-8")) or {}).get("oversized_rows")
                    if isinstance(n_over, int) and not isinstance(n_over, bool):
                        oversized += n_over
                        oversized_known += 1
            if bad:
                v = dict(v, status="REJECTED", reasons=bad)
                problems += bad
        packs[p] = v
    extra = sorted(set(got) - set(want))
    ok = all(v["status"] == "OK" for v in packs.values()) and not extra
    res = {"manifest_digest": m["digest"], "run_id": m["run_id"], "region": region, "class": cls, "packs": packs, "unexpected": extra, "problems": problems, "production": production,
           "receipts": str(receipts) if receipts is not None else None, "ok": ok,
           "oversized_rows_total": oversized, "packs_with_oversized_counts": oversized_known}
    _put(Path(out), json.dumps(res, indent=1, sort_keys=True).encode())
    return res


def _plan_snapshot(path):
    """(sha256, sets) of the frozen post plan, both from ONE read of the file, so the digest the release compares is the digest of the bytes whose sets it checks: a plan replaced
    between two reads cannot pass with the old digest and the new sets. `sets` is a non-empty list of objects with a non-empty text id (no id twice) and a non-empty text stage, or None
    when the file is missing, unreadable or not such a plan (the digest is None only when the file could not be read at all)."""
    try:
        raw = Path(path).read_bytes()
    except OSError:
        return None, None
    digest = hashlib.sha256(raw).hexdigest()
    try:
        sets = json.loads(raw).get("sets")
    except (ValueError, RecursionError, AttributeError):
        return digest, None
    if not isinstance(sets, list) or not sets or not all(isinstance(x, dict) and isinstance(x.get("id"), str) and x["id"] and isinstance(x.get("stage"), str) and x["stage"] for x in sets):
        return digest, None
    if len({x["id"] for x in sets}) != len(sets):
        return digest, None
    return digest, sets


def _receipt_shape_problem(pr, production):
    """Why a receipt that claims to be complete is not shaped like one the writer (post_plan.py reconcile --receipt) makes, or None. The writer's complete receipt has `gaps` a list and empty,
    for every set a text status and stage, a non-empty object as evidence, a `publication` that is absent, null or an object and, in a production receipt, for every published set a `publication` object with a non-empty remote and `verified`
    exactly True; a truthy look-alike (the text 'false', the number 1, a list) is not a verification."""
    gaps = pr.get("gaps")
    if not isinstance(gaps, list) or gaps:
        return "its `gaps` is not an empty list"
    sets = pr.get("sets")
    if not isinstance(sets, dict) or not sets:
        return "it has no sets"
    for sid, v in sets.items():
        if not isinstance(v, dict):
            return f"set {sid!r} is not an object"
        if not isinstance(v.get("status"), str) or not isinstance(v.get("stage"), str) or not v["stage"]:
            return f"set {sid!r} has no text status and stage"
        if v["status"] == "COMPLETE" and not (isinstance(v.get("evidence"), dict) and v["evidence"]):
            return f"set {sid!r} is COMPLETE without evidence (a non-empty object)"
        if v.get("publication") is not None and not isinstance(v["publication"], dict):
            return f"set {sid!r} has a publication that is not an object (absent or null is allowed where publication is not required)"        # for every set, whatever its stage or mode
        if production and v["status"] == "COMPLETE" and v["stage"] != "d3":
            pub = v.get("publication")
            if not (isinstance(pub, dict) and pub.get("verified") is True and isinstance(pub.get("remote"), str) and pub["remote"]):
                return f"set {sid!r} has no publication with a remote and verified=true"
    return None


def release(manifest, results, out, production=True, d3=None, d3_root=None, post=None, scope="all", trusted_sha256=None, dictionary_sha256=None, post_plan=None, trusted_post_plan_sha256=None):
    """The release receipt. Pretraining: the pack ids of the manifest equal the accepted pack ids (no extras, no repeats), every store result is ok and made for this manifest, and every pack's
    acceptance record is re-read and checked. scope=all (the default) ALSO needs the selected D3 (a verified selection manifest) and the post-training receipt, and joins everything into one
    root digest: a store result alone cannot certify all stages."""
    import hashlib as _h
    import run_manifest as rm
    m = rm.load(manifest)
    seen, problems = {}, []
    if production and not (trusted_sha256 and HEX64.fullmatch(trusted_sha256)):
        problems.append("a production release needs the trusted sha256 of the manifest FILE (--trusted-sha256)")
    elif trusted_sha256 and _sha(manifest) != trusted_sha256:
        problems.append("the manifest file is not the trusted one")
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
            elif not r.get("receipts"):
                problems.append(f"{p}: the store result names no receipts location: its acceptance record cannot be re-read")
            else:
                ap = Path(r["receipts"]) / p / "ACCEPTED.json"
                if not ap.is_file() or _sha(ap) != v["receipt_sha256"]:
                    problems.append(f"{p}: ACCEPTED.json is not the file the result recorded")
                else:
                    problems += check_accepted(ap, m, p, production)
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
                if dm["selection"]["tokens"] <= 0 or dm["selection"]["rows"] <= 0:
                    problems.append("D3: the selection holds no tokens")
                if dm["params"].get("budget_tokens") in (None, 0):
                    problems.append("D3: the selection has no approved budget")
                run_dict = m["identities"].get("dictionary_sha256")      # the TRUSTED manifest's dictionary, not an optional command-line value
                if dictionary_sha256 and dictionary_sha256 != run_dict:
                    problems.append("D3: the dictionary given on the command line is not the run manifest's dictionary")
                if dm["params"].get("dictionary_sha256") != run_dict:
                    problems.append("D3: the selection was made with another dictionary than the run's")
                known = {}
                for f2 in results:
                    rr = json.loads(Path(f2).read_text())
                    for pk in rr.get("packs", {}):
                        cp = Path(rr.get("receipts") or ".") / pk / "d3_catalog.json"
                        if cp.is_file():
                            for o in json.loads(cp.read_text()).get("objects", []):
                                known[(o["key"], o["sha256"])] = pk
                for sh in dm["shards"]:
                    for kind in ("docs", "idx", "bin", "json"):
                        o = sh[kind]
                        if (o["key"], o["sha256"]) not in known:
                            problems.append(f"D3: shard member {o['key']} is in no accepted pack's catalog of this run")
                            break
                if (dm.get("shortfall") or {}).get("disposition") and not isinstance(dm["shortfall"]["disposition"], dict):
                    problems.append("D3: a shortfall needs a recorded decision (decision_id, reason, tokens), not free text")
                parts["d3"] = dm["digest"]
            except SystemExit as e:
                problems.append(f"D3: {e}")
        if not post:
            problems.append("post-training: no post-training receipt given: a global release needs every selected post stage")
        else:
            import importlib.util as _iu
            pp = Path(__file__).resolve().parents[3] / "10-post-training" / "sft" / "post_plan.py"
            sys.path.insert(0, str(pp.parent))
            spec = _iu.spec_from_file_location("post_plan", pp)
            pmod = _iu.module_from_spec(spec)
            spec.loader.exec_module(pmod)
            try:
                pr = json.loads(Path(post).read_text())
            except (OSError, ValueError, RecursionError):
                pr = {}
            pr = pr if isinstance(pr, dict) else {}                      # valid JSON that is not an object is not a receipt
            plan_digest, plan_sets = _plan_snapshot(post_plan) if post_plan else (None, None)       # ONE read of the plan: its digest and its sets are of the same bytes
            shape = _receipt_shape_problem(pr, production) if pr.get("complete") is True else None
            if pr.get("schema") != "era-post-receipt/1" or pr.get("complete") is not True or not (isinstance(pr.get("digest"), str) and HEX64.fullmatch(pr["digest"])) or shape:
                problems.append("post-training: the receipt is not a complete era-post-receipt/1" + (f" ({shape})" if shape else ""))
            elif pmod.receipt_digest(pr) != pr["digest"] or set(pr) - {"schema", "mode", "run_id", "plan_sha256", "sets", "gaps", "complete", "digest"}:
                problems.append("post-training: the receipt digest does not match its content")
            elif production and pr.get("mode") != "production":
                problems.append("post-training: a rehearsal receipt in a production release")
            elif pr.get("run_id") != m["run_id"]:
                problems.append(f"post-training: the receipt is for run {pr.get('run_id')!r}, not {m['run_id']!r}")
            elif production and not post_plan:
                problems.append("post-training: a production release needs the frozen post plan (--post-plan) the receipt must be for")
            elif post_plan and plan_digest is None:
                problems.append("post-training: the frozen post plan cannot be read")
            elif production and not (trusted_post_plan_sha256 and HEX64.fullmatch(trusted_post_plan_sha256) and plan_digest == trusted_post_plan_sha256):
                problems.append("post-training: the frozen post plan is not the trusted one (--trusted-post-plan-sha256, from the release record)")
            elif post_plan and plan_sets is None:
                problems.append("post-training: the frozen post plan is not a plan (an object with a non-empty list of sets, each with a distinct text id and a text stage)")
            elif post_plan and (plan_digest != pr.get("plan_sha256") or set(pr["sets"]) != {x["id"] for x in plan_sets}):
                problems.append("post-training: the receipt is not for the frozen post plan, or its sets are not exactly the plan's sets")
            elif post_plan and any(pr["sets"][s["id"]].get("stage") != s["stage"] for s in plan_sets):
                problems.append("post-training: receipt stage differs from frozen plan")
            elif any(v.get("status") != "COMPLETE" for v in pr["sets"].values()):
                problems.append("post-training: the receipt has no sets or a set is not COMPLETE")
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
    rl.add_argument("--post-plan", help="the frozen post-training plan the receipt must be for")
    rl.add_argument("--trusted-sha256", help="sha256 of the manifest FILE, from the release record (required for a production release)")
    rl.add_argument("--trusted-post-plan-sha256", help="sha256 of the frozen post plan FILE, from the release record (required for a production release with a post stage)")
    rl.add_argument("--dictionary-sha256", help="the run's dictionary sha256; the D3 selection must have been made with it")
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
    p.add_argument("--fleet-spec", help="the frozen fleet_spec.json of a MANAGED run: every slot of --region must have a fence record and every winner must name an attempt that record knows")
    q = sub.add_parser("requeue")
    q.add_argument("--store", required=True)
    q.add_argument("--queue", required=True)
    q.add_argument("--fleet-spec", required=True)
    q.add_argument("--region", required=True)
    q.add_argument("--evidence", required=True, help="written evidence (at least 20 characters): why these winners are stale")
    q.add_argument("--apply", action="store_true", help="without it nothing is written")
    f = sub.add_parser("fetch")
    f.add_argument("--store", required=True)
    f.add_argument("--local", required=True)
    f.add_argument("--workers", type=int, default=8)
    ca = sub.add_parser("check-accepted", help="exit 0 and print 'completion<TAB>sha256' when ACCEPTED.json passes check_accepted against the manifest (a retry skips such a pack)")
    ca.add_argument("--manifest", required=True)
    ca.add_argument("--pack", required=True)
    ca.add_argument("--file", required=True)
    ca.add_argument("--rehearsal", action="store_true")
    r = sub.add_parser("receipt")
    r.add_argument("--file", required=True)
    r.add_argument("--rehearsal", action="store_true")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "check-accepted":
            import run_manifest as rm
            m = rm.load(a.manifest)
            bad = check_accepted(a.file, m, a.pack, production=not a.rehearsal)
            if bad:
                print("; ".join(bad), file=sys.stderr)
                return 1
            print(f"{json.loads(Path(a.file).read_text()).get('completion')}\t{_sha(a.file)}")
            return 0
        if a.cmd == "requeue":
            spec = json.loads(Path(a.fleet_spec).read_text())
            want = {"east": "us-east-1", "west": "us-west-2"}.get(a.region, a.region)
            expected = sorted(n for n, sl in spec["slots"].items() if sl["region"] == want)
            flagged = requeue_stale(stream_v1.open_store(a.store), stream_v1.read_queue(a.queue), a.evidence, expected_slots=expected, apply=a.apply)
            print(json.dumps({"requeued" if a.apply else "would_requeue": flagged}, indent=1))
            return 0
        if a.cmd == "plan":
            expected = None
            if a.fleet_spec:
                spec = json.loads(Path(a.fleet_spec).read_text())
                want = {"east": "us-east-1", "west": "us-west-2"}.get(a.region, a.region)
                expected = sorted(n for n, sl in spec["slots"].items() if sl["region"] == want)
            out = plan(stream_v1.open_store(a.store), stream_v1.read_queue(a.queue), a.local, a.margin, a.free_bytes, a.store, a.region, a.cls, expected_slots=expected)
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
            res = release(a.manifest, a.result, a.out, production=not a.rehearsal, d3=a.d3, d3_root=a.d3_root, post=a.post, scope=a.scope, trusted_sha256=a.trusted_sha256, trusted_post_plan_sha256=a.trusted_post_plan_sha256, dictionary_sha256=a.dictionary_sha256, post_plan=a.post_plan)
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
