"""finish_windows.py - bounded finishing: fetch, verify and EVICT a pack's winning objects in windows of whole parts, so the finish disk is the window, not the pack (review a5f5dc8f).

  plan_windows(objects, max_bytes)      group the winning objects by part (a part's files are never split) into windows of at most max_bytes (a single part larger than the bound is its own window and says so)
  run_windows(store, local, objects, max_bytes, window_fn, receipts_dir)
        for each window, in order: fetch every object (hash-checked by finish_fetch.fetch_one), call window_fn(window_objects, local) which does the per-window verification and returns a small
        JSON-able receipt, write that receipt durably, then delete the window's objects and their fetch receipts. A restart skips every window whose receipt exists and whose window digest still matches.
  reduce_receipts(receipts_dir, windows)  every window must have a receipt for the SAME window digest; returns the ordered list the pack-level checks (coverage, unique ids, manifest root) fold over.

The window digest is sha256 over the sorted (key, bytes, sha256) of its objects, so a receipt for another plan, another winner or another size never counts. Disk use is bounded by max_bytes plus the largest part.
"""
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import finish_fetch as ff  # noqa: E402


class WindowRefused(ValueError):
    pass


def window_digest(objs):
    return hashlib.sha256(json.dumps(sorted((o["key"], o["bytes"], o["sha256"]) for o in objs), separators=(",", ":")).encode()).hexdigest()


def plan_windows(objects, max_bytes):
    if not isinstance(max_bytes, int) or isinstance(max_bytes, bool) or max_bytes <= 0:
        raise WindowRefused("max_bytes must be a positive integer")
    by_part = {}
    for o in objects:
        if o["bytes"] < 0:
            raise WindowRefused(f"{o['key']}: negative size")
        by_part.setdefault(o["part"], []).append(o)
    windows, cur, size = [], [], 0
    for part in sorted(by_part):
        objs = sorted(by_part[part], key=lambda o: o["key"])
        psize = sum(o["bytes"] for o in objs)
        if cur and size + psize > max_bytes:
            windows.append(cur)
            cur, size = [], 0
        cur.extend(objs)
        size += psize
    if cur:
        windows.append(cur)
    return [{"index": i, "parts": sorted({o["part"] for o in w}), "bytes": sum(o["bytes"] for o in w), "digest": window_digest(w), "objects": w, "oversized": sum(o["bytes"] for o in w) > max_bytes and len({o["part"] for o in w}) == 1}
            for i, w in enumerate(windows)]


def _receipt(receipts_dir, w):
    return Path(receipts_dir) / f"window-{w['index']:06d}.json"


def _evict(local, objs):
    for o in objs:
        Path(local, o["key"]).unlink(missing_ok=True)
        ff._receipt_path(local, o["key"]).unlink(missing_ok=True)


def run_windows(store, local, objects, max_bytes, window_fn, receipts_dir, log=print, isolated=False):
    windows = plan_windows(objects, max_bytes)
    Path(receipts_dir).mkdir(parents=True, exist_ok=True)
    peak = 0
    for w in windows:
        rp = _receipt(receipts_dir, w)
        if rp.is_file():
            try:
                if json.loads(rp.read_text())["window_digest"] == w["digest"]:
                    continue                                                       # done in an earlier run, for this very window
            except (OSError, ValueError, KeyError):
                pass
            rp.unlink(missing_ok=True)
        for o in w["objects"]:
            key, status = ff.fetch_one(store, local, o)
            if status.startswith(("error", "mismatch")):
                _evict(local, w["objects"])
                raise WindowRefused(f"window {w['index']}: {key}: {status}")
        used = sum(f.stat().st_size for f in Path(local).rglob("*") if f.is_file() and ".fetched" not in f.parts)
        peak = max(peak, used)
        res = window_fn(w["objects"], local)
        ff._put(rp, json.dumps({"index": w["index"], "window_digest": w["digest"], "parts": w["parts"], "bytes": w["bytes"], "result": res}, sort_keys=True).encode())
        _evict(local, w["objects"])                                                # verified and receipted: the disk is free again
        if isolated:
            for pid in w["parts"]:
                folder = Path(local, "out", pid)
                for parent in sorted((x for x in folder.rglob("*") if x.is_dir()), reverse=True):
                    parent.rmdir()
                folder.rmdir()
        log(f"window {w['index']}: {len(w['parts'])} parts, {w['bytes']} bytes verified and evicted")
    return {"windows": len(windows), "peak_local_bytes": peak, "bound": max_bytes + max((w["bytes"] for w in windows), default=0)}


def reduce_receipts(receipts_dir, windows):
    out = []
    for w in windows:
        rp = _receipt(receipts_dir, w)
        if not rp.is_file():
            raise WindowRefused(f"window {w['index']} has no receipt")
        r = json.loads(rp.read_text())
        if r["window_digest"] != w["digest"]:
            raise WindowRefused(f"window {w['index']}: the receipt is for another window (plan, winner or size changed)")
        out.append(r)
    return out


def reduce_pack(receipts_dir, windows, queue_parts, plan_bytes=None, plan_objects=None):
    """The pack-level check over the window receipts: every window receipted for its own digest; every part of the sealed queue is in EXACTLY one window; no window holds a part the queue does not;
    the bytes of all windows equal the winning plan's total; per-window document ids (when window_fn reports `doc_ids`) are unique across the whole pack. Returns a small summary or raises."""
    recs = reduce_receipts(receipts_dir, windows)
    seen = {}
    for w in windows:
        for p in w["parts"]:
            if p in seen:
                raise WindowRefused(f"part {p} is in windows {seen[p]} and {w['index']}")
            seen[p] = w["index"]
    want = set(queue_parts)
    if set(seen) != want:
        missing, extra = sorted(want - set(seen)), sorted(set(seen) - want)
        raise WindowRefused(f"windows do not cover the queue: {len(missing)} part(s) missing (first {missing[:2]}), {len(extra)} not in the queue (first {extra[:2]})")
    total = sum(w["bytes"] for w in windows)
    if plan_bytes is not None and total != plan_bytes:
        raise WindowRefused(f"windows hold {total} bytes, the winning plan {plan_bytes}")
    if plan_objects is not None and sorted(o["key"] for w in windows for o in w["objects"]) != sorted(o["key"] for o in plan_objects):
        raise WindowRefused("the windows' objects are not exactly the winning plan's objects")
    ids = set()
    for r in recs:
        for d in (r.get("result") or {}).get("doc_ids") or []:
            if d in ids:
                raise WindowRefused(f"document id {d!r} appears in two windows")
            ids.add(d)
    return {"windows": len(recs), "parts": len(seen), "bytes": total, "documents": len(ids)}


def part_invariants_window(cfg, queue_rows, script, python=sys.executable, runner=None):
    """A window_fn for run_windows that runs the pack finisher's own `part_invariants.py` on JUST this window: a subset queue (the window's parts, in queue order), the window's local copy of the store
    (done markers staged by the caller or written here from the winning plan), the same run-of-record and expected pins as the whole-pack run. Returns the small receipt the reducer folds:
    {ok, parts, shards, written_docs, written_tokens, report_sha256}. A report that is not ok, a part count other than the window's, or a failed command raises WindowRefused: the window is not receipted."""
    import subprocess
    import tempfile
    by_part = {r["part"]: r for r in queue_rows}

    def fn(objs, local):
        parts = sorted({o["part"] for o in objs})
        if any(p not in by_part for p in parts):
            raise WindowRefused(f"window holds parts that are not in the sealed queue: {[p for p in parts if p not in by_part][:3]}")
        with tempfile.TemporaryDirectory() as td:
            q = Path(td) / "queue.jsonl"
            q.write_text("".join(json.dumps(by_part[p], sort_keys=True) + "\n" for p in parts), encoding="utf-8")
            out = Path(td) / "out"
            cmd = [python, "-I", str(script), "--store", str(local), "--queue", str(q), "--run-of-record", cfg["run_of_record"], "--expect-pins", cfg["expect_pins"], "--out", str(out)]
            r = (runner or subprocess.run)(cmd, capture_output=True, text=True, timeout=cfg.get("window_timeout_s", 3600))
            if r.returncode != 0:
                raise WindowRefused(f"part_invariants failed on this window (exit {r.returncode}): {(r.stderr or r.stdout)[-200:]}")
            rep_path = out / "part_invariants.json"
            rep = json.loads(rep_path.read_text(encoding="utf-8"))
            if rep.get("ok") is not True:
                raise WindowRefused(f"part_invariants is not ok for this window: {rep.get('problems', [])[:3]}")
            if rep["totals"]["parts"] != len(parts):
                raise WindowRefused(f"part_invariants checked {rep['totals']['parts']} parts, the window has {len(parts)}")
            t = rep["totals"]
            return {"ok": True, "parts": t["parts"], "shards": t["shards"], "written_docs": t["written_docs"], "written_tokens": t["written_tokens"],
                    "report_sha256": hashlib.sha256(rep_path.read_bytes()).hexdigest()}
    return fn


def fold_totals(receipts):
    """The pack-level totals the whole-pack finisher would have reported, summed over the window receipts."""
    t = {"parts": 0, "shards": 0, "written_docs": 0, "written_tokens": 0}
    for r in receipts:
        res = r.get("result") or {}
        for k in t:
            t[k] += int(res.get(k, 0))
    return t


def winning_objects(store, queue, fences=None, expected_slots=None):
    """(objects, markers): the winning output objects of every queue part, from its done marker, with the same refusals as finish_fetch.plan (a missing marker, no winning attempt, an object outside the
    winning attempt's prefix, or without size and sha256)."""
    objects, markers = [], {}
    listed = {n[:-5] for n in store.names("done/") if n.endswith(".json")}
    missing = [p["part"] for p in queue if p["part"] not in listed]
    if missing:
        raise WindowRefused(f"{len(missing)} of {len(queue)} parts have no done marker (first: {missing[0]}): the pack is not finished")
    for p in queue:
        pid = p["part"]
        m = store.get_json(f"done/{pid}.json")
        markers[pid] = m
        outs = m.get("outputs") or []
        if not outs or m.get("attempt") is None:
            raise WindowRefused(f"{pid}: the done marker names no winning attempt or no output objects")
        for o in outs:
            if not (o.get("key", "").startswith(f"out/{pid}/{m['attempt']}/") and isinstance(o.get("bytes"), int) and len(o.get("sha256", "")) == 64):
                raise WindowRefused(f"{pid}: output {o.get('key')!r} is not under the winning attempt {m['attempt']} or lacks bytes/sha256")
            objects.append({"key": o["key"], "bytes": o["bytes"], "sha256": o["sha256"], "part": pid})
    stale = ff.check_fenced_winners(markers, fences if fences is not None else ff.load_fences(store), expected_slots, ff._server_times(store))
    if stale:
        raise WindowRefused(f"{len(stale)} winner(s) were committed by a fenced attempt after its fence (first: {stale[0]})")
    return objects, markers


def check_pack(store, queue, local, window_bytes, cfg, script, receipts_dir, log=print, python=sys.executable, runner=None):
    """BOUNDED PRE-CHECK of one finished pack: per-part invariants window by window, receipted and evicted, then the pack-level reduction. This is NOT the certifying finish (reconcile, verify_shards and the
    global dedup still run on the whole pack): it proves early, on a small disk, that every winner is present, hash-exact and passes the part invariants. Returns the summary."""
    import tempfile
    if not queue or len({p["part"] for p in queue}) != len(queue):
        raise WindowRefused("empty queue or duplicate parts")
    objects, markers = winning_objects(store, queue)
    if len({o["key"] for o in objects}) != len(objects):
        raise WindowRefused("duplicate output keys")
    def file_id(path):
        path = Path(path)
        return [str(path.resolve()), hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None]
    inputs = [queue, markers, file_id(script), file_id(cfg["expect_pins"]),
              file_id(Path(cfg["run_of_record"]) / "cfg/clean.json"), file_id(__file__)]
    identity = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    receipts_dir = Path(receipts_dir) / identity
    for w in plan_windows(objects, window_bytes):
        rp = _receipt(receipts_dir, w)
        if not rp.exists():
            continue
        try:
            rec = json.loads(rp.read_text())
            if rec["window_digest"] != w["digest"]:
                continue
            r = rec["result"]
            if (r["ok"] is not True or r["parts"] != len(w["parts"]) or rec["index"] != w["index"]
                    or rec["parts"] != w["parts"] or rec["bytes"] != w["bytes"]
                    or len(bytes.fromhex(r["report_sha256"])) != 32
                    or any(type(r[k]) is not int or r[k] < 0 for k in ("parts","shards","written_docs","written_tokens"))):
                raise WindowRefused("invalid cached result")
            for o in w["objects"]:
                if store.stat(o["key"]) != (o["bytes"], o["sha256"]):
                    raise WindowRefused("changed output " + o["key"])
        except WindowRefused:
            raise
        except Exception as ex:
            raise WindowRefused(f"cannot verify cached window {w['index']}: {ex}") from ex
    inner = part_invariants_window(cfg, queue, script, python=python, runner=runner)

    def fn(objs, loc):
        parts = sorted({o["part"] for o in objs})
        for pid in parts:
            ff._put(Path(loc) / "done" / f"{pid}.json", json.dumps(markers[pid], sort_keys=True).encode())
        try:
            return inner(objs, loc)
        finally:
            for pid in parts:
                Path(loc, "done", f"{pid}.json").unlink(missing_ok=True)
    Path(local).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=local, prefix="check-") as scratch:
        stats = run_windows(store, scratch, objects, window_bytes, fn, receipts_dir, log=log, isolated=True)
    windows = plan_windows(objects, window_bytes)
    red = reduce_pack(receipts_dir, windows, [p["part"] for p in queue], plan_bytes=sum(o["bytes"] for o in objects), plan_objects=objects)
    totals = fold_totals(reduce_receipts(receipts_dir, windows))
    red["documents"] = None  # no document-id reduction ran
    return {"certifying": False, "scope": "per-part invariants and winner hashes, windowed", **stats, **red, "totals": totals}


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=check_pack.__doc__)
    ap.add_argument("--store", required=True)
    ap.add_argument("--queue", required=True)
    ap.add_argument("--local", required=True)
    ap.add_argument("--window-bytes", type=int, required=True)
    ap.add_argument("--run-of-record", required=True)
    ap.add_argument("--expect-pins", required=True)
    ap.add_argument("--part-invariants", default="teams/01-data-a/pipeline/part_invariants.py")
    ap.add_argument("--receipts", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    sys.path.insert(0, str(HERE.parent))
    import stream_v1
    try:
        res = check_pack(stream_v1.open_store(a.store), stream_v1.read_queue(a.queue), a.local, a.window_bytes, {"run_of_record": a.run_of_record, "expect_pins": a.expect_pins}, a.part_invariants, a.receipts)
    except WindowRefused as e:
        print(f"WINDOW_CHECK_REFUSED {e}")
        return 1
    Path(a.out).write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    print(f"WINDOW_CHECK_OK {res['parts']} parts in {res['windows']} windows, peak local {res['peak_local_bytes']} bytes (bound {res['bound']}); not a certification")
    return 0


if __name__ == "__main__":
    sys.exit(main())
