import hashlib
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import finish_windows as fw  # noqa: E402
import stream_v1 as sv  # noqa: E402


def make(tmp_path, parts=6, files=2, size=100):
    store = sv.LocalStore(tmp_path / "store")
    objs = []
    for p in range(parts):
        for f in range(files):
            data = bytes([p * 7 + f]) * size
            key = f"out/p{p:03d}/a1/f{f}.bin"
            store.put_bytes(key, data) if hasattr(store, "put_bytes") else (store._p(key).parent.mkdir(parents=True, exist_ok=True), store._p(key).write_bytes(data))
            objs.append({"key": key, "bytes": size, "sha256": hashlib.sha256(data).hexdigest(), "part": f"p{p:03d}"})
    return store, objs


def used(local):
    return sum(f.stat().st_size for f in Path(local).rglob("*") if f.is_file() and ".fetched" not in f.parts)


def test_windows_hold_whole_parts_and_respect_the_bound(tmp_path):
    _, objs = make(tmp_path)
    ws = fw.plan_windows(objs, 450)                                   # 6 parts of 200 bytes: two parts fit a window of 450
    assert [len(w["parts"]) for w in ws] == [2, 2, 2] and all(w["bytes"] <= 450 for w in ws)
    assert {o["key"] for w in ws for o in w["objects"]} == {o["key"] for o in objs}                                  # nothing lost, nothing twice
    assert fw.plan_windows(objs, 50)[0]["oversized"] is True                                                         # one part bigger than the bound is its own, named window


def test_the_disk_stays_within_one_window_and_every_window_is_receipted_then_evicted(tmp_path):
    store, objs = make(tmp_path)
    local, rec = tmp_path / "local", tmp_path / "rec"
    seen = []
    res = fw.run_windows(store, local, objs, 450, lambda w, l: seen.append(used(l)) or {"n": len(w)}, rec, log=lambda *_: None)
    assert res["windows"] == 3 and max(seen) <= 400 and res["peak_local_bytes"] <= res["bound"] and used(local) == 0       # 3 x 200 = 600 bytes never sat on disk at once
    out = fw.reduce_receipts(rec, fw.plan_windows(objs, 450))
    assert [r["result"]["n"] for r in out] == [4, 4, 4]


def test_a_restart_skips_receipted_windows_and_a_changed_plan_invalidates_them(tmp_path):
    store, objs = make(tmp_path)
    local, rec = tmp_path / "local", tmp_path / "rec"
    calls = []
    def fn(w, l):
        calls.append(len(w))
        if len(calls) == 2:
            raise RuntimeError("crash in window 1")
        return {}
    with pytest.raises(RuntimeError):
        fw.run_windows(store, local, objs, 450, fn, rec, log=lambda *_: None)
    calls.clear()
    fw.run_windows(store, local, objs, 450, lambda w, l: calls.append(1) or {}, rec, log=lambda *_: None)
    assert len(calls) == 2                                            # window 0 was kept, windows 1 and 2 were redone
    with pytest.raises(fw.WindowRefused, match="another window"):
        fw.reduce_receipts(rec, fw.plan_windows(objs, 250))           # a different bound is a different plan: the old receipts do not count


def test_a_corrupt_object_stops_the_window_and_leaves_no_bytes_behind(tmp_path):
    store, objs = make(tmp_path)
    store._p(objs[3]["key"]).write_bytes(b"x" * 100)                  # same length, other content
    with pytest.raises(fw.WindowRefused, match="mismatch"):
        fw.run_windows(store, tmp_path / "local", objs, 450, lambda w, l: {}, tmp_path / "rec", log=lambda *_: None)
    assert used(tmp_path / "local") == 0


def test_the_pack_reducer_needs_exact_coverage_bytes_objects_and_unique_documents(tmp_path):
    store, objs = make(tmp_path)
    ws = fw.plan_windows(objs, 450)
    rec = tmp_path / "rec"
    fw.run_windows(store, tmp_path / "local", objs, 450, lambda w, l: {"doc_ids": [f"{o['part']}-d{i}" for o in w[:1] for i in range(2)]}, rec, log=lambda *_: None)
    parts = sorted({o["part"] for o in objs})
    out = fw.reduce_pack(rec, ws, parts, plan_bytes=sum(o["bytes"] for o in objs), plan_objects=objs)
    assert out["parts"] == 6 and out["windows"] == 3 and out["documents"] == 6
    with pytest.raises(fw.WindowRefused, match="do not cover"):
        fw.reduce_pack(rec, ws, parts + ["p999"])                                                    # a queue part no window holds
    with pytest.raises(fw.WindowRefused, match="winning plan"):
        fw.reduce_pack(rec, ws, parts, plan_bytes=1)
    with pytest.raises(fw.WindowRefused, match="exactly"):
        fw.reduce_pack(rec, ws, parts, plan_objects=objs[:-1])
    dup = tmp_path / "rec2"
    fw.run_windows(store, tmp_path / "local2", objs, 450, lambda w, l: {"doc_ids": ["same"]}, dup, log=lambda *_: None)
    with pytest.raises(fw.WindowRefused, match="two windows"):
        fw.reduce_pack(dup, ws, parts)                                                               # one document id in two windows


STUB = '''import argparse, json, sys, hashlib
from pathlib import Path
ap = argparse.ArgumentParser()
for k in ("store", "queue", "run-of-record", "expect-pins", "out"):
    ap.add_argument("--" + k)
a = ap.parse_args()
parts = [json.loads(l)["part"] for l in open(a.queue)]
files = [f for f in Path(a.store).rglob("*.bin")]
bad = [p for p in parts if not any(p in str(f) for f in files)]
Path(a.out).mkdir(parents=True, exist_ok=True)
foreign = sorted(d.name for d in Path(a.store, "out").glob("*") if d.is_dir() and d.name not in parts)      # the REAL checker (part_invariants.py 634-636) also counts every out/<part> directory
bad = bad + foreign
rep = {"ok": not bad, "problems": [f"{p} has no shard or is not in the queue" for p in bad], "totals": {"parts": len(parts), "shards": len(files), "written_docs": 10 * len(parts), "written_tokens": 1000 * len(parts)}}
Path(a.out, "part_invariants.json").write_text(json.dumps(rep))
sys.exit(0)
'''


def test_the_window_runs_the_pack_checker_on_its_own_parts_only_and_the_totals_fold_to_the_whole_pack(tmp_path):
    script = tmp_path / "pi.py"
    script.write_text(STUB)
    store, objs = make(tmp_path)
    q = [{"part": p, "files": []} for p in sorted({o["part"] for o in objs})]
    cfg = {"run_of_record": "r", "expect_pins": "p"}
    fn = fw.part_invariants_window(cfg, q, script)
    rec = tmp_path / "rec"
    fw.run_windows(store, tmp_path / "local", objs, 450, fn, rec, log=lambda *_: None, isolated=True)
    ws = fw.plan_windows(objs, 450)
    out = fw.reduce_pack(rec, ws, [r["part"] for r in q])
    recs = fw.reduce_receipts(rec, ws)
    assert fw.fold_totals(recs) == {"parts": 6, "shards": 12, "written_docs": 60, "written_tokens": 6000} and out["parts"] == 6
    assert all(r["result"]["ok"] and len(r["result"]["report_sha256"]) == 64 for r in recs)


def test_a_window_whose_checker_is_not_ok_or_counts_other_parts_is_not_receipted(tmp_path):
    script = tmp_path / "pi.py"
    script.write_text(STUB.replace('"ok": not bad,', '"ok": False,'))
    store, objs = make(tmp_path)
    q = [{"part": p, "files": []} for p in sorted({o["part"] for o in objs})]
    cfg = {"run_of_record": "r", "expect_pins": "p"}
    with pytest.raises(fw.WindowRefused, match="not ok"):
        fw.run_windows(store, tmp_path / "local", objs, 450, fw.part_invariants_window(cfg, q, script), tmp_path / "rec", log=lambda *_: None)
    assert not list((tmp_path / "rec").glob("window-*.json"))                                        # nothing receipted
    good = tmp_path / "good.py"
    good.write_text(STUB)
    with pytest.raises(fw.WindowRefused, match="not in the sealed queue"):
        fw.run_windows(store, tmp_path / "l2", objs, 450, fw.part_invariants_window(cfg, q[:2], good), tmp_path / "rec2", log=lambda *_: None)
    lie = tmp_path / "lie.py"
    lie.write_text(STUB.replace('"parts": len(parts)', '"parts": len(parts) + 1'))
    with pytest.raises(fw.WindowRefused, match="checked"):
        fw.run_windows(store, tmp_path / "l3", objs, 450, fw.part_invariants_window(cfg, q, lie), tmp_path / "rec3", log=lambda *_: None)


def _marked_store(tmp_path, parts=6):
    store, objs = make(tmp_path, parts=parts)
    by = {}
    for o in objs:
        by.setdefault(o["part"], []).append({"key": o["key"], "bytes": o["bytes"], "sha256": o["sha256"]})
    for pid, outs in by.items():
        store.put_json(f"done/{pid}.json", {"part": pid, "attempt": "a1", "outputs": outs})
    return store, objs, [{"part": p, "files": []} for p in sorted(by)]


def test_check_pack_runs_windowed_on_a_small_disk_and_is_labelled_not_a_certification(tmp_path):
    script = tmp_path / "pi.py"
    script.write_text(STUB)
    store, objs, q = _marked_store(tmp_path)
    res = fw.check_pack(store, q, tmp_path / "local", 450, {"run_of_record": "r", "expect_pins": "p"}, script, tmp_path / "rec", log=lambda *_: None)
    assert res["certifying"] is False and res["parts"] == 6 and res["windows"] == 3 and res["totals"]["parts"] == 6 and res["peak_local_bytes"] <= res["bound"]
    assert used(tmp_path / "local") == 0 and not list((tmp_path / "local" / "done").glob("*.json"))             # nothing left behind, markers included


def test_check_pack_refuses_a_missing_marker_a_foreign_object_and_a_missing_winner_file(tmp_path):
    script = tmp_path / "pi.py"
    script.write_text(STUB)
    store, objs, q = _marked_store(tmp_path)
    store._p("done/p002.json").unlink()
    with pytest.raises(fw.WindowRefused, match="no done marker"):
        fw.check_pack(store, q, tmp_path / "l1", 450, {"run_of_record": "r", "expect_pins": "p"}, script, tmp_path / "r1", log=lambda *_: None)
    store2, _, q2 = _marked_store(tmp_path / "b" if (tmp_path / "b").mkdir() is None else tmp_path)
    m = store2.get_json("done/p001.json")
    m["outputs"][0]["key"] = "out/other/a1/f0.bin"
    store2.put_json("done/p001.json", m)
    with pytest.raises(fw.WindowRefused, match="not under the winning attempt"):
        fw.check_pack(store2, q2, tmp_path / "l2", 450, {"run_of_record": "r", "expect_pins": "p"}, script, tmp_path / "r2", log=lambda *_: None)


def test_review_00acfbc6_three_windows_leave_no_foreign_part_directories_for_the_real_directory_coverage_rule_and_a_resume_rechecks_the_remote(tmp_path):
    script = tmp_path / "pi.py"
    script.write_text(STUB)
    store, objs, q = _marked_store(tmp_path)
    pins = tmp_path / "pins.json"
    pins.write_text("{}")
    roc = tmp_path / "roc"
    (roc / "cfg").mkdir(parents=True)
    (roc / "cfg/clean.json").write_text("{}")
    cfg = {"run_of_record": str(roc), "expect_pins": str(pins)}
    res = fw.check_pack(store, q, tmp_path / "local", 450, cfg, script, tmp_path / "rec", log=lambda *_: None)
    assert res["parts"] == 6 and res["windows"] == 3 and res["totals"]["parts"] == 6                          # windows 2 and 3 saw no leftover directory of window 1
    store._p(objs[0]["key"]).unlink()                                                                        # a remote winner disappears
    with pytest.raises(fw.WindowRefused):
        fw.check_pack(store, q, tmp_path / "local2", 450, cfg, script, tmp_path / "rec", log=lambda *_: None)
    with pytest.raises(fw.WindowRefused, match="empty queue"):
        fw.check_pack(store, [], tmp_path / "local3", 450, cfg, script, tmp_path / "rec3", log=lambda *_: None)
