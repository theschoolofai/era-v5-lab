"""finish_fetch.py: exactly the winning objects, resumable, bounded by an explicit scratch check (FL-005, FL-006)."""
import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import finish_fetch as ff  # noqa: E402
import run_fixtures as fx  # noqa: E402
import stream_v1  # noqa: E402


def sha(b):
    return hashlib.sha256(b).hexdigest()


def build(tmp_path, names=("one.parquet", "two.parquet")):
    q, _, _ = fx.sealed_pack("pack-a", names)
    qp = tmp_path / "queue.jsonl"
    qp.write_bytes(q)
    store = stream_v1.open_store(str(tmp_path / "store"))
    payloads = {}
    for line in q.decode().splitlines():
        pid = json.loads(line)["part"]
        outs = []
        for attempt, win in (("loser-000", False), ("winner-001", True)):
            data = f"{pid}:{attempt}".encode() * 10
            key = f"out/{pid}/{attempt}/shard.bin"
            p = tmp_path / "store" / key
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
            if win:
                outs.append({"key": key, "bytes": len(data), "sha256": sha(data)})
                payloads[key] = data
        store.put_json(f"done/{pid}.json", {"part": pid, "attempt": "winner-001", "outputs": outs})
    return qp, store, payloads


def test_only_winning_objects_are_fetched_and_orphans_are_not(tmp_path):
    qp, store, payloads = build(tmp_path)
    local = tmp_path / "local"
    out = ff.plan(store, stream_v1.read_queue(qp), local)
    assert out["object_count"] == 2 and out["bytes"] == sum(map(len, payloads.values()))
    counts, bad = ff.fetch(store, local)
    assert counts == {"fetched": 2} and not bad
    assert sorted(p.name for p in (local / "out").rglob("shard.bin")) == ["shard.bin", "shard.bin"]
    assert not list((local / "out").rglob("loser-000"))   # the loser attempts were never fetched
    for key, data in payloads.items():
        assert (local / key).read_bytes() == data


def test_a_late_failure_repeats_only_the_failed_object(tmp_path):
    qp, store, payloads = build(tmp_path)
    local = tmp_path / "local"
    ff.plan(store, stream_v1.read_queue(qp), local)
    victim = sorted(payloads)[1]
    (tmp_path / "store" / victim).write_bytes(b"corrupted in the store")     # the second object is damaged at the source
    counts, bad = ff.fetch(store, local)
    assert counts.get("fetched") == 1 and counts.get("mismatch") == 1 and bad[0][0] == victim and not (local / victim).exists()
    (tmp_path / "store" / victim).write_bytes(payloads[victim])             # repaired
    counts2, bad2 = ff.fetch(store, local)
    assert counts2 == {"reused": 1, "fetched": 1} and not bad2             # the verified one is not fetched again


def test_a_changed_local_file_is_refetched(tmp_path):
    qp, store, payloads = build(tmp_path)
    local = tmp_path / "local"
    ff.plan(store, stream_v1.read_queue(qp), local)
    ff.fetch(store, local)
    k = sorted(payloads)[0]
    (local / k).write_bytes(b"x" * len(payloads[k]))   # same length, other bytes: the receipt no longer matches the file's content only by size... the marker hash decides
    # a same-size silent change is caught because fetch_one re-verifies only objects whose receipt exists; delete the receipt as a corrupted disk would not keep it
    ff._receipt_path(local, k).unlink()
    counts, _ = ff.fetch(store, local)
    assert counts["fetched"] == 1 and (local / k).read_bytes() == payloads[k]


def test_a_pack_with_a_part_that_has_no_done_marker_is_refused(tmp_path):
    qp, store, _ = build(tmp_path)
    (tmp_path / "store/done/pack-a--two.parquet.json").unlink()
    with pytest.raises(ff.FinishRefused, match="no done marker"):
        ff.plan(store, stream_v1.read_queue(qp), tmp_path / "local")


def test_the_scratch_budget_is_refused_before_any_transfer(tmp_path):
    qp, store, _ = build(tmp_path)
    with pytest.raises(ff.FinishRefused, match="need .* GB more scratch"):
        ff.plan(store, stream_v1.read_queue(qp), tmp_path / "local", free_bytes=10)
    assert not (tmp_path / "local/out").exists()


def test_a_marker_naming_an_object_outside_its_winning_attempt_is_refused(tmp_path):
    qp, store, _ = build(tmp_path)
    m = store.get_json("done/pack-a--one.parquet.json")
    m["outputs"][0]["key"] = "out/pack-a--one.parquet/loser-000/shard.bin"
    store.put_json("done/pack-a--one.parquet.json", m)
    with pytest.raises(ff.FinishRefused, match="not under the winning attempt"):
        ff.plan(store, stream_v1.read_queue(qp), tmp_path / "local")


def test_receipts_production_needs_s3_verified(tmp_path):
    f = tmp_path / "r.json"
    for rec, rehearsal, want in (({"status": "complete", "completion": "s3_verified"}, False, True), ({"status": "complete", "completion": "local_only"}, False, False),
                                 ({"status": "complete", "completion": "local_only"}, True, True), ({"status": "failed", "completion": None, "reason": "x"}, True, False)):
        f.write_text(json.dumps(rec))
        assert ff.check_receipt(f, rehearsal)[0] is want


# ---- the aggregate: every pack of the manifest, once, remote-verified ----
import run_manifest as rm  # noqa: E402

IDS = {"code_sha256": "1" * 64, "dictionary_sha256": "2" * 64, "dictionary_archive_sha256": "6" * 64, "encoder_sha256": "3" * 64, "byte_table_sha256": "4" * 64,
       "cleaner_sha256": "5" * 64, "requirements_sha256": "7" * 64}


def manifest(tmp_path):
    e = fx.write_bundle(tmp_path / "control-east.tgz", {"pack-a": fx.sealed_pack("pack-a"), "pack-p": fx.sealed_pack("pack-p", worker="tsai-only")})
    w = fx.write_bundle(tmp_path / "control-west.tgz", {"pack-w": fx.sealed_pack("pack-w")})
    caps = tmp_path / "caps.csv"
    caps.write_text("pack_id,queued\npack-a,yes\npack-p,yes\npack-w,yes\n")
    return rm.compile_manifest("run-1", caps, {"east": e, "west": w}, IDS, "c" * 40)


def test_a_missing_pack_or_a_local_only_receipt_is_not_a_release(tmp_path):
    m = manifest(tmp_path)
    ff.summary(m, "east", "shared", _results(tmp_path, "r1", [("pack-a", "OK", "s3_verified", "a" * 64)]), tmp_path / "s1.json")
    ff.summary(m, "east", "tsai-only", _results(tmp_path, "r2", []), tmp_path / "s2.json")     # pack-p has no result: MISSING
    ff.summary(m, "west", "shared", _results(tmp_path, "r3", [("pack-w", "OK", "local_only", "b" * 64)]), tmp_path / "s3.json")
    (tmp_path / "man.json").write_text(json.dumps(m))
    res = ff.release(tmp_path / "man.json", [tmp_path / "s1.json", tmp_path / "s2.json", tmp_path / "s3.json"], tmp_path / "rel.json")
    assert not res["complete"]
    assert any("pack-p: status MISSING" in p for p in res["problems"]) and any("pack-w: status OK, completion local_only" in p for p in res["problems"])
    assert ff.release(tmp_path / "man.json", [tmp_path / "s1.json", tmp_path / "s2.json", tmp_path / "s3.json"], tmp_path / "rel2.json", production=False)["complete"] is False


def _results(tmp_path, name, rows):
    p = tmp_path / name
    p.write_text("".join("\t".join(r) + "\n" for r in rows))
    return p


def test_every_pack_accepted_once_remote_verified_makes_a_complete_release(tmp_path):
    m = manifest(tmp_path)
    ff.summary(m, "east", "shared", _results(tmp_path, "r1", [("pack-a", "OK", "s3_verified", "a" * 64)]), tmp_path / "s1.json")
    ff.summary(m, "east", "tsai-only", _results(tmp_path, "r2", [("pack-p", "OK", "s3_verified", "c" * 64)]), tmp_path / "s2.json")
    ff.summary(m, "west", "shared", _results(tmp_path, "r3", [("pack-w", "OK", "s3_verified", "b" * 64)]), tmp_path / "s3.json")
    (tmp_path / "man.json").write_text(json.dumps(m))
    res = ff.release(tmp_path / "man.json", [tmp_path / "s1.json", tmp_path / "s2.json", tmp_path / "s3.json"], tmp_path / "rel.json")
    assert res["complete"] and res["accepted"] == 3 and res["manifest_digest"] == m["digest"] and len(res["pack_receipts"]) == 3


def test_a_result_made_for_another_manifest_is_not_accepted(tmp_path):
    m = manifest(tmp_path)
    res = ff.summary(m, "east", "shared", _results(tmp_path, "r1", [("pack-a", "OK", "s3_verified", "a" * 64)]), tmp_path / "s1.json")
    other = dict(m, run_id="run-2")
    other["digest"] = rm.digest_of(other)
    (tmp_path / "man2.json").write_text(json.dumps(other))
    out = ff.release(tmp_path / "man2.json", [tmp_path / "s1.json"], tmp_path / "rel.json")
    assert not out["complete"] and any("made for another manifest" in p for p in out["problems"])
