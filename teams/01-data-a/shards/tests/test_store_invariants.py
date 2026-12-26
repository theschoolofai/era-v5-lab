"""part_invariants.py --store (Capstone 6): the R3 balances for a streamed run, read from what each part uploaded.

A store is laid out as stream_v1.py leaves it: out/<part id>/ holds the shards stage's output (run_shards.py in streaming
mode: shards, shards_summary.json, the part manifest, the MinHash files), done/<part id>.json the done marker that
stream_v1.done_record() makes from it, and queue.jsonl names every part with its raw file's sha256. The clean job is the
stand-in of test_streaming_provenance.py, with its cleaning report; the shard writer, verify_shards.py and done_record are
real. Made-up documents only.

  python -m pytest teams/01-data-a/shards/tests/test_store_invariants.py
"""
import csv
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from test_streaming_provenance import (cfg, dictionary, raw_sha, rows, run, sha, shards, shards_no_f2, stream_part,  # noqa: E402,F401
                                       table)
import part_invariants as pi  # noqa: E402  (synthetic_run put pipeline/ on the path)

_spec = importlib.util.spec_from_file_location("stream_v1", HERE.parents[2] / "02-data-b" / "pipeline" / "stream_v1.py")
stream_v1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(stream_v1)

COMMIT = "a" * 40
PARTS = (("pk-a", "a", ("a1",)), ("pk-b", "b", ()))  # (pack, doc tag, F2 drops)


def part_id(pack):
    return f"train--{pack}--part-00000"


def add_part(store, work_root, cfg, table, dictionary, pack, tag, f2_drop=(), no_f2=False, docs=None):
    """Stream one part into the store: the worker's stages, its upload out/<id>/, its done marker and its queue line."""
    pid, name = part_id(pack), f"train/{pack}/part-00000.parquet"
    work = work_root / pid
    stream_part(work, cfg, "train", f"{pack}/part-00000.parquet", docs or rows(pack, tag), f2_drop=() if no_f2 else f2_drop)
    report = work / "00-clean" / "reports" / f"{name}.json"  # the cleaner's drops by rule (the stand-in drops one row)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps({"rule_counts": {"DA-E1-001": {"drop": 1, "keep": 3}, "DA-C3-002": {"drop": 0, "keep": 3}}}),
                      encoding="utf-8")
    out = store / "out" / pid
    assert (shards_no_f2 if no_f2 else shards)(work, cfg, table, out, dictionary) == 0
    (store / "done").mkdir(parents=True, exist_ok=True)
    outputs = [{"key": f"out/{pid}/{f.relative_to(out).as_posix()}", "bytes": f.stat().st_size, "sha256": sha(f)}  # stream_v1's list
               for f in sorted(out.rglob("*")) if f.is_file()]
    (store / "done" / f"{pid}.json").write_text(json.dumps({"part": pid, "outputs": outputs, **stream_v1.done_record(out, COMMIT)}),
                                                encoding="utf-8")
    with open(store / "queue.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"part": pid, "files": [{"name": "part-00000.parquet", "sha256": raw_sha(name)}], "worker": "shared"}) + "\n")
    return out


@pytest.fixture
def store(tmp_path, cfg, table, dictionary):
    store = tmp_path / "store"
    for pack, tag, drop in PARTS:
        add_part(store, tmp_path / "work", cfg, table, dictionary, pack, tag, drop)
    return store


def check(store, **kw):
    return pi.check_store(store, store / "queue.jsonl", **kw)


def edit(path, change):
    d = json.loads(path.read_text(encoding="utf-8"))
    change(d)
    path.write_text(json.dumps(d), encoding="utf-8")


def part_manifest(store, pack):
    return store / "out" / part_id(pack) / "parts" / "train" / pack / "part-00000.parquet.json"


def test_a_streamed_store_balances_with_every_reason_named(store):
    r = check(store)
    assert r["ok"], r["problems"]
    a = r["parts"]["train/pk-a/part-00000.parquet"]
    assert a["rows_in"] == 4 and a["written_docs"] == 2 and a["dropped"] == {"clean:DA-E1-001": 1, "f2:dropped": 1}
    b = r["parts"]["train/pk-b/part-00000.parquet"]
    assert b["rows_in"] == 4 and b["written_docs"] == 3 and b["dropped"] == {"clean:DA-E1-001": 1}
    t = r["totals"]
    assert t["parts"] == 2 and t["shards"] == 2 and t["rows_in_equals_written_plus_dropped_plus_excluded"]
    assert r["run"]["mode"] == "store" and r["run"]["files_hashed"] and r["run"]["pins"]["f2"] == "run"
    assert r["run"]["pins"]["script_commit"] == COMMIT


def test_a_no_f2_store_balances_too(tmp_path, cfg, table, dictionary):
    store = tmp_path / "store"
    for pack, tag, _ in PARTS:
        add_part(store, tmp_path / "work", cfg, table, dictionary, pack, tag, no_f2=True)
    r = check(store)
    assert r["ok"], r["problems"]
    assert r["run"]["pins"]["f2"] == "not run by decision" and r["run"]["pins"]["f2_set_sha256"] == ""
    assert r["parts"]["train/pk-a/part-00000.parquet"]["dropped"] == {"clean:DA-E1-001": 1}


def test_a_store_that_mixes_f2_modes_fails(tmp_path, cfg, table, dictionary):
    store = tmp_path / "store"
    add_part(store, tmp_path / "work", cfg, table, dictionary, "pk-a", "a", ("a1",))
    add_part(store, tmp_path / "work", cfg, table, dictionary, "pk-b", "b", no_f2=True)
    r = check(store)
    assert not r["ok"] and any("more than one f2" in p for p in r["problems"])


def test_a_queued_part_not_done_and_an_upload_not_queued_fail(store):
    (store / "done" / f"{part_id('pk-b')}.json").unlink()
    shutil.copytree(store / "out" / part_id("pk-a"), store / "out" / "train--pk-z--part-00000")
    r = check(store)
    assert not r["ok"]
    assert f"{part_id('pk-b')}: not done" in r["problems"]
    assert "out/train--pk-z--part-00000: uploaded but not queued" in r["problems"]


def test_a_payload_bit_flip_is_caught_by_hashing_the_upload(store):
    out = store / "out" / part_id("pk-a")
    bin_path = next(out.glob("*.bin"))
    data = bytearray(bin_path.read_bytes())
    data[-1] ^= 1  # same size, same header: only the sha256 differs
    bin_path.write_bytes(bytes(data))
    assert check(store, hash_files=False)["ok"]  # the balances alone do not see it
    r = check(store)
    assert not r["ok"] and any("sha256 differs from the manifest" in p for p in r["problems"])


def test_a_changed_signature_file_is_caught(store):
    sig = next((store / "out" / part_id("pk-a") / "minhash").rglob("*.sig.npy"))
    sig.write_bytes(b"other bytes")
    r = check(store)
    assert not r["ok"] and any("signature file" in p for p in r["problems"])


def test_done_marker_counts_must_be_the_uploads(store):
    edit(store / "done" / f"{part_id('pk-a')}.json", lambda d: d["counts"].update(docs=99))
    r = check(store)
    assert not r["ok"] and any("done marker's counts" in p and "docs" in p for p in r["problems"])


def test_the_raw_sha256_must_be_the_queued_files(store):
    lines = (store / "queue.jsonl").read_text(encoding="utf-8").splitlines()
    q = json.loads(lines[0])
    q["files"][0]["sha256"] = "0" * 64
    (store / "queue.jsonl").write_text("\n".join([json.dumps(q)] + lines[1:]) + "\n", encoding="utf-8")
    r = check(store)
    assert not r["ok"] and any("raw sha256 is not one of the queue entry's files" in p for p in r["problems"])


def test_rows_that_do_not_add_up_fail(store):
    edit(part_manifest(store, "pk-a"), lambda d: d["final"].update(rows=1))
    r = check(store)
    assert not r["ok"] and any("final rows 1 != clean output_rows 3 - F2 drops 1" in p for p in r["problems"])


def test_drops_not_named_by_rule_fail(store):
    edit(part_manifest(store, "pk-b"), lambda d: d["clean"]["summary"].pop("rule_drops"))
    r = check(store)
    assert not r["ok"] and any("not named by rule" in p for p in r["problems"])


def test_a_shard_id_in_two_uploads_fails(store):
    src, dst = store / "out" / part_id("pk-a"), store / "out" / part_id("pk-b")
    for f in src.glob("pk-a-train-000000*"):
        shutil.copy(f, dst / f.name)
    shutil.copytree(src, store / "out" / "train--pk-a--part-00001")
    lines = (store / "queue.jsonl").read_text(encoding="utf-8").splitlines()
    q = json.loads(lines[0])
    q["part"] = "train--pk-a--part-00001"
    (store / "queue.jsonl").write_text("\n".join(lines + [json.dumps(q)]) + "\n", encoding="utf-8")
    shutil.copy(store / "done" / f"{part_id('pk-a')}.json", store / "done" / "train--pk-a--part-00001.json")
    r = check(store)
    assert not r["ok"] and any("is also in out/" in p for p in r["problems"])


def drop_list(path, rows_):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pack_id", "split", "part", "row_in_part", "doc_id", "reason"])
        w.writerows(rows_)
    return path


def test_the_drop_list_is_a_second_balance(store, tmp_path):
    dl = drop_list(tmp_path / "drop_list.csv", [["pk-b", "train", "pk-b/part-00000.parquet", "0", "b0", "H1"]])
    r = check(store, drop_list=dl)
    assert r["ok"], r["problems"]
    assert r["parts"]["train/pk-b/part-00000.parquet"]["served_docs"] == 2 and r["totals"]["served_docs"] == 4
    assert r["run"]["part_manifests_not_stamped"] == 2  # reconcile_drop_list.py --stamp has not run on this store
    bad = drop_list(tmp_path / "bad.csv", [["pk-a", "train", "pk-a/part-00000.parquet", "1", "a1", "H1"]])  # a1: F2 dropped it
    assert any("the loader's unmatched" in p for p in check(store, drop_list=bad)["problems"])


def test_the_cli(store, tmp_path, capsys):
    assert pi.main(["--store", str(store), "--queue", str(store / "queue.jsonl"), "--out", str(tmp_path / "rep")]) == 0
    assert json.loads((tmp_path / "rep" / "part_invariants.json").read_text(encoding="utf-8"))["ok"]
    with pytest.raises(SystemExit):
        pi.main(["--store", str(store), "--out", str(tmp_path / "rep")])
    with pytest.raises(SystemExit):
        pi.main(["--store", str(store), "--queue", str(store / "queue.jsonl"), "--run", str(tmp_path), "--out", str(tmp_path / "r")])


# --- s3_readback.py --store: every part's upload read back from S3 ---------------------------------------------------------

import s3_readback as s3r  # noqa: E402

PREFIX = "s3://made-up-bucket/corpus/shared/run"


class FakeS3:
    """get_object over an in-memory bucket holding a store's files, as boto3's client returns them."""
    def __init__(self, store):
        self.objects = {("made-up-bucket", f"corpus/shared/run/{p.relative_to(store).as_posix()}"): p.read_bytes()
                        for p in store.rglob("*") if p.is_file()}

    def put_object(self, Bucket, Key, Body, ChecksumSHA256=None):
        import base64
        import hashlib
        assert ChecksumSHA256 is None or base64.b64decode(ChecksumSHA256) == hashlib.sha256(Body).digest()
        self.objects[(Bucket, Key)] = Body
        self.put = getattr(self, "put", []) + [Key]

    def get_object(self, Bucket, Key):
        if (Bucket, Key) not in self.objects:
            raise FileNotFoundError(f"NoSuchKey {Key}")
        data = self.objects[(Bucket, Key)]
        return {"Body": type("Body", (), {"iter_chunks": lambda self, n: (data[i:i + n] for i in range(0, len(data), n)),
                                          "read": lambda self: data})()}


def test_the_store_reads_back_part_by_part(store):
    r = s3r.verify_store(store, store / "queue.jsonl", PREFIX, client=FakeS3(store))
    assert r["verified"] and r["problems"] == [] and r["queue_parts"] == 2 and r["raw_deletion_allowed"] is False
    assert r["counts"]["parts"] == 2 and r["counts"]["failed"] == 0 and r["counts"]["ok"] == r["counts"]["objects"]
    assert all(o["key"].startswith("corpus/shared/run/out/") or o["key"].startswith("corpus/shared/run/done/") for o in r["objects"])


def test_a_changed_object_in_s3_is_not_verified(store):
    s3 = FakeS3(store)
    key = next(k for k in s3.objects if k[1].endswith(".bin"))
    s3.objects[key] = s3.objects[key][:-1] + bytes([s3.objects[key][-1] ^ 1])
    r = s3r.verify_store(store, store / "queue.jsonl", PREFIX, client=s3)
    assert not r["verified"] and any(key[1] in p for p in r["problems"])


def test_a_part_missing_from_s3_is_not_verified(store):
    s3 = FakeS3(store)
    s3.objects = {k: v for k, v in s3.objects.items() if f"/out/{part_id('pk-b')}/" not in k[1]}
    r = s3r.verify_store(store, store / "queue.jsonl", PREFIX, client=s3)
    assert not r["verified"] and any(f"/out/{part_id('pk-b')}/" in p for p in r["problems"])


def test_the_store_cli_dry_run(store, tmp_path):
    out = tmp_path / "receipt.json"
    assert s3r.main(["--store", str(store), "--queue", str(store / "queue.jsonl"), "--s3", PREFIX, "--out", str(out), "--dry-run"]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["mode"] == "store"
    with pytest.raises(SystemExit):
        s3r.main(["--store", str(store), "--queue", str(store / "queue.jsonl"), "--out", str(out)])


def test_the_store_reads_back_from_s3_through_boto3(store, monkeypatch):
    """The real client path (boto3, streamed get_object) against moto's S3, where moto is installed (as in T07's CI, #1404)."""
    moto = pytest.importorskip("moto")
    boto3 = pytest.importorskip("boto3")
    for k, v in (("AWS_ACCESS_KEY_ID", "testing"), ("AWS_SECRET_ACCESS_KEY", "testing"), ("AWS_DEFAULT_REGION", "us-east-1")):
        monkeypatch.setenv(k, v)  # moto's made-up credentials
    with moto.mock_aws():
        s3 = boto3.client("s3", region_name="us-east-1")
        s3.create_bucket(Bucket="made-up-bucket")
        for p in store.rglob("*"):
            if p.is_file():
                s3.upload_file(str(p), "made-up-bucket", f"corpus/shared/run/{p.relative_to(store).as_posix()}")
        r = s3r.verify_store(store, store / "queue.jsonl", PREFIX)
        assert r["verified"] and r["counts"]["failed"] == 0 and r["counts"]["ok"] == r["counts"]["objects"] > 0
        s3.put_object(Bucket="made-up-bucket", Key=f"corpus/shared/run/out/{part_id('pk-a')}/pk-a-train-000000.idx.npy", Body=b"x")
        assert not s3r.verify_store(store, store / "queue.jsonl", PREFIX)["verified"]



# --- review of #1445 (patilvijay23) -----------------------------------------------------------------------------------------

def done_path(store, pack):
    return store / "done" / f"{part_id(pack)}.json"


@pytest.mark.parametrize("pin, value", [("tokenizer_sha256", None), ("cleaner_sha256", "x"), ("script_commit", "a" * 39),
                                        ("f2_set_sha256", "")])
def test_point_1_a_missing_or_malformed_pin_fails(store, pin, value):
    edit(done_path(store, "pk-a"), lambda d: d["pins"].pop(pin) if value is None else d["pins"].update({pin: value}))
    r = check(store)
    assert not r["ok"] and any(f"pin {pin} is missing or malformed" in p for p in r["problems"])


def test_point_1_a_pin_the_manifests_do_not_record_fails_even_when_every_marker_agrees(store):
    for pack in ("pk-a", "pk-b"):
        edit(done_path(store, pack), lambda d: d["pins"].update(cleaner_config_sha256="e" * 64))
    r = check(store)
    assert not r["ok"] and not any("more than one" in p for p in r["problems"])
    assert sum("pin cleaner_config_sha256" in p and "not what the uploaded manifests record" in p for p in r["problems"]) == 2


def test_point_1_a_consistently_wrong_run_is_caught_by_the_approved_pins(store, cfg, tmp_path):
    good = pi.expected_pins(run_of_record=cfg.parent.parent)
    assert check(store, expect=good)["ok"] and good["cleaner_config_sha256"] == sha(cfg)
    wrong = tmp_path / "pins.json"
    wrong.write_text(json.dumps({"tokenizer_sha256": "e" * 64}), encoding="utf-8")
    r = check(store, expect=pi.expected_pins(wrong))
    assert not r["ok"] and sum("not the approved run's" in p for p in r["problems"]) == 2
    assert r["run"]["expected_pins"] == {"tokenizer_sha256": "e" * 64}
    wrong.write_text(json.dumps({"cleaner_sha256": "e" * 64}), encoding="utf-8")
    with pytest.raises(SystemExit, match="not the run of record's"):
        pi.expected_pins(wrong, cfg.parent.parent)


def test_point_3_drop_list_rows_of_a_part_with_no_written_document_fail(tmp_path, cfg, table, dictionary):
    store = tmp_path / "store"
    add_part(store, tmp_path / "work", cfg, table, dictionary, "pk-a", "a")
    special = [{"doc_id": "z0", "text": "<|endoftext|>", "url": "", "lang_label": "en", "pack_id": "pk-b"}]
    add_part(store, tmp_path / "work", cfg, table, dictionary, "pk-b", "z", docs=special)
    assert check(store)["parts"]["train/pk-b/part-00000.parquet"]["written_docs"] == 0
    dl = drop_list(tmp_path / "dl.csv", [["pk-b", "train", "pk-b/part-00000.parquet", "0", "z0", "H1"]])
    r = check(store, drop_list=dl)
    assert not r["ok"] and any("no written document" in p for p in r["problems"])


def stamp(store, dl, packs=("pk-a", "pk-b")):
    for pack in packs:
        edit(part_manifest(store, pack), lambda d: d.update(drop_list={"sha256": sha(dl), "status": "applied"}))


def test_point_3_pre_reconcile_and_post_stamp_checks(store, tmp_path):
    dl = drop_list(tmp_path / "dl.csv", [["pk-b", "train", "pk-b/part-00000.parquet", "0", "b0", "H1"]])
    r = check(store, drop_list=dl)
    assert r["ok"] and r["run"]["drop_list_check"] == "pre-reconcile"
    r = check(store, drop_list=dl, stamped_list=True)
    assert not r["ok"] and sum("after the reconcile stamp" in p for p in r["problems"]) == 2
    stamp(store, dl, ("pk-a",))
    assert sum("after the reconcile stamp" in p for p in check(store, drop_list=dl, stamped_list=True)["problems"]) == 1
    stamp(store, dl)
    r = check(store, drop_list=dl, stamped_list=True)
    assert r["ok"] and r["run"]["drop_list_check"] == "post-stamp" and r["run"]["part_manifests_stamped_with_this_list"] == 2
    other = drop_list(tmp_path / "other.csv", [["pk-b", "train", "pk-b/part-00000.parquet", "1", "b1", "H1"]])
    assert any("names another drop list" in p for p in check(store, drop_list=other)["problems"])


def test_point_2_the_read_back_covers_part_manifests_signatures_and_the_done_marker(store):
    r = s3r.verify_store(store, store / "queue.jsonl", PREFIX, client=FakeS3(store))
    files = {o["file"] for o in r["objects"]}
    assert r["verified"] and r["counts"]["parts"] == 2
    for pid, pack in ((part_id("pk-a"), "pk-a"), (part_id("pk-b"), "pk-b")):
        assert f"done/{pid}.json" in files and f"out/{pid}/parts/train/{pack}/part-00000.parquet.json" in files
        assert any(f.startswith(f"out/{pid}/minhash/") and f.endswith(".sig.npy") for f in files)
        assert files >= {o["key"] for o in json.loads(done_path(store, pack).read_text(encoding="utf-8"))["outputs"]}


def stamped_key(store, pack):
    """The stamped copy's key under PREFIX: <committed folder>/stamped/<drop list sha256>/parts/... (#1588 review)."""
    dl_sha = json.loads(part_manifest(store, pack).read_text(encoding="utf-8"))["drop_list"]["sha256"]
    return f"corpus/shared/run/out/{part_id(pack)}/stamped/{dl_sha}/parts/train/{pack}/part-00000.parquet.json"


def test_point_2_a_restamped_part_manifest_reads_back_once_it_is_synced_up(store, tmp_path):
    dl = drop_list(tmp_path / "dl.csv", [["pk-b", "train", "pk-b/part-00000.parquet", "0", "b0", "H1"]])
    s3 = FakeS3(store)   # S3 as the workers uploaded it
    stamp(store, dl, ("pk-b",))
    r = s3r.verify_store(store, store / "queue.jsonl", PREFIX, client=s3)  # stamped here, not synced up
    assert not r["verified"] and r["counts"]["restamped"] == 1
    r = s3r.verify_store(store, store / "queue.jsonl", PREFIX, client=s3, sync=True)
    assert r["verified"] and r["counts"]["restamped"] == 1


def test_point_2_the_upload_list_must_hold_every_local_file_and_be_there(store):
    out = store / "out" / part_id("pk-a")
    (out / "extra.json").write_text("{}", encoding="utf-8")
    r = s3r.verify_store(store, store / "queue.jsonl", PREFIX, client=FakeS3(store))
    assert not r["verified"] and any("not on the done marker's upload list" in p for p in r["problems"])
    (out / "extra.json").unlink()
    edit(done_path(store, "pk-b"), lambda d: d.pop("outputs"))
    r = s3r.verify_store(store, store / "queue.jsonl", PREFIX, client=FakeS3(store))
    assert not r["verified"] and any("has no upload list" in p for p in r["problems"])


def test_point_2_an_upload_list_that_disagrees_with_a_manifest_fails(store):
    def change(d):
        o = next(o for o in d["outputs"] if o["key"].endswith(".sig.npy"))
        o["sha256"] = "0" * 64
    edit(done_path(store, "pk-a"), change)
    r = s3r.verify_store(store, store / "queue.jsonl", PREFIX, client=FakeS3(store))
    assert not r["verified"] and any("is not the upload list's" in p or "not the manifest's" in p for p in r["problems"])



# --- --sync-stamped: the stamped part manifests go back up, then everything is read back (#1546 review) -------------------

def test_sync_uploads_only_the_stamped_manifests_then_reads_everything_back(store, tmp_path):
    dl = drop_list(tmp_path / "dl.csv", [["pk-b", "train", "pk-b/part-00000.parquet", "0", "b0", "H1"]])
    s3 = FakeS3(store)  # S3 as the workers uploaded it, before the stamp
    stamp(store, dl)
    assert not s3r.verify_store(store, store / "queue.jsonl", PREFIX, client=s3)["verified"]  # not synced yet
    r = s3r.verify_store(store, store / "queue.jsonl", PREFIX, client=s3, sync=True)
    assert r["verified"] and r["counts"]["synced"] == 2 == r["counts"]["restamped"]
    assert sorted(s3.put) == sorted(stamped_key(store, p) for p in ("pk-a", "pk-b"))   # new keys: no committed object is overwritten
    assert [o["sha256"] for o in r["sync"]["objects"]] == [sha(part_manifest(store, p)) for p in ("pk-a", "pk-b")]


def test_sync_leaves_a_changed_manifest_that_is_not_stamped(store):
    edit(part_manifest(store, "pk-a"), lambda d: d.update(note="changed by hand"))
    s3 = FakeS3(store)
    s3.objects = {k: v for k, v in s3.objects.items()}  # S3 has the changed bytes too; the upload list does not
    r = s3r.verify_store(store, store / "queue.jsonl", PREFIX, client=s3, sync=True)
    assert r["counts"]["synced"] == 0 and not getattr(s3, "put", []) and not r["verified"]
    assert any("is not the upload list's" in p for p in r["problems"])


def test_sync_with_dry_run_only_lists_what_it_would_upload(store, tmp_path):
    dl = drop_list(tmp_path / "dl.csv", [["pk-b", "train", "pk-b/part-00000.parquet", "0", "b0", "H1"]])
    stamp(store, dl, ("pk-b",))
    r = s3r.verify_store(store, store / "queue.jsonl", PREFIX, dry_run=True, sync=True)
    assert r["sync"]["objects"] == [{"key": stamped_key(store, "pk-b")[len("corpus/shared/run/"):],
                                     "manifest": f"out/{part_id('pk-b')}/parts/train/pk-b/part-00000.parquet.json", "would_sync": True}]
    assert r["counts"]["synced"] == 1 and r["verified"] is False


def test_sync_through_boto3_against_moto(store, tmp_path, monkeypatch):
    moto = pytest.importorskip("moto")
    boto3 = pytest.importorskip("boto3")
    for k, v in (("AWS_ACCESS_KEY_ID", "testing"), ("AWS_SECRET_ACCESS_KEY", "testing"), ("AWS_DEFAULT_REGION", "us-east-1")):
        monkeypatch.setenv(k, v)  # moto's made-up credentials
    dl = drop_list(tmp_path / "dl.csv", [["pk-b", "train", "pk-b/part-00000.parquet", "0", "b0", "H1"]])
    with moto.mock_aws():
        c = boto3.client("s3", region_name="us-east-1")
        c.create_bucket(Bucket="made-up-bucket")
        for p in store.rglob("*"):
            if p.is_file():
                c.upload_file(str(p), "made-up-bucket", f"corpus/shared/run/{p.relative_to(store).as_posix()}")
        stamp(store, dl)
        r = s3r.verify_store(store, store / "queue.jsonl", PREFIX, sync=True)
        assert r["verified"] and r["counts"]["synced"] == 2 == r["counts"]["restamped"]


# --- the raw link when a stage changed the queued file --------------------------------------------------------------------
# hub_to_part_v1 converts the downloaded Hub file and stream_v1 extracts a sub-part's row groups: the cleaner reads a new
# file, so the part manifest's raw sha256 is that file's, and the claim it was cleaned against links it to the queue entry.

HUB = "https://huggingface.co/datasets/HuggingFaceFW/fineweb-2/resolve/af9c13333eb981300149d5ca60a8e9d659b276b9/data/san_Deva/train/000_00000.parquet"


def requeue(store, pack, change):
    """Rewrite pack's queue line: change(entry, its one file)."""
    lines = [json.loads(x) for x in (store / "queue.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    for q in lines:
        if q["part"] == part_id(pack):
            change(q, q["files"][0])
    (store / "queue.jsonl").write_text("".join(json.dumps(q) + "\n" for q in lines), encoding="utf-8")


def converted(store, pack, rows=4, row_groups=None, revision="af9c13333eb981300149d5ca60a8e9d659b276b9", hub_path=None):
    """pk's part as hub_to_part_v1 makes it: the queue holds the Hub file (another sha256), the part manifest the claim
    of the converted file (the claim keys provenance.py keeps, as in a real hub_to_part_v1 part manifest)."""
    def q_change(q, f):
        f.update(sha256="4" * 64, url=HUB, bytes=88005869)
        if row_groups:
            f.update(row_groups=row_groups, rows=rows)
    requeue(store, pack, q_change)

    def m_change(d):
        d["clean"]["claim"] = {"schema": "part-claim-v1", "part": f"train/{pack}/part-000_00000.parquet",
                               "sha256": d["raw_input"]["sha256"], "bytes": 135603692, "rows": rows, "source_rows": rows,
                               "hub_id": "HuggingFaceFW/fineweb-2", "revision": revision, "filtered_rows": 0, "repeated_rows": 0,
                               "settings": {"converter": "hub_to_part_v1", "row_groups": row_groups,
                                            "hub_path": hub_path or "data/san_Deva/train/000_00000.parquet"}}
    edit(part_manifest(store, pack), m_change)


def raw_problems(r):
    return [p for p in r["problems"] if "raw sha256" in p]


def test_a_converted_part_is_linked_by_its_converters_claim(store):
    converted(store, "pk-a")
    r = check(store)
    assert r["ok"], r["problems"]
    assert r["parts"]["train/pk-a/part-00000.parquet"]["raw_link"] == "converter claim"
    assert r["parts"]["train/pk-b/part-00000.parquet"]["raw_link"] == "queue sha256"


@pytest.mark.parametrize("kw, named", [({"revision": "b" * 40}, "revision"),
                                       ({"hub_path": "data/hin_Deva/train/000_00000.parquet"}, "hub_path")])
def test_a_converters_claim_of_another_file_fails(store, kw, named):
    converted(store, "pk-a", **kw)
    r = check(store)
    assert not r["ok"] and len(raw_problems(r)) == 1 and named in raw_problems(r)[0], r["problems"]
    assert "its claim does not name that file" in raw_problems(r)[0]


def test_a_converted_sub_part_needs_the_queues_row_groups_and_rows(store):
    converted(store, "pk-a", row_groups=[0, 3])
    assert check(store)["ok"]
    requeue(store, "pk-a", lambda q, f: f.update(rows=9))
    r = check(store)
    assert not r["ok"] and "4 rows, the queue's 9" in raw_problems(r)[0]
    requeue(store, "pk-a", lambda q, f: f.update(rows=4, row_groups=[4, 7]))
    r = check(store)
    assert not r["ok"] and "row groups [0, 3], the queue's [4, 7]" in raw_problems(r)[0]


def test_stream_v1s_own_claim_of_a_sub_part_is_linked_by_its_part_name(store):
    def m_change(d):
        d["clean"]["claim"] = {"schema": "part-claim-v1", "part": "train/pk-a/file__rg0000-0003.parquet",
                               "sha256": d["raw_input"]["sha256"], "bytes": 1000, "rows": 4}
    edit(part_manifest(store, "pk-a"), m_change)
    requeue(store, "pk-a", lambda q, f: (q.update(split="train", pack="pk-a", claim_file="file__rg0000-0003.parquet"),
                                         f.update(sha256="4" * 64, row_groups=[0, 3], rows=4)))
    r = check(store)
    assert r["ok"], r["problems"]
    assert r["parts"]["train/pk-a/part-00000.parquet"]["raw_link"] == "sub-part claim"
    requeue(store, "pk-a", lambda q, f: q.update(claim_file="other__rg0000-0003.parquet"))
    assert "part 'train/pk-a/file__rg0000-0003.parquet', the entry's 'train/pk-a/other__rg0000-0003.parquet'" in raw_problems(check(store))[0]
    requeue(store, "pk-a", lambda q, f: (q.update(claim_file="file__rg0000-0003.parquet"), f.pop("row_groups")))
    assert "the queued file is whole" in raw_problems(check(store))[0]


def test_a_piece_is_linked_by_the_queued_files_sha256(store):
    edit(part_manifest(store, "pk-a"), lambda d: d["clean"].update(claim={
        "schema": "part-claim-v1", "part": "train/pk-a/part-00000.parquet", "sha256": d["raw_input"]["sha256"], "rows": 4,
        "piece": {"file_sha256": "4" * 64, "start": 0, "end": 100}}))
    requeue(store, "pk-a", lambda q, f: f.update(sha256="4" * 64, piece_index=0))
    r = check(store)
    assert r["ok"], r["problems"]
    assert r["parts"]["train/pk-a/part-00000.parquet"]["raw_link"] == "piece file_sha256"


def sa_fw2_part():
    """(part manifest, queue entry) of a real ind-sa-fw2 part made by hub_to_part_v1 on main 0863fad3."""
    m = {"raw_input": {"part": "train/ind-sa-fw2/part-000_00000.parquet",
                       "sha256": "f921444314d0287ba8abd187ec8f8dde4a48ba43a23435220163b6f2f090901a"},
         "clean": {"claim": {"bytes": 135603692, "filtered_rows": 0, "hub_id": "HuggingFaceFW/fineweb-2",
                             "part": "train/ind-sa-fw2/part-000_00000.parquet", "repeated_rows": 0,
                             "revision": "af9c13333eb981300149d5ca60a8e9d659b276b9", "rows": 21453, "schema": "part-claim-v1",
                             "settings": {"converter": "hub_to_part_v1", "hub_path": "data/san_Deva/train/000_00000.parquet",
                                          "row_groups": None},
                             "sha256": "f921444314d0287ba8abd187ec8f8dde4a48ba43a23435220163b6f2f090901a", "source_rows": 21453}}}
    q = {"part": "ind-sa-fw2--data__san_Deva__train__000_00000.parquet", "pack": "ind-sa-fw2", "split": "train",
         "claim_file": "data__san_Deva__train__000_00000.parquet",
         "files": [{"name": "000_00000.parquet", "url": HUB, "bytes": 88005869,
                    "sha256": "4faaa6415db18902d18a0627d59babb158e13b7b3f2baf00c3497b9dc78cb6c7"}]}
    return m, q


def test_a_real_hub_to_part_manifest_links_to_its_queue_line():
    """A real ind-sa-fw2 part made by hub_to_part_v1 on main 0863fad3 and its queue line, which failed the old check."""
    m, q = sa_fw2_part()
    assert pi.raw_link(m, q) == ("converter claim", None)
    q["files"][0]["url"] = HUB.replace("af9c1333", "00001333")
    assert pi.raw_link(m, q)[0] is None


# --- the raw link of a stream piece (make_stream_queue.py: "files": [] and a "stream" record) ------------------------------
# The IndicCorpV2 packs are queued as one byte stream per pack; the part stage, txt_to_part.py, fetches its piece's own range,
# so the queue entry names no file. The cleaner keeps the claim's part, sha256, rows and piece_sha256 (clean_job.claimed), and
# the part is linked to its entry by the part name txt_to_part.py gives the piece. Found by running ind-brx-indiccorp end to
# end at 9e6c2f54 (#2343): its finish failed store_check with "(0 files queued)".

PIECE_SHA = "5" * 64
FINEMATH = ("https://huggingface.co/datasets/HuggingFaceTB/finemath/resolve/e92b25a616738fe95dc186b64dfb19f9c8525594/"
            "finemath-4plus/train-00000-of-00064.parquet")


def stream_modules():
    """make_stream_queue.py (Data B: the stream queue's own builder) and txt_to_part.py (KE2: the stream part stage)."""
    sys.path.insert(0, str(HERE.parents[2] / "02-data-b" / "pipeline" / "run"))
    import make_stream_queue  # noqa: E402  (puts teams/04-ke2/txt_pieces on sys.path)
    import txt_to_part  # noqa: E402
    return make_stream_queue, txt_to_part


def piece_claim(txt_to_part, q, raw="6" * 64, rows=4):
    """The claim of q's piece as it reaches the part manifest: txt_to_part.py's part name and piece_sha256, the keys
    clean_job.claimed keeps (part, sha256, bytes, rows)."""
    pack, path, index = txt_to_part.parse_part(q["part"])
    return {"schema": "part-claim-v1", "part": f"{txt_to_part.SPLIT}/{pack}/part-{Path(path).stem}-p{index:05d}.parquet",
            "sha256": raw, "bytes": 1000, "rows": rows, "piece_sha256": PIECE_SHA}


def manifest_of(claim):
    return {"raw_input": {"sha256": claim["sha256"]}, "clean": {"claim": claim}}


def restream(store, pack, piece_id):
    """Make pack's queue line a stream entry for piece_id, as make_stream_queue.py writes one (the store keeps its part id)."""
    lines = [json.loads(x) for x in (store / "queue.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    for q in lines:
        if q["part"] == part_id(pack):
            q.update(files=[], pack=pack, claim_file=piece_id, stream={"index": 0, "of": 1, "piece_bytes": 128000000})
    (store / "queue.jsonl").write_text("".join(json.dumps(q) + "\n" for q in lines), encoding="utf-8")


def stream_problems(r):
    return [p for p in r["problems"] if "stream piece" in p]


def test_a_stream_piece_passes_the_store_check_by_its_part_name(store):
    piece = "pk-a--data__pk.txt--p00000"
    restream(store, "pk-a", piece)
    r = check(store)
    assert not r["ok"] and "no claim that names the piece" in stream_problems(r)[0]  # the stand-in part has no claim yet
    claim = {"schema": "part-claim-v1", "part": "train/pk-a/part-pk-p00000.parquet", "bytes": 1000, "rows": 4, "piece_sha256": PIECE_SHA}
    edit(part_manifest(store, "pk-a"), lambda d: d["clean"].update(claim=dict(claim, sha256=d["raw_input"]["sha256"])))
    r = check(store)
    assert r["ok"], r["problems"]
    assert r["parts"]["train/pk-a/part-00000.parquet"]["raw_link"] == "stream piece claim"
    assert r["parts"]["train/pk-b/part-00000.parquet"]["raw_link"] == "queue sha256"
    restream(store, "pk-a", "pk-a--data__pk.txt--p00001")  # the claim is of piece 0, the entry of piece 1
    assert "part 'train/pk-a/part-pk-p00000.parquet', the piece's 'train/pk-a/part-pk-p00001.parquet'" in stream_problems(check(store))[0]
    restream(store, "pk-a", piece)
    edit(part_manifest(store, "pk-a"), lambda d: d["clean"]["claim"].pop("piece_sha256"))
    assert "no piece_sha256" in stream_problems(check(store))[0]


@pytest.mark.parametrize("pack", ["ind-as-indiccorp", "ind-brx-indiccorp", "ind-doi-indiccorp", "ind-gom-indiccorp",
                                  "ind-hi-indiccorp", "ind-mai-indiccorp", "ind-ne-indiccorp", "ind-pa-indiccorp"])
def test_every_piece_of_the_eight_indiccorp_packs_links_through_the_stream_path(pack):
    """The real queue entries of each IndicCorpV2 pack (make_stream_queue.py over the pinned source list, every piece), each
    with its piece's claim: all link, and none links to the next piece's entry."""
    msq, txt_to_part = stream_modules()
    assert msq.is_stream_pack(pack)
    entries = msq.stream_parts(pack, txt_to_part.SOURCE_FILES, "shared")[0]
    assert entries and all(q["files"] == [] and q["stream"]["of"] == len(entries) for q in entries)
    for q, nxt in zip(entries, entries[1:] + entries[:1]):
        m = manifest_of(piece_claim(txt_to_part, q))
        assert pi.raw_link(m, q) == ("stream piece claim", None), q["part"]
        if nxt is not q:
            assert pi.raw_link(m, nxt)[0] is None, (q["part"], nxt["part"])


def test_the_converters_own_claim_links_to_the_queue_entry_across_a_file_joint(tmp_path):
    """txt_to_part.convert and clean_job.claimed for real, on a made-up two-file pack in small pieces: every piece's
    recorded claim links to make_stream_queue.py's entry, also the pieces of the second file (stream index != piece index)."""
    msq, txt_to_part = stream_modules()
    import clean_job  # noqa: E402  (teams/01-data-a/pipeline: what the cleaner keeps of a claim)
    src, files, rows = tmp_path / "src", [], []
    src.mkdir()
    for name, n in (("hi-1.txt", 30), ("hi-2.txt", 20)):
        data = "".join(f"line {name} {k} {'x' * (k % 7)}\n" for k in range(n)).encode()
        (src / name).write_bytes(data)
        rows.append({"lane": "indic", "pack_id": "ind-xx-indiccorp", "hub_id": "ai4bharat/IndicCorpV2", "revision": "2" * 40,
                     "path": f"data/{name}", "bytes": len(data), "sha256": sha(src / name), "url": ""})
    source_list = tmp_path / "source_list.csv"
    with open(source_list, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    entries = msq.stream_parts("ind-xx-indiccorp", source_list, "shared", piece_bytes=256)[0]
    assert len({txt_to_part.parse_part(q["part"])[1] for q in entries}) == 2
    assert any(txt_to_part.parse_part(q["part"])[2] != q["stream"]["index"] for q in entries)  # second-file pieces
    for q in entries:
        out = tmp_path / "out" / q["part"]
        txt_to_part.convert(q["part"], out, in_dir=src, source_list=source_list, piece_bytes=256)
        kept = clean_job.claimed(out / "claim.json")[1]
        assert pi.raw_link(manifest_of(kept), q) == ("stream piece claim", None), q["part"]


def test_the_three_converters_link_side_by_side_and_never_by_another_ones_claim():
    """hub_to_part_v1 (a real ind-sa-fw2 part), general_to_part_v1 (a math-finemath row-group sub-part) and the stream
    converter (txt_to_part, the real first ind-brx-indiccorp entry) in one test: each links by its own path, and a claim
    put against another converter's entry does not link."""
    msq, txt_to_part = stream_modules()
    hub = sa_fw2_part()
    fine_claim = {"schema": "part-claim-v1", "part": "train/math-finemath/part-train-00000-of-00064.parquet", "sha256": "7" * 64,
                  "bytes": 98000000, "rows": 50210, "source_rows": 50210, "filtered_rows": 0, "repeated_rows": 0,
                  "hub_id": "HuggingFaceTB/finemath", "revision": "e92b25a616738fe95dc186b64dfb19f9c8525594",
                  "settings": {"format": ".parquet", "split": "train", "text_column": "text", "id_column": "-", "lang_label": "en"}}
    fine = (manifest_of(fine_claim),
            {"part": "math-finemath--finemath-4plus__train-00000-of-00064.parquet--rg0000-0047", "pack": "math-finemath",
             "split": "train", "claim_file": "finemath-4plus__train-00000-of-00064.parquet--rg0000-0047",
             "files": [{"name": "train-00000-of-00064.parquet", "url": FINEMATH, "bytes": 287370835, "sha256": "8" * 64,
                        "row_groups": [0, 47], "rows": 50210}]})
    brx_q = msq.stream_parts("ind-brx-indiccorp", txt_to_part.SOURCE_FILES, "shared")[0][0]
    brx = (manifest_of(piece_claim(txt_to_part, brx_q)), brx_q)
    cases = {"converter claim (hub_to_part_v1)": hub, "converter claim (general_to_part_v1)": fine, "stream piece claim": brx}
    for name, (m, q) in cases.items():
        assert pi.raw_link(m, q) == (name.split(" (")[0], None), name
    for (a, (m, _)), (b, (_, q)) in ((x, y) for x in cases.items() for y in cases.items() if x[0] != y[0]):
        assert pi.raw_link(m, q)[0] is None, f"the {a} part linked to the {b} entry"


# --- Team 1 tasks 5 and 6 (14 Dec 2026): one dictionary, one encoder and one code commit per run ----------------------------

D1, D2, E1, E2 = "d" * 64, "c" * 64, "b" * 64, "9" * 64


def dictionary_part(store, pack, dictionary_sha256, encoder_sha256):
    """Make one part's upload a dictionary-mode one, as run_shards.py --dictionary records it: the shard and part manifests
    name the dictionary, the part manifest the encoder, and the done marker carries both (stream_v1.done_record)."""
    up = store / "out" / part_id(pack)
    for m in up.glob("*.json"):
        if m.name not in ("shards_summary.json", "cleaning_pipeline.json") and not m.name.endswith(".quality_report.json"):
            edit(m, lambda d: d.update(dictionary_sha256=dictionary_sha256))
    edit(part_manifest(store, pack), lambda d: d.update(dictionary_sha256=dictionary_sha256, encoder_sha256=encoder_sha256))
    edit(done_path(store, pack), lambda d: d["pins"].update(dictionary_sha256=dictionary_sha256, encoder_sha256=encoder_sha256))


def test_a_dictionary_mode_store_with_one_dictionary_and_one_encoder_passes(store):
    for pack in ("pk-a", "pk-b"):
        dictionary_part(store, pack, D1, E1)
    r = check(store)
    assert r["ok"], r["problems"]
    assert r["run"]["pins"]["dictionary_sha256"] == D1 and r["run"]["pins"]["encoder_sha256"] == E1


def test_a_p1536_store_reports_no_dictionary_pins(store):
    r = check(store)
    assert r["ok"], r["problems"]
    assert "dictionary_sha256" not in r["run"]["pins"] and "encoder_sha256" not in r["run"]["pins"]


@pytest.mark.parametrize("pin, b_pins", [("dictionary_sha256", (D2, E1)), ("encoder_sha256", (D1, E2))])
def test_parts_made_with_two_dictionaries_or_two_encoders_fail(store, pin, b_pins):
    dictionary_part(store, "pk-a", D1, E1)
    dictionary_part(store, "pk-b", *b_pins)
    r = check(store)
    assert not r["ok"] and any(f"more than one {pin}" in p for p in r["problems"])


def test_a_dictionary_part_beside_a_p1536_part_fails(store):
    dictionary_part(store, "pk-a", D1, E1)
    r = check(store)
    assert not r["ok"] and any("more than one dictionary_sha256" in p for p in r["problems"])


def test_parts_from_two_code_commits_are_listed_and_fail_only_against_the_approved_commit(store, tmp_path):
    edit(done_path(store, "pk-b"), lambda d: d["pins"].update(script_commit="b" * 40))
    r = check(store)  # a worker restarted after a pull: its own HEAD, reported, not a failure by itself
    assert r["ok"], r["problems"]
    assert r["run"]["pins"]["script_commit"] == [COMMIT, "b" * 40]
    pins = tmp_path / "pins.json"
    pins.write_text(json.dumps({"script_commit": COMMIT}), encoding="utf-8")
    r = check(store, expect=pi.expected_pins(pins))
    assert not r["ok"] and [p for p in r["problems"] if "not the approved run's" in p] == \
        [f"train/pk-b/part-00000.parquet: pin script_commit {'b' * 40!r} is not the approved run's {COMMIT!r}"]


def test_a_dictionary_pin_the_manifests_do_not_record_fails(store):
    for pack in ("pk-a", "pk-b"):
        edit(done_path(store, pack), lambda d: d["pins"].update(dictionary_sha256=D1))
    r = check(store)
    assert not r["ok"] and not any("more than one" in p for p in r["problems"])
    assert sum("pin dictionary_sha256" in p and "not what the uploaded manifests record" in p for p in r["problems"]) == 2


def test_a_malformed_encoder_pin_fails(store):
    for pack in ("pk-a", "pk-b"):
        dictionary_part(store, pack, D1, "x")
    r = check(store)
    assert not r["ok"] and any("pin encoder_sha256 is missing or malformed" in p for p in r["problems"])


def test_the_approved_pins_may_name_the_dictionary_and_the_encoder(store, tmp_path):
    for pack in ("pk-a", "pk-b"):
        dictionary_part(store, pack, D1, E1)
    pins = tmp_path / "pins.json"
    pins.write_text(json.dumps({"dictionary_sha256": D1, "encoder_sha256": E1}), encoding="utf-8")
    assert check(store, expect=pi.expected_pins(pins))["ok"]
    pins.write_text(json.dumps({"dictionary_sha256": D2}), encoding="utf-8")
    r = check(store, expect=pi.expected_pins(pins))
    assert not r["ok"] and sum("not the approved run's" in p for p in r["problems"]) == 2
