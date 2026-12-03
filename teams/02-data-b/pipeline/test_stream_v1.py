#!/usr/bin/env python3
"""test_stream_v1.py - CPU tests of stream_v1.py and check_shard_v1.py on tiny shards in a temporary folder (no network,
no AWS). Run from this folder:
    python3 test_stream_v1.py
"""
import base64
import csv
import hashlib
import io
import json
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check_shard_v1 as cs  # noqa: E402
import stream_v1 as sv  # noqa: E402

EOS = 130822
CHECK = [{"name": "check", "cmd": ["{python}", "-I", "{here}/check_shard_v1.py", "--in", "{in}", "--out", "{out}"]}]


def write_shard(folder, sid, docs):
    """A shard-v1 shard of documents (lists of ids; EOS added): <sid>.json, .bin, .idx.npy."""
    toks = [t for d in docs for t in d + [EOS]]
    hdr = np.zeros(256, dtype="<i4")
    hdr[:3] = (cs.MAGIC, cs.VERSION, len(toks))
    (folder / f"{sid}.bin").write_bytes(hdr.tobytes() + np.array(toks, dtype="<u4").tobytes())
    np.save(folder / f"{sid}.idx.npy", np.cumsum([0] + [len(d) + 1 for d in docs]).astype(np.int64))
    m = {"shard_id": sid, "pack_id": sid.rsplit("-", 2)[0], "split": "train", "token_count": len(toks),
         "doc_count": len(docs), "eos_token_id": EOS, "payload_uri": f"{sid}.bin", "index_uri": f"{sid}.idx.npy",
         "payload_sha256": sv.sha256_file(folder / f"{sid}.bin"),
         "index_sha256": sv.sha256_file(folder / f"{sid}.idx.npy")}
    (folder / f"{sid}.json").write_text(json.dumps(m), encoding="utf-8")


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        src = self.tmp / "src"
        (src / "shards").mkdir(parents=True)
        for i in range(3):
            write_shard(src / "shards", f"ind-xx-fw2-train-{i:06d}", [[5, 6, 7], [8] * (i + 1)])
        lines = [f"{sv.sha256_file(p)}  shards/{p.name}" for p in sorted((src / "shards").iterdir())]
        (src / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
        self.parts = sv.queue_from_sha256sums(src)
        self.queue = self.tmp / "queue.jsonl"
        self.write_queue(self.parts)
        self.store = sv.LocalStore(self.tmp / "store")
        self.work = self.tmp / "work"
        self.events = []

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def write_queue(self, parts):
        self.queue.write_text("".join(json.dumps(p) + "\n" for p in parts), encoding="utf-8")

    def run_once(self, **kw):
        kw.setdefault("idle_shutdown", 0)
        return sv.run(self.queue, self.store, kw.pop("stages", CHECK), self.work, poll=0, log=self.log, **kw)

    def log(self, msg):
        self.events.append((time.monotonic(), msg))

    def done(self):
        return sorted(p.name for p in (self.tmp / "store" / "done").glob("*.json"))


class Loop(Base):
    def test_every_part_done_verified_and_raw_deleted(self):
        self.assertEqual(len(self.parts), 3)
        self.assertEqual([len(p["files"]) for p in self.parts], [3, 3, 3])
        c = self.run_once()
        self.assertEqual(c, {"done": 3, "failed": 0, "skipped": 0})
        self.assertEqual(len(self.done()), 3)
        for p in self.parts:
            d = self.store.get_json(f"done/{p['part']}.json")
            self.assertEqual(len(d["outputs"]), 4)  # the three shard files and the check report
            for o in d["outputs"]:
                self.assertEqual(self.store.stat(o["key"]), (o["bytes"], o["sha256"]))
        self.assertEqual(list(self.work.iterdir()), [])  # raw data and local outputs deleted

    def test_restart_redoes_nothing(self):
        self.run_once()
        stamps = {p: p.stat().st_mtime_ns for p in (self.tmp / "store").rglob("*") if p.is_file()}
        c = self.run_once()
        self.assertEqual(c, {"done": 0, "failed": 0, "skipped": 3})
        self.assertEqual(stamps, {p: p.stat().st_mtime_ns for p in (self.tmp / "store").rglob("*") if p.is_file()})

    def test_killed_run_resumes(self):
        third = self.parts[2]["part"]

        def killer(url, dest):  # the process dies while it downloads the third part
            if third in url:
                raise KeyboardInterrupt
            sv.fetch(url, dest)
        with self.assertRaises(KeyboardInterrupt):
            self.run_once(fetcher=killer)
        self.assertEqual(len(self.done()), 2)
        c = self.run_once()
        self.assertEqual(c, {"done": 1, "failed": 0, "skipped": 2})
        self.assertEqual(self.store.get_json(f"state/{third}.json")["attempt"], 2)

    def test_bad_sha256_fails_only_that_part(self):
        parts = json.loads(json.dumps(self.parts))
        parts[1]["files"][0]["sha256"] = "0" * 64
        self.write_queue(parts)
        c = self.run_once()
        self.assertEqual((c["done"], c["failed"]), (2, 1))
        st = self.store.get_json(f"state/{parts[1]['part']}.json")
        self.assertEqual(st["status"], "failed")
        self.assertIn("sha256", st["error"])
        self.assertFalse(self.store.exists(f"done/{parts[1]['part']}.json"))

    def test_failed_stage_keeps_raw_and_no_done_marker(self):
        stages = [{"name": "boom", "cmd": ["{python}", "-c", "import sys; sys.exit(3)"]}]
        c = self.run_once(stages=stages)
        self.assertEqual((c["done"], c["failed"]), (0, 3))
        self.assertTrue((self.work / self.parts[0]["part"] / "raw").exists())  # kept to look at
        self.assertIn("exited 3", self.store.get_json(f"state/{self.parts[0]['part']}.json")["error"])

    def test_next_download_overlaps_processing(self):
        starts = {}

        def timed(url, dest):
            starts.setdefault(Path(dest).parent.parent.name, time.monotonic())
            sv.fetch(url, dest)
        slow = [{"name": "slow", "cmd": ["{python}", "-c", "import shutil, sys, time; time.sleep(0.4); "
                                         "shutil.copytree(sys.argv[1], sys.argv[2], dirs_exist_ok=True)",
                                         "{in}", "{out}"]}] + CHECK
        self.run_once(fetcher=timed, stages=slow)
        done1 = next(t for t, m in self.events if m.startswith(f"done {self.parts[0]['part']}"))
        self.assertLess(starts[self.parts[1]["part"]], done1)  # part 2 started downloading before part 1 finished

    def test_stage_command_may_hold_braces(self):
        braces = [{"name": "json", "cmd": ["{python}", "-c", "import json, pathlib, sys; pathlib.Path(sys.argv[1], "
                                           "'n.json').write_text(json.dumps({'part': sys.argv[2]}))",
                                           "{out}", "{part}"]}]
        self.assertEqual(self.run_once(stages=braces)["done"], 3)
        key = f"out/{self.parts[0]['part']}/n.json"
        self.assertEqual(json.loads((self.tmp / "store" / key).read_text()), {"part": self.parts[0]["part"]})

    def test_idle_shutdown_runs_on_idle(self):
        self.write_queue([])
        flag = self.tmp / "idle.flag"
        clock = iter(range(0, 1000, 10))
        c = sv.run(self.queue, self.store, CHECK, self.work, idle_shutdown=30, poll=0, log=self.log,
                   clock=lambda: next(clock), sleep=lambda s: None,
                   on_idle=f"{sys.executable} -c \"open(r'{flag}', 'w').close()\"")
        self.assertEqual(c["done"], 0)
        self.assertTrue(flag.exists())

    def test_new_parts_are_picked_up(self):
        self.write_queue(self.parts[:1])
        calls = {"n": 0}

        def sleep(s):  # while idle, a second part is added to the queue
            calls["n"] += 1
            if calls["n"] == 1:
                self.write_queue(self.parts[:2])
        clock = iter(range(0, 1000, 1))
        c = sv.run(self.queue, self.store, CHECK, self.work, idle_shutdown=5, poll=0, log=self.log,
                   clock=lambda: next(clock), sleep=sleep)
        self.assertEqual(c["done"], 2)


class Plan(Base):
    def test_dry_run_reads_and_writes_nothing(self):
        lines = []
        n = sv.dry_run(self.queue, CHECK, "s3://bucket/prefix", log=lines.append)
        self.assertEqual(n, 3)
        self.assertIn("3 parts", lines[0])
        self.assertFalse((self.tmp / "store").exists())

    def test_main_dry_run_and_make_queue(self):
        q = self.tmp / "q.jsonl"
        self.assertEqual(sv.main(["make-queue", "--sha256sums", str(self.tmp / "src"), "--out", str(q)]), 0)
        self.assertEqual(len(sv.read_queue(q)), 3)
        st = self.tmp / "stages.json"
        st.write_text(json.dumps({"stages": CHECK}), encoding="utf-8")
        self.assertEqual(sv.main(["run", "--queue", str(q), "--stages", str(st), "--store", "s3://b/p",
                                  "--work", str(self.work), "--dry-run"]), 0)
        self.assertFalse(self.work.exists())

    def test_queue_from_source_list(self):
        p = self.tmp / "files.csv"
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["lane", "pack_id", "hub_id", "revision", "path", "bytes", "sha256"])
            w.writeheader()
            w.writerow(dict(lane="indic", pack_id="ind-pa-fw2", hub_id="HuggingFaceFW/fineweb-2", revision="abc",
                            path="data/pan_Guru/train/000_00000.parquet", bytes=10, sha256="ff"))
            w.writerow(dict(lane="indic", pack_id="ind-as-fw2", hub_id="HuggingFaceFW/fineweb-2", revision="abc",
                            path="data/asm_Beng/train/000_00000.parquet", bytes=5, sha256="ee"))
        q = sv.queue_from_source_list(p, ["ind-pa-fw2"])
        self.assertEqual(len(q), 1)
        self.assertEqual(q[0]["files"][0]["url"], "https://huggingface.co/datasets/HuggingFaceFW/fineweb-2/resolve/abc/"
                                                  "data/pan_Guru/train/000_00000.parquet")


class FakeS3:
    """The four boto3 calls S3Store uses, in memory."""

    class Missing(Exception):
        response = {"Error": {"Code": "404"}}

    def __init__(self):
        self.objects = {}

    def put_object(self, Bucket, Key, Body, ChecksumSHA256=None):
        data = Body.read() if hasattr(Body, "read") else Body
        if ChecksumSHA256 and base64.b64encode(hashlib.sha256(data).digest()).decode() != ChecksumSHA256:
            raise ValueError("BadDigest")  # S3 refuses a body that does not match the checksum sent with it
        self.objects[Key] = (data, ChecksumSHA256)

    def head_object(self, Bucket, Key, ChecksumMode=None):
        if Key not in self.objects:
            raise self.Missing()
        data, ck = self.objects[Key]
        return {"ContentLength": len(data), **({"ChecksumSHA256": ck} if ck and ChecksumMode else {})}

    def get_object(self, Bucket, Key):
        return {"Body": io.BytesIO(self.objects[Key][0])}


class S3(Base):
    def test_s3_store_end_to_end_with_a_stub_client(self):
        fake = FakeS3()
        self.store = sv.S3Store("s3://bucket/run1", client=fake)
        c = self.run_once()
        self.assertEqual(c["done"], 3)
        self.assertTrue(all(k.startswith("run1/") for k in fake.objects))
        key = next(k for k in fake.objects if k.endswith(".bin"))
        self.assertEqual(self.store.stat(key[len("run1/"):])[1], hashlib.sha256(fake.objects[key][0]).hexdigest())
        self.assertFalse(self.store.exists("done/nothing.json"))


class Check(unittest.TestCase):
    def test_check_shard_finds_a_missing_eos(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            write_shard(d, "ind-xx-fw2-train-000000", [[1, 2], [3]])
            self.assertEqual(cs.check(d)[1]["problems"], [])
            b = bytearray((d / "ind-xx-fw2-train-000000.bin").read_bytes())
            b[-4:] = np.array([9], dtype="<u4").tobytes()  # the last EOS becomes a normal id
            (d / "ind-xx-fw2-train-000000.bin").write_bytes(bytes(b))
            m = json.loads((d / "ind-xx-fw2-train-000000.json").read_text())
            m["payload_sha256"] = sv.sha256_file(d / "ind-xx-fw2-train-000000.bin")
            (d / "ind-xx-fw2-train-000000.json").write_text(json.dumps(m))
            self.assertIn("a document does not end with EOS", cs.check(d)[1]["problems"])


if __name__ == "__main__":
    unittest.main()
