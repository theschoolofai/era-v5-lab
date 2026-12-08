"""test_queue_limits.py - make-queue --registry (PK-009): pilot ceilings enforced at queue time. CPU only, no network."""
import contextlib
import csv
import hashlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "registry"))
import limits  # noqa: E402
import stream_v1 as sv  # noqa: E402

REG_HEAD = ["dataset_id", "decision", "active", "recommended_stage", "packs", "adapter", "status", "blockers",
            "pilot_ceiling_bytes", "pilot_ceiling_tokens", "revision_pin", "licence_note"]


class QueueLimits(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        rows = [("a/pilot", "PILOT", "pk-pilot", "READY", "100", ""), ("a/core", "CORE", "pk-core", "READY", "", ""),
                ("a/held", "PILOT", "pk-held", "HELD_NO_ROUTE", "100", "no route"),
                ("a/off", "RESERVE", "pk-off", "INACTIVE", "", "")]
        self.reg = self.tmp / "reg.csv"
        with open(self.reg, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=REG_HEAD)
            w.writeheader()
            for ds, dec, pack, st, ceil, bl in rows:
                w.writerow({k: "" for k in REG_HEAD} | dict(dataset_id=ds, decision=dec, packs=pack, status=st,
                                                            pilot_ceiling_bytes=ceil, blockers=bl))
        with open(self.tmp / "source_list_v1.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["lane", "pack_id", "worker"])
            w.writeheader()
            for p in ("pk-pilot", "pk-core", "pk-held", "pk-off"):
                w.writerow(dict(lane="x", pack_id=p, worker="shared"))
        self.files = self.tmp / "files.csv"
        with open(self.files, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["lane", "pack_id", "hub_id", "revision", "path", "bytes", "sha256", "url"])
            w.writeheader()
            for p in ("pk-pilot", "pk-core", "pk-held", "pk-off"):
                for i in range(4):          # four files of 40 bytes per pack
                    d = bytes([65 + i]) * 40
                    src = self.tmp / f"{p}-{i}.txt"
                    src.write_bytes(d)
                    w.writerow(dict(lane="x", pack_id=p, hub_id="h/x", revision="r", path=f"{p}/f{i}.txt", bytes=40,
                                    sha256=hashlib.sha256(d).hexdigest(), url=str(src)))

    def queue(self, packs, registry=True):
        out = self.tmp / "q.jsonl"
        args = ["make-queue", "--source-list", str(self.files), "--out", str(out)]
        for p in packs:
            args += ["--pack", p]
        if registry:
            args += ["--registry", str(self.reg)]
        o, e = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(o), contextlib.redirect_stderr(e):
            rc = sv.main(args)
        return rc, o.getvalue(), e.getvalue(), out

    def test_registry_limits(self):
        self.assertEqual(limits.registry_limits(self.reg, ["pk-pilot", "pk-core"]), {"pk-pilot": 100, "pk-core": None})
        for bad in ("pk-held", "pk-off", "pk-none"):
            with self.assertRaises(limits.PackRefused):
                limits.registry_limits(self.reg, [bad])

    def test_a_pilot_pack_above_its_ceiling_is_cut(self):
        rc, out, _, q = self.queue(["pk-pilot"])
        self.assertEqual(rc, 0)
        parts = sv.read_queue(q)
        self.assertEqual(len(parts), 2)                          # 40 + 40 fits in 100, a third file would not
        self.assertEqual(sum(f["bytes"] for p in parts for f in p["files"]), 80)
        self.assertIn("pack pk-pilot: kept 2 file(s), 80 bytes, ceiling 100 bytes", out)

    def test_a_core_pack_is_not_cut(self):
        rc, out, _, q = self.queue(["pk-core"])
        self.assertEqual(rc, 0)
        self.assertEqual(len(sv.read_queue(q)), 4)
        self.assertIn("pack pk-core: kept 4 file(s), 160 bytes, ceiling none (CORE)", out)

    def test_a_held_pack_is_refused(self):
        for pack, status in (("pk-held", "HELD_NO_ROUTE"), ("pk-off", "INACTIVE")):
            rc, _, err, q = self.queue([pack])
            self.assertEqual(rc, 2)
            self.assertIn(f"refused: pack {pack} is refused", err)
            self.assertIn(status, err)
            self.assertFalse(q.exists())
            q.with_name("q.jsonl.cut.csv").unlink(missing_ok=True)

    def test_without_the_flag_nothing_changes(self):
        rc, out, _, q = self.queue(["pk-pilot", "pk-held"], registry=False)
        self.assertEqual(rc, 0)
        self.assertEqual(len(sv.read_queue(q)), 8)
        self.assertNotIn("registry:", out)
        self.assertFalse(Path(str(q) + ".cut.csv").exists())


if __name__ == "__main__":
    unittest.main()
