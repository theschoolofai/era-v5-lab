"""test_worker_disk.py - start_workers.sh start N refuses a disk that cannot hold the N biggest parts the workers would process at once
(worker_disk_check, `stream_v1.py worker-disk`). CPU only, no network."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
import stream_v1 as sv  # noqa: E402

GB = 10 ** 9


def part(name, size, **extra):
    return {"part": name, "files": [dict({"name": name, "bytes": size}, **extra)]}


class WorkerDiskCheck(unittest.TestCase):
    QUEUE = [part("a", 5 * GB), part("b", 3 * GB), part("c", 1 * GB)]

    def test_the_biggest_parts_one_per_worker_at_ten_times_their_bytes(self):
        ok, msg = sv.worker_disk_check(self.QUEUE, 2, 1000 * GB, headroom_gb=0)
        self.assertTrue(ok)
        self.assertIn("about 80.0 GB", msg)                         # (5 + 3) x (9 + 1)
        self.assertIn("largest part a (5.00 GB)", msg)

    def test_refused_when_the_free_disk_less_the_headroom_is_short(self):
        self.assertTrue(sv.worker_disk_check(self.QUEUE, 2, 80 * GB, headroom_gb=0)[0])
        self.assertFalse(sv.worker_disk_check(self.QUEUE, 2, 80 * GB - 1, headroom_gb=0)[0])
        self.assertFalse(sv.worker_disk_check(self.QUEUE, 2, 85 * GB, headroom_gb=10)[0])        # 10 GiB headroom is more than 5 GB spare
        self.assertTrue(sv.worker_disk_check(self.QUEUE, 2, 100 * GB, headroom_gb=10)[0])

    def test_more_workers_than_parts_count_every_part_once(self):
        ok, msg = sv.worker_disk_check(self.QUEUE, 30, 1000 * GB, headroom_gb=0)
        self.assertIn("the 3 biggest part(s)", msg)
        self.assertIn("about 90.0 GB", msg)                         # (5 + 3 + 1) x 10

    def test_one_worker_holds_one_part(self):
        self.assertFalse(sv.worker_disk_check(self.QUEUE, 1, 49 * GB, headroom_gb=0)[0])
        self.assertTrue(sv.worker_disk_check(self.QUEUE, 1, 50 * GB, headroom_gb=0)[0])

    def test_a_text_piece_counts_as_at_most_its_piece_size(self):
        q = [part("p", 40 * GB, piece_max_bytes=2 * GB)]
        self.assertIn("about 20.0 GB", sv.worker_disk_check(q, 1, 1000 * GB, headroom_gb=0)[1])

    def test_a_row_group_subpart_counts_its_own_bytes_not_the_whole_file(self):
        q = [part(f"f--rg000{n}-000{n}", 5 * GB, row_groups=[n, n], compressed_bytes=GB) for n in range(4)]
        ok, msg = sv.worker_disk_check(q, 2, 1000 * GB, headroom_gb=0)
        self.assertIn("about 20.0 GB", msg)                         # (1 + 1) x 10, not 100
        self.assertIn("largest part f--rg0000-0000 (1.00 GB)", msg)

    def test_a_part_without_a_byte_size_counts_nothing_and_is_said(self):
        ok, msg = sv.worker_disk_check([{"part": "x"}, {"part": "y", "files": [{"name": "y"}]}, part("z", GB)], 3, 1000 * GB, headroom_gb=0)
        self.assertTrue(ok)
        self.assertIn("2 part(s) with no byte size are not counted", msg)
        self.assertIn("about 10.0 GB", msg)

    def test_a_part_counts_at_the_size_select_queue_uses(self):
        q = [part("sub", 5 * GB, row_groups=[0, 1], compressed_bytes=GB), part("piece", 40 * GB, piece_max_bytes=2 * GB), part("whole", 3 * GB)]
        msg = sv.worker_disk_check(q, 3, 1000 * GB, headroom_gb=0)[1]
        self.assertIn("about 60.0 GB", msg)                         # (1 + 2 + 3) x 10: disk_bytes, as select_parts counts them


class StartWorkersDisk(unittest.TestCase):
    """The real start_workers.sh, DRY=1, against a tiny queue."""

    def setUp(self):
        self.work = REPO / "out" / f"test_wdisk_{os.getpid()}"
        self.work.mkdir(parents=True)
        self.addCleanup(self.cleanup)
        self.queue = self.work / "q.jsonl"
        self.queue.write_text("".join(json.dumps(part(f"ind-hi-fw2--f{n}.parquet", 40_000_000)) + "\n" for n in range(3)), encoding="utf-8")
        self.sample = self.work / "verify_sample.json"
        subprocess.run([sys.executable, "-I", "teams/01-data-a/pipeline/verify_sample.py", "plan", "--queue", str(self.queue), "--out", str(self.sample)],
                       cwd=REPO, check=True, capture_output=True)

    def cleanup(self):
        subprocess.run(["pkill", "-f", f"test_wdisk_{os.getpid()}"], capture_output=True)
        shutil.rmtree(self.work, ignore_errors=True)

    def start(self, n="2", **kw):
        env = dict(os.environ, QUEUE=str(self.queue), STORE=str(self.work / "corpus/shared"), WORK_ROOT=str(self.work / "w"), VERIFY_SAMPLE=str(self.sample),
                   STAGES_TEMPLATE="teams/02-data-b/pipeline/stages_top1m_v14.json", DICT_DIR="/d", ENCODER="/e", DATASET_VERSION="corpus-v1",
                   BYTE_TABLE_DIR="/bt", BYTE_TABLE_SHA256="b" * 64, SCRIPT_COMMIT="a" * 40, PREFIX="t", DRY="1", VCPU="2")
        env.pop("DISK_CHECK", None)
        env.update(kw)
        return subprocess.run(["bash", "teams/02-data-b/pipeline/start_workers.sh", "start", n], cwd=REPO, env=env, capture_output=True, text=True)

    def test_enough_disk_starts_and_says_what_it_checked(self):
        r = self.start(HEADROOM_GB="0")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("disk ok: 2 worker(s), the 2 biggest part(s) at once", r.stdout)
        self.assertTrue((self.work / "w" / "stages_t.json").is_file())

    def test_too_little_disk_by_default_warns_and_starts(self):
        r = self.start(HEADROOM_GB="100000000")                      # more headroom than any disk has; DISK_CHECK unset
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("warning: disk: 2 worker(s)", r.stderr)
        self.assertIn("DISK_CHECK=1 refuses", r.stderr)
        self.assertTrue((self.work / "w" / "stages_t.json").is_file())

    def test_disk_check_one_refuses_before_any_worker_starts(self):
        r = self.start(HEADROOM_GB="100000000", DISK_CHECK="1")
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn("refused: disk: 2 worker(s)", r.stderr)
        self.assertIn("largest part ind-hi-fw2--f0.parquet (0.04 GB)", r.stderr)
        self.assertIn("DISK_CHECK=0 to print this and start anyway", r.stderr)
        self.assertFalse((self.work / "w" / "stages_t.json").exists())
        self.assertEqual(list((self.work / "w" / "logs").glob("*.pid")), [])

    def test_disk_check_zero_prints_the_numbers_and_starts(self):
        r = self.start(HEADROOM_GB="100000000", DISK_CHECK="0")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("warning: disk: 2 worker(s)", r.stderr)
        self.assertNotIn("refused", r.stderr)
        self.assertTrue((self.work / "w" / "stages_t.json").is_file())
        ok = self.start(HEADROOM_GB="0", DISK_CHECK="no", PREFIX="u")          # enough disk: no warning
        self.assertEqual(ok.returncode, 0, ok.stderr)
        self.assertNotIn("warning", ok.stderr)
        self.assertIn("disk ok", ok.stdout)

    def test_a_check_that_cannot_run_starts_by_default_and_refuses_with_one(self):
        r = self.start(HEADROOM_GB="lots")                             # worker-disk exits 2 on the argument
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("the disk check could not run", r.stderr)
        self.assertTrue((self.work / "w" / "stages_t.json").is_file())
        r = self.start(HEADROOM_GB="lots", DISK_CHECK="1", PREFIX="u")
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertFalse((self.work / "w" / "stages_u.json").exists())

    def test_a_work_root_that_does_not_exist_yet_is_made_and_measured(self):
        logs = self.work / "elsewhere"
        r = self.start(HEADROOM_GB="0", DISK_CHECK="1", LOG_DIR=str(logs))   # LOG_DIR outside WORK_ROOT: nothing else makes WORK_ROOT first
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertNotIn("Traceback", r.stderr)
        self.assertIn("disk ok", r.stdout)
        self.assertTrue((self.work / "w").is_dir())

    def test_disk_check_is_a_boolean(self):
        for bad in ("maybe", "warn"):
            r = self.start(DISK_CHECK=bad)
            self.assertEqual(r.returncode, 2, bad)
            self.assertIn(f"DISK_CHECK={bad} is not a boolean (1/true/yes or 0/false/no)", r.stderr)


if __name__ == "__main__":
    unittest.main()
