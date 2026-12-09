"""V5-LD-003: the wrapper verifies the committed object set only, reads immutable files in place, and counts no orphan attempt."""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]
VERIFY = REPO / "teams" / "02-data-b" / "pipeline" / "upload" / "verify_second_pack.py"
PINS = json.load(open(REPO / "teams/02-data-b/pipeline/pins_v1.json"))["pins"]


def sha(b):
    return hashlib.sha256(b).hexdigest()


class Verify(unittest.TestCase):
    def make_store(self, root):
        store = root / "corpus" / "shared"
        base = root
        listed = []
        for attempt, committed in (("a-000", True), ("b-000", False)):
            d = store / "out" / "p0" / attempt
            d.mkdir(parents=True)
            for ext, data in ((".json", b"{}"), (".bin", b"payload-" + attempt.encode()), (".idx.npy", b"idx")):
                (d / ("s0" + ext)).write_bytes(data)
                if committed:
                    listed.append({"key": f"out/p0/{attempt}/s0{ext}", "bytes": len(data), "sha256": sha(data)})
        (store / "done").mkdir(parents=True)
        pins = {k: "x" for k in ("dictionary_sha256", "encoder_sha256", "tokenizer_sha256")}
        pins["cleaner_sha256"] = PINS["cleaner_sha256"]
        (store / "done" / "p0.json").write_text(json.dumps({"part": "p0", "outputs": listed, "pins": pins, "counts": {"tokens": 1}}))
        return store, base

    def run_verify(self, store, base, checker):
        env = dict(os.environ, VERIFY_CHECKER=str(checker))
        return subprocess.run([sys.executable, str(VERIFY), str(store), str(base), "r", "pk", "c", "1"], cwd=REPO, capture_output=True, text=True, env=env)

    def test_an_orphan_attempt_is_not_hashed_or_counted_and_the_checker_reads_links_not_copies(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            store, base = self.make_store(root)
            seen = root / "seen.txt"
            checker = root / "checker.py"
            checker.write_text("import sys, os, json\nfrom pathlib import Path\n"
                               "a = sys.argv\ninp = Path(a[a.index('--in') + 1]); out = Path(a[a.index('--out') + 1])\n"
                               f"open({str(seen)!r}, 'a').write(' '.join(sorted(f'{{p.name}}:{{p.is_symlink()}}' for p in inp.iterdir())) + '\\n')\n"
                               "(out / 's0.check.json').write_text(json.dumps({'ok': True}))\n")
            r = self.run_verify(store, base, checker)
            res = json.loads((base / "RESULT.json").read_text())
            self.assertEqual(res["shards"], 1, r.stdout + r.stderr)             # the orphan attempt's shard is not a second shard
            paths = [f["path"] for f in res["files"]]
            self.assertTrue(all("a-000" in p for p in paths), paths)           # only committed objects are listed
            self.assertEqual(len(paths), 3)
            self.assertEqual(res["problems"], [], res["problems"])
            self.assertIn("True", seen.read_text())                              # the shard files were links (no payload copy)
            self.assertNotIn("False", seen.read_text())

    def test_a_committed_object_that_differs_from_its_marker_is_a_problem(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            store, base = self.make_store(root)
            (store / "out" / "p0" / "a-000" / "s0.bin").write_bytes(b"tampered!")
            checker = root / "checker.py"
            checker.write_text("import sys, json\nfrom pathlib import Path\na = sys.argv\nout = Path(a[a.index('--out') + 1])\n(out / 's0.check.json').write_text('{}')\n")
            self.run_verify(store, base, checker)
            res = json.loads((base / "RESULT.json").read_text())
            self.assertTrue(any("differs from the done marker" in p for p in res["problems"]), res["problems"])


if __name__ == "__main__":
    unittest.main()
