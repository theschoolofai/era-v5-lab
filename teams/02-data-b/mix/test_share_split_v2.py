"""Tests for share_split_v2.py: the floor, the 8.00 sum, staged packs only, translated packs counted.

Run from this folder: python3 -I test_share_split_v2.py   (standard library only; writes only to a temp folder)
"""
import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True                             # no __pycache__ next to the files in the repo
sys.path.insert(0, str(HERE))
from share_split_v2 import round_to_total, split  # noqa: E402

SHA = "e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b"


def manifest(folder, pack, tokens, split_name="train", sha=SHA):
    shard_id = f"{pack}-{split_name}-000000"
    m = {"schema_version": "shard-v1", "shard_id": shard_id, "pack_id": pack, "language": pack.split("-")[1],
         "split": split_name, "token_count": tokens, "tokenizer_sha256": sha, "dataset_version": "sample"}
    (Path(folder) / f"{shard_id}.json").write_text(json.dumps(m), encoding="utf-8")


class TestSplit(unittest.TestCase):
    def test_floor_and_total(self):
        s = split({"hi": 300, "ta": 100}, ["hi", "ta", "ml"], 8, 0.3)
        self.assertAlmostEqual(sum(s.values()), 8)
        self.assertAlmostEqual(s["ml"], 0.3)                      # staged, no shard: the floor only
        self.assertAlmostEqual(s["hi"], 0.3 + 7.1 * 0.75)
        self.assertAlmostEqual(s["ta"], 0.3 + 7.1 * 0.25)

    def test_floor_too_large(self):
        with self.assertRaises(SystemExit):
            split({"hi": 1}, ["hi", "ta"], 0.5, 0.3)

    def test_rounding_adds_up(self):
        s = split({"hi": 33575561, "bn": 15142730, "ta": 4497005, "sa": 13940676}, ["hi", "bn", "ta", "sa", "ml", "or"],
                  8, 0.3)
        r = round_to_total(s)
        self.assertAlmostEqual(sum(r.values()), 8.00)
        self.assertEqual(r["ml"], 0.30)
        self.assertTrue(all(v >= 0.30 for v in r.values()))
        self.assertTrue(all(abs(r[k] - s[k]) < 0.01 for k in s))

    def test_rounding_three_thirds(self):
        r = round_to_total({"a": 8 / 3, "b": 8 / 3, "c": 8 / 3})
        self.assertAlmostEqual(sum(r.values()), 8.00)


class TestScript(unittest.TestCase):
    def run_script(self, folder, staged):
        (Path(folder) / "staged.txt").write_text("\n".join(["# comment"] + staged) + "\n", encoding="utf-8")
        out = Path(folder) / "out.csv"
        cmd = [sys.executable, "-I", str(HERE / "share_split_v2.py"), "--shards-dir", str(folder), "--staged",
               str(Path(folder) / "staged.txt"), "--tokenizer-sha256", SHA, "--total", "8", "--floor", "0.3",
               "--out", str(out)]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0:
            return p, []
        with open(out, encoding="utf-8") as f:
            return p, list(csv.DictReader(f))

    def test_staged_translated_and_ignored(self):
        with tempfile.TemporaryDirectory() as d:
            manifest(d, "ind-hi-fw2", 600)
            manifest(d, "ind-hi-sangraha-s", 200)      # translated: counted inside the 8%
            manifest(d, "ind-hi-hplt", 5000)           # not staged: ignored
            manifest(d, "ind-ta-sangraha-v", 200)
            manifest(d, "ind-ta-sangraha-v", 999, split_name="validation")   # other split: ignored
            p, rows = self.run_script(d, ["ind-hi-fw2", "ind-hi-sangraha-s", "ind-ta-sangraha-v", "ind-ta-fw2",
                                          "ind-ml-fw2"])
            self.assertEqual(p.returncode, 0, p.stderr)
            by = {r["lang"]: r for r in rows}
            self.assertEqual(list(rows[0])[:5], ["lang", "packs", "native_tokens", "share_of_native_tokens",
                                                  "share_of_batch_pct"])
            self.assertEqual([r["lang"] for r in rows], ["hi", "ta", "ml"])
            self.assertEqual(by["hi"]["native_tokens"], "800")
            self.assertEqual(by["hi"]["translated_tokens"], "200")
            self.assertEqual(by["ta"]["staged_without_shard"], "ind-ta-fw2")
            self.assertEqual(by["ml"]["packs"], "no shard")
            self.assertEqual(by["ml"]["share_of_batch_pct"], "0.30")
            self.assertAlmostEqual(sum(float(r["share_of_batch_pct"]) for r in rows), 8.00)
            self.assertIn("ind-hi-hplt-train-000000 (not staged)", p.stdout)

    def test_wrong_tokenizer_stops(self):
        with tempfile.TemporaryDirectory() as d:
            manifest(d, "ind-hi-fw2", 600, sha="0" * 64)
            p, _ = self.run_script(d, ["ind-hi-fw2"])
            self.assertNotEqual(p.returncode, 0)


if __name__ == "__main__":
    unittest.main()
