#!/usr/bin/env python3
"""test_source_list_v1.py - tests of source_list_v1.py with the Hub replaced by stubs (no network). Run from this folder:
    python3 test_source_list_v1.py
"""
import csv
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import source_list_v1 as sl  # noqa: E402

HERE = Path(__file__).resolve().parent
SRC = dict(lane="indic", pack_id="ind-pa-fw2", status="s", hub_id="HuggingFaceFW/fineweb-2", revision="abc",
           paths="data/pan_Guru/train", licence="L", licence_source="LS")


def info(hub_id):
    return {"sha": "abc", "gated": False, "cardData": {"license": "odc-by"}}


def files(hub_id, revision, path):
    return {"data/pan_Guru/train": [("data/pan_Guru/train/000_00000.parquet", 2_000_000_000, "aa")],
            "data/x.txt": [("data/x.txt", 5, "bb")], "data/y.txt": [("data/y.txt", 7, "cc")]}.get(path, [])


class Build(unittest.TestCase):
    def test_row_and_file_rows(self):
        rows, frows = sl.build([SRC], info, files)
        r = rows[0]
        self.assertEqual((r["files"], r["bytes"], r["size_gb"], r["gated"], r["pin_is_main"]),
                         (1, 2_000_000_000, "2.000", "no", "yes"))
        self.assertEqual(r["card_licence"], "odc-by")
        self.assertEqual(frows, [dict(lane="indic", pack_id="ind-pa-fw2", hub_id="HuggingFaceFW/fineweb-2",
                                      revision="abc", path="data/pan_Guru/train/000_00000.parquet",
                                      bytes=2_000_000_000, sha256="aa")])

    def test_several_paths_and_moved_main(self):
        s = dict(SRC, paths="data/x.txt;data/y.txt")
        rows, frows = sl.build([s], lambda h: {"sha": "new", "gated": "auto"}, files)
        self.assertEqual((rows[0]["files"], rows[0]["bytes"]), (2, 12))
        self.assertEqual(rows[0]["pin_is_main"], "no (main is new)")
        self.assertEqual(rows[0]["gated"], "yes (auto)")
        self.assertEqual(rows[0]["card_licence"], "none on the card")

    def test_not_on_the_hub(self):
        s = dict(SRC, hub_id="data.hplt-project.org/three/sorted", revision="HPLT 3.0", paths="hin_Deva")
        rows, frows = sl.build([s], info, files)
        self.assertEqual((rows[0]["files"], rows[0]["gated"], frows), (0, "no (not on the Hub)", []))

    def test_no_files_is_noted(self):
        rows, _ = sl.build([dict(SRC, paths="data/nothing")], info, files)
        self.assertEqual(rows[0]["files"], 0)
        self.assertIn("no data files", rows[0]["note"])


class Pieces(unittest.TestCase):
    def test_file_list_sha256_depends_on_set_not_order(self):
        a = [("p1", 1, "x"), ("p2", 2, "y")]
        self.assertEqual(sl.file_list_sha256(a), sl.file_list_sha256(a[::-1]))
        self.assertNotEqual(sl.file_list_sha256(a), sl.file_list_sha256([("p1", 1, "x"), ("p2", 3, "y")]))

    def test_is_data(self):
        self.assertTrue(sl.is_data("data/a/train/000.parquet"))
        self.assertTrue(sl.is_data("data/pa.txt"))
        self.assertFalse(sl.is_data(".gitattributes"))
        self.assertFalse(sl.is_data("README.md"))

    def test_list_files_one_file_and_pages(self):
        pages = {
            "first": ([{"type": "file", "path": "data/pa.txt", "size": 9, "lfs": {"oid": "s1"}},
                       {"type": "file", "path": "data/as.txt", "size": 4, "lfs": {"oid": "s2"}}],
                      '<https://next>; rel="next"'),
            "https://next": ([{"type": "file", "path": "data/README.md", "size": 1},
                              {"type": "directory", "path": "data/sub", "size": 0}], "")}
        real = sl.get
        sl.get = lambda url: pages["https://next" if url == "https://next" else "first"]
        try:
            self.assertEqual(sl.list_files("d", "rev", "data/pa.txt"), [("data/pa.txt", 9, "s1")])
            self.assertEqual(sl.list_files("d", "rev", "data"), [("data/pa.txt", 9, "s1"), ("data/as.txt", 4, "s2")])
        finally:
            sl.get = real


class SourcesFile(unittest.TestCase):
    def test_sources_csv_is_well_formed(self):
        with open(HERE / "source_list_v1_sources.csv", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        ids = [r["pack_id"] for r in rows]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual({r["lane"] for r in rows}, {"indic", "code-adjacent"})
        for r in rows:
            self.assertTrue(all(r[k] for k in ("hub_id", "revision", "paths", "licence", "licence_source")), r)
            if r["hub_id"].count("/") == 1:
                self.assertRegex(r["revision"], r"^[0-9a-f]{40}$")  # a pin is a full commit sha

    def test_main_writes_both_files(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "s.csv"
            sl.write_csv(src, [SRC], list(SRC))
            sl.main(["--sources", str(src), "--out-dir", d], info, files)
            with open(Path(d) / "source_list_v1.csv", encoding="utf-8") as f:
                self.assertEqual(len(list(csv.DictReader(f))), 1)
            with open(Path(d) / "source_list_v1_files.csv", encoding="utf-8") as f:
                self.assertEqual(len(list(csv.DictReader(f))), 1)


if __name__ == "__main__":
    unittest.main()
