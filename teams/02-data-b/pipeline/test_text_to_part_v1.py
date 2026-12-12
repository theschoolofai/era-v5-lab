"""test_text_to_part_v1.py - CPU tests of text_to_part_v1.py on tiny pieces (no network). Run from this folder: python3 test_text_to_part_v1.py"""
import contextlib, hashlib, io, json, os, shutil, sys, tempfile, unittest
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import text_to_part_v1 as tp  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

TXT = "पहली पंक्ति\n\nदूसरी पंक्ति\n\n   \nतीसरी\r\n\n"


class TextToPart(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp()); (self.tmp / "raw").mkdir()

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def put(self, name, content, start=1000):
        (self.tmp / "raw" / name).write_bytes(content.encode("utf-8"))
        (self.tmp / "raw" / "piece.json").write_text(json.dumps({"start": start, "end": start + len(content.encode()), "piece_index": 3}))

    def test_txt_one_document_per_non_empty_line_with_stable_positions(self):
        self.put("hi-3__pc000003.txt", TXT)
        c = tp.convert("ind-hi-indiccorp--data__hi-3.txt--pc000003", "ai4bharat/IndicCorpV2", "hi", self.tmp / "raw", self.tmp / "out")
        part = self.tmp / "out" / "train" / "ind-hi-indiccorp" / "part-hi-3__pc000003.parquet"
        self.assertEqual({k: v for k, v in c.items() if k != "dropped_repeated_lines"}, {"schema": "part-claim-v1", "part": "train/ind-hi-indiccorp/part-hi-3__pc000003.parquet", "sha256": hashlib.sha256(part.read_bytes()).hexdigest(), "bytes": part.stat().st_size, "rows": 3})
        t = pq.read_table(part); self.assertEqual(t.column_names, tp.COLUMNS)
        rows = t.to_pylist()
        self.assertEqual([r["text"] for r in rows], ["पहली पंक्ति", "दूसरी पंक्ति", "तीसरी"])        # blank lines dropped, CR removed, text byte for byte
        self.assertEqual(rows[0]["doc_id"], hashlib.sha256("पहली पंक्ति".encode()).hexdigest()[:16])
        self.assertEqual({(r["pack_id"], r["lang_label"], r["source"]) for r in rows}, {("ind-hi-indiccorp", "hi", "ai4bharat/IndicCorpV2 | data/hi-3.txt")})
        raw = (self.tmp / "raw" / "hi-3__pc000003.txt").read_bytes()
        for r in rows:
            m = json.loads(r["meta"])
            self.assertEqual((m["_part"], m["_piece"]), ("data/hi-3.txt", 3))
            self.assertTrue(raw[m["_offset"] - 1000:].startswith(r["text"].encode()))             # _offset is the byte offset in the SOURCE file
            self.assertEqual(raw.split(b"\n")[m["_line"] - 1].rstrip(b"\r"), r["text"].encode())

    def sources(self, *files):
        path = self.tmp / "files.csv"
        lines = ["lane,pack_id,hub_id,revision,path,bytes,sha256,url"]
        lines += [f"indic,ind-xx-test,org/ds,rev,{p},{n},{'0' * 64},https://example.invalid/{p}" for p, n in files]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    def test_pieces_at_a_file_joint_of_a_multi_file_pack_are_refused(self):
        """A multi-file pack is one stream (#1462): the last piece before a joint and the first after it are refused."""
        src = self.sources(("data/x-1.txt", 2000), ("data/x-2.txt", 3000), ("data/x-3.txt", 4000))
        with self.assertRaisesRegex(ValueError, "last piece of data/x-1.txt ends inside the line that data/x-2.txt continues"):
            self.put("x-1__pc000001.txt", "क\n", start=1990)
            (self.tmp / "raw" / "piece.json").write_text(json.dumps({"start": 1990, "end": 2000, "piece_index": 1}))
            tp.convert("ind-xx-test--data__x-1.txt--pc000001", "org/ds", "xx", self.tmp / "raw", self.tmp / "out", source_files=src)
        with self.assertRaisesRegex(ValueError, "first piece of data/x-2.txt starts inside the line that data/x-1.txt ends with"):
            self.put("x-2__pc000000.txt", "क\n", start=0)
            tp.convert("ind-xx-test--data__x-2.txt--pc000000", "org/ds", "xx", self.tmp / "raw", self.tmp / "out", source_files=src)
        self.put("x-2__pc000001.txt", "क\n\nख\n", start=1000)                    # inside a file: converted as before
        self.assertEqual(tp.convert("ind-xx-test--data__x-2.txt--pc000001", "org/ds", "xx", self.tmp / "raw", self.tmp / "out",
                                    source_files=src)["rows"], 2)
        self.put("x-3__pc000009.txt", "क\n", start=3990)                            # the pack's last file may end anywhere
        (self.tmp / "raw" / "piece.json").write_text(json.dumps({"start": 3990, "end": 4000, "piece_index": 9}))
        self.assertEqual(tp.convert("ind-xx-test--data__x-3.txt--pc000009", "org/ds", "xx", self.tmp / "raw", self.tmp / "out",
                                    source_files=src)["rows"], 1)

    def test_single_file_packs_are_not_affected(self):
        src = self.sources(("data/as.txt", 500))
        self.put("as__pc000000.txt", "ক\n\nখ\n", start=0)
        self.assertEqual(tp.convert("ind-xx-test--data__as.txt--pc000000", "org/ds", "as", self.tmp / "raw", self.tmp / "out",
                                    source_files=src)["rows"], 2)
        self.assertIsNone(tp.joint_piece("ind-xx-test", "data/as.txt", 0, 500, src))

    def test_the_real_hi_pack_joints(self):
        """IndicCorpV2 hi in the repo's source list: hi-1 and hi-2 joints are refused, a middle piece is not."""
        files = tp.pack_files("ind-hi-indiccorp")
        self.assertEqual([p for p, _ in files], ["data/hi-1.txt", "data/hi-2.txt", "data/hi-3.txt"])
        size1 = files[0][1]
        self.assertIn("data/hi-2.txt continues", tp.joint_piece("ind-hi-indiccorp", "data/hi-1.txt", size1 - 10, size1))
        self.assertIn("data/hi-1.txt ends with", tp.joint_piece("ind-hi-indiccorp", "data/hi-2.txt", 0, 1000))
        self.assertIsNone(tp.joint_piece("ind-hi-indiccorp", "data/hi-3.txt", 1000, 2000))

    def test_repeated_texts_inside_a_piece_keep_the_first_only(self):
        self.put("hi-3__pc000003.txt", "क\n\nख\n\nक\nख\nग\n")
        c = tp.convert("p--data__hi-3.txt--pc000003", "h", "hi", self.tmp / "raw", self.tmp / "out")
        self.assertEqual((c["rows"], c["dropped_repeated_lines"]), (3, 2))
        self.assertEqual([r["text"] for r in pq.read_table(self.tmp / "out" / c["part"]).to_pylist()], ["क", "ख", "ग"])
        self.assertEqual(len({r["doc_id"] for r in pq.read_table(self.tmp / "out" / c["part"]).to_pylist()}), 3)

    def test_jsonl_text_field_and_other_fields_in_meta_and_bad_lines_stop(self):
        self.put("c-1__pc000000.jsonl", json.dumps({"message": "fix bug", "url": "u1", "sha": "abc"}) + "\n" + json.dumps({"message": "add x", "sha": "def"}) + "\n", start=0)
        c = tp.convert("cadj-commits--data__c-1.jsonl--pc000000", "bigcode/commitpackft", "en", self.tmp / "raw", self.tmp / "out", "message")
        rows = pq.read_table(self.tmp / "out" / c["part"]).to_pylist()
        self.assertEqual([(r["text"], r["url"]) for r in rows], [("fix bug", "u1"), ("add x", "")])
        self.assertEqual(json.loads(rows[0]["meta"])["sha"], "abc")
        self.put("c-1__pc000000.jsonl", '{"message": "ok"}\nnot json\n', start=0)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(tp.main(["--part", "cadj-commits--data__c-1.jsonl--pc000000", "--hub-id", "h", "--lang", "en", "--in", str(self.tmp / "raw"), "--out", str(self.tmp / "o2"), "--text-field", "message"]), 1)
        self.assertIn("line 2: not valid JSON", err.getvalue())
        self.assertFalse((self.tmp / "o2" / "claim.json").exists())

    def test_a_bad_part_id_or_extension_is_refused(self):
        for bad in ("ind-hi--data__hi-3.txt", "ind-hi--data__x.parquet--pc000001"):
            with self.assertRaises(ValueError):
                tp.convert(bad, "h", "hi", self.tmp / "raw", self.tmp / "o3")


if __name__ == "__main__":
    unittest.main()
