#!/usr/bin/env python3
"""test_general_to_part_v1.py - CPU tests of general_to_part_v1.py, one small file of each format, shaped like the real rows
(FineWeb-Edu, FineMath, a Kaggle notebook, StackExchange, stack-v3, peS2o). No network. Run from this folder:
    python3 test_general_to_part_v1.py
"""
import contextlib
import gzip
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
import general_to_part_v1 as gp  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

EDU = [  # fineweb-edu rows (columns as on the Hub, text shortened)
    {"text": "The Sun is a star.", "id": "<urn:uuid:1>", "dump": "CC-MAIN-2013-20", "url": "http://a.org/1", "language": "en", "score": 3.1},
    {"text": "Fractions: 1/2 + 1/3 = 5/6.", "id": "<urn:uuid:2>", "dump": "CC-MAIN-2013-20", "url": "http://a.org/2", "language": "en", "score": 4.0},
    {"text": "Le soleil est une étoile.", "id": "<urn:uuid:3>", "dump": "CC-MAIN-2013-20", "url": "http://a.org/3", "language": "fr", "score": 3.5},
    {"text": "The Sun is a star.", "id": "<urn:uuid:4>", "dump": "CC-MAIN-2013-20", "url": "http://a.org/4", "language": "en", "score": 3.0},
]
STACK = [  # stack-v3: a repository holds a list of files
    {"repo_id": 7, "repo_path": "o/r", "files": [{"content_id": "c1", "content": "print(1)\n", "file_path": "a.py", "size_bytes": 9},
                                                   {"content_id": "c2", "content": "x = 2\n", "file_path": "b.py", "size_bytes": 6}]},
    {"repo_id": 8, "repo_path": "o/s", "files": [{"content_id": "c3", "content": "x = 2\n", "file_path": "c.py", "size_bytes": 6}]},
]
PES2O = [{"id": "p1", "text": "Abstract. We study X.", "source": "s2orc", "added": "2022"}, {"id": "p2", "text": "Another paper.", "source": "s2ag"}]
KAGGLE = [{"file_id": "k1", "text": "import numpy as np\n"}, {"file_id": "k2", "text": "df.head()\n"}]

COMMIT = {"commit": "1dbeb18b49407a0bcc466390f0c54ec44b80a1a2", "old_file": "release/SuperTMXMerge.bat", "new_file": "release/SuperTMXMerge.bat",
          "old_contents": "@echo off\n\nstart /min java -jar %~dp0SuperTMXMerge.jar %*\n",
          "new_contents": "@echo off\n\nstart /b /wait java -jar %~dp0SuperTMXMerge.jar %*\n",
          "subject": "Improve Windows .bat launcher: waits for close, no console",
          "message": "Improve Windows .bat launcher: waits for close, no console\n", "lang": "Batchfile", "license": "lgpl-2.1",
          "repos": "amake/SuperTMXMerge"}  # a real row of bigcode/commitpackft data/batchfile/data.jsonl


def jsonl(rows):
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")


def run(argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
        code = gp.main(argv)
    return code, out.getvalue()


class General(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.raw = self.tmp / "raw"
        self.raw.mkdir()
        self.out = self.tmp / "out"

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def go(self, part, hub, *extra, split="train", text="text", ident="id", lang="en"):
        code, out = run(["--part", part, "--hub-id", hub, "--split", split, "--text-column", text, "--id-column", ident,
                         "--lang-label", lang, "--in", str(self.raw), "--out", str(self.out), *extra])
        self.assertEqual(code, 0)
        claim = json.loads((self.out / "claim.json").read_text())
        self.assertEqual(json.loads(out), claim)
        part = self.out / claim["part"]
        self.assertEqual(claim["sha256"], hashlib.sha256(part.read_bytes()).hexdigest())
        self.assertEqual(claim["bytes"], part.stat().st_size)
        t = pq.read_table(part)
        self.assertEqual(t.column_names, gp.COLUMNS)
        self.assertEqual(t.num_rows, claim["rows"])
        return claim, t.to_pylist()

    def test_parquet_with_a_filter_and_a_repeated_text(self):
        pq.write_table(pa.Table.from_pylist(EDU), self.raw / "000_00000.parquet")
        claim, rows = self.go("en-fineweb-edu--data__CC-MAIN-2013-20__000_00000.parquet", "HuggingFaceFW/fineweb-edu",
                              "--url-column", "url", "--filter", "language=en")
        self.assertEqual(claim["part"], "train/en-fineweb-edu/part-data__CC-MAIN-2013-20__000_00000.parquet")
        self.assertEqual((claim["source_rows"], claim["filtered_rows"], claim["repeated_rows"], claim["rows"]), (4, 1, 1, 2))
        self.assertEqual([r["text"] for r in rows], [EDU[0]["text"], EDU[1]["text"]])  # the French row out, the later copy out
        self.assertEqual(rows[0]["doc_id"], hashlib.sha256(EDU[0]["text"].encode()).hexdigest()[:16])
        self.assertEqual([r["url"] for r in rows], ["http://a.org/1", "http://a.org/2"])
        self.assertEqual({(r["pack_id"], r["source"], r["lang_label"]) for r in rows},
                         {("en-fineweb-edu", "HuggingFaceFW/fineweb-edu | data/CC-MAIN-2013-20/000_00000.parquet", "en")})
        meta = json.loads(rows[1]["meta"])
        self.assertEqual((meta["_id"], meta["_row"], meta["score"], "text" in meta), ("<urn:uuid:2>", 1, 4.0, False))

    def test_not_equal_filter_and_no_filter(self):
        pq.write_table(pa.Table.from_pylist(EDU), self.raw / "f.parquet")
        claim, rows = self.go("p--d__f.parquet", "h", "--filter", "language!=en")
        self.assertEqual([r["text"] for r in rows], [EDU[2]["text"]])
        self.assertEqual(claim["filtered_rows"], 3)
        claim, rows = self.go("p--d__f.parquet", "h")
        self.assertEqual((claim["filtered_rows"], claim["rows"]), (0, 3))
        self.assertEqual([r["url"] for r in rows], [None, None, None])

    def test_jsonl_and_the_no_id_value(self):
        (self.raw / "k.jsonl").write_bytes(jsonl(KAGGLE) + b"\n")  # a blank line is skipped
        claim, rows = self.go("cadj-notebooks--data__k.jsonl", "o/kaggle", ident="file_id", lang="python")
        self.assertEqual([json.loads(r["meta"])["_id"] for r in rows], ["k1", "k2"])
        claim, rows = self.go("cadj-notebooks--data__k.jsonl", "o/kaggle", ident="-", lang="python")
        self.assertEqual([json.loads(r["meta"])["_id"] for r in rows], [None, None])

    def test_jsonl_zst(self):
        import zstandard
        (self.raw / "hin.jsonl.zst").write_bytes(zstandard.ZstdCompressor().compress(jsonl([{"text": "नमस्ते", "id": "h1", "u": "http://h/1"}])))
        claim, rows = self.go("ind-hi-hplt--sorted__hin.jsonl.zst", "HPLT/v3", "--url-column", "u", lang="hin_Deva")
        self.assertEqual((rows[0]["text"], rows[0]["url"], rows[0]["lang_label"]), ("नमस्ते", "http://h/1", "hin_Deva"))
        self.assertEqual(claim["part"], "train/ind-hi-hplt/part-sorted__hin.parquet")

    def test_jsonl_gz_and_json_gz(self):
        (self.raw / "a.jsonl.gz").write_bytes(gzip.compress(jsonl(PES2O)))
        (self.raw / "b.json.gz").write_bytes(gzip.compress(jsonl(PES2O)))
        for name in ("a.jsonl.gz", "b.json.gz"):
            claim, rows = self.go(f"sci-pes2o--v2__{name}", "allenai/peS2o", split="heldout", lang="en")
            self.assertEqual([r["text"] for r in rows], [p["text"] for p in PES2O])
            self.assertTrue(claim["part"].startswith("heldout/sci-pes2o/"))
            self.assertEqual(json.loads(rows[0]["meta"])["source"], "s2orc")

    def test_a_list_in_the_text_path_makes_a_document_per_element(self):
        pq.write_table(pa.Table.from_pylist(STACK), self.raw / "s.parquet")
        claim, rows = self.go("code-stack-v3--data__s.parquet", "HuggingFaceCode/stack-v3-train", text="files[].content",
                              ident="files[].content_id", lang="python")
        self.assertEqual((claim["source_rows"], claim["rows"], claim["repeated_rows"]), (2, 2, 1))  # "x = 2" once
        self.assertEqual([r["text"] for r in rows], ["print(1)\n", "x = 2\n"])
        m = json.loads(rows[1]["meta"])
        self.assertEqual((m["_id"], m["repo_id"], m["_element"]["file_path"], "content" in m["_element"]), ("c2", 7, "b.py", False))

    def test_nothing_is_normalised(self):
        text = "a\r\nb‍‌  \ttrailing  \n\n"
        (self.raw / "n.jsonl").write_bytes(jsonl([{"text": text, "id": "1"}]))
        _, rows = self.go("p--d__n.jsonl", "h")
        self.assertEqual(rows[0]["text"], text)

    def test_meta_drop_leaves_a_large_column_out_of_meta(self):
        (self.raw / "h.jsonl").write_bytes(jsonl([{"text": "t1", "id": "1", "xml": "<doc>t1</doc>", "keep": 7}]))
        claim, rows = self.go("p--d__h.jsonl", "h", "--meta-drop", "xml")
        meta = json.loads(rows[0]["meta"])
        self.assertEqual((meta["keep"], "xml" in meta, "text" in meta), (7, False, False))
        self.assertEqual(claim["settings"]["meta_drop"], ["xml"])

    def test_a_file_name_can_send_the_part_to_heldout(self):
        (self.raw / "validation-00000-of-00002.json.gz").write_bytes(gzip.compress(jsonl(PES2O)))
        (self.raw / "train-00000-of-00020.json.gz").write_bytes(gzip.compress(jsonl(PES2O)))
        for name, folder in (("validation-00000-of-00002.json.gz", "heldout"), ("train-00000-of-00020.json.gz", "train")):
            claim, _ = self.go(f"sci-pes2o--data__v2__{name}", "allenai/peS2o", "--heldout-name", "validation")
            self.assertTrue(claim["part"].startswith(f"{folder}/sci-pes2o/"), claim["part"])

    def test_commit_mode_makes_one_document_per_commit_row_and_a_cap_drops_the_long_ones(self):
        long_row = dict(COMMIT, commit="f" * 40, new_contents="x = 1\n" * 20000, subject="Long one", message="Long one\n")
        (self.raw / "data.jsonl").write_bytes(jsonl([COMMIT, long_row, dict(COMMIT, subject="Other", message="Other\n\nBody here.\n", commit="e" * 40)]))
        claim, rows = self.go("cadj-commits--data__batchfile__data.jsonl", "bigcode/commitpackft", "--meta-drop", "old_contents",
                              "--meta-drop", "new_contents", "--max-text-bytes", "65536", text="@commit", ident="commit", lang="code")
        self.assertEqual((claim["source_rows"], claim["rows"], claim["too_long_rows"]), (3, 2, 1))
        self.assertEqual(rows[0]["text"], "Improve Windows .bat launcher: waits for close, no console\n\n"
                         "--- release/SuperTMXMerge.bat -> release/SuperTMXMerge.bat\n@@ -1,3 +1,3 @@\n @echo off\n \n"
                         "-start /min java -jar %~dp0SuperTMXMerge.jar %*\n+start /b /wait java -jar %~dp0SuperTMXMerge.jar %*\n")
        self.assertTrue(rows[1]["text"].startswith("Other\n\nBody here.\n\n--- "))  # the message already starts with the subject
        meta = json.loads(rows[0]["meta"])
        self.assertEqual((meta["_id"], meta["subject"], "old_contents" in meta, "new_contents" in meta), (COMMIT["commit"], COMMIT["subject"], False, False))

    def test_stops_leave_no_part(self):
        pq.write_table(pa.Table.from_pylist(EDU), self.raw / "f.parquet")
        (self.raw / "bad.jsonl").write_bytes(b'{"text": "ok"}\n{"text": 5}\n')
        (self.raw / "arr.jsonl").write_bytes(b'[1, 2]\n')
        (self.raw / "junk.jsonl").write_bytes(b'{"text": "ok"}\nnot json\n')
        (self.raw / "x.csv").write_bytes(b"a")
        base = ["--hub-id", "h", "--split", "train", "--id-column", "-", "--lang-label", "en", "--in", str(self.raw), "--out", str(self.out)]
        for part, text, extra in [("p--d__f.parquet", "nope", []), ("p--d__bad.jsonl", "text", []), ("p--d__arr.jsonl", "text", []),
                                  ("p--d__junk.jsonl", "text", []), ("p--d__x.csv", "text", []), ("p--d__missing.jsonl", "text", []),
                                  ("p--d__f.parquet", "text", ["--filter", "language"]), ("nopackid.parquet", "text", []),
                                  ("p--d__f.parquet", "files[].a[].b", [])]:
            code, _ = run(["--part", part, "--text-column", text, *extra, *base])
            self.assertEqual(code, 1, (part, text))
        self.assertEqual(list(self.out.rglob("*.parquet")), [])  # no half-written part
        self.assertFalse((self.out / "claim.json").exists())

    def test_every_variable_is_required(self):
        for drop in ("--part", "--hub-id", "--split", "--text-column", "--id-column", "--lang-label", "--in", "--out"):
            argv = ["--part", "p--d__f.parquet", "--hub-id", "h", "--split", "train", "--text-column", "text", "--id-column", "id",
                    "--lang-label", "en", "--in", "x", "--out", "y"]
            i = argv.index(drop)
            del argv[i:i + 2]
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                gp.main(argv)

    def test_batches_cross_the_batch_size(self):
        old = gp.BATCH_ROWS
        gp.BATCH_ROWS = 3
        try:
            (self.raw / "m.jsonl").write_bytes(jsonl([{"text": f"doc {i}", "id": i} for i in range(8)]))
            claim, rows = self.go("p--d__m.jsonl", "h")
        finally:
            gp.BATCH_ROWS = old
        self.assertEqual([r["text"] for r in rows], [f"doc {i}" for i in range(8)])

    def test_row_group_sub_parts_and_byte_pieces_of_a_big_file(self):
        """LD-003: stream_v1 make-queue --split-bytes / --piece-bytes part ids (--rg<first>-<last>, --pc<NNNNNN>) read the raw files stream_v1 names, with unique doc ids."""
        DIST = [dict(EDU[i], text=f"{EDU[i]['text']} #{i}") for i in range(4)]   # distinct texts: a doc id follows the text
        for k, rows in enumerate((DIST[:2], DIST[2:])):   # one parquet source split into two row-group parts
            pq.write_table(pa.Table.from_pylist(rows), self.raw / f"edu__rg{k:04d}-{k:04d}.parquet")
        c0, r0 = self.go("en-x--d__edu.parquet--rg0000-0000", "h")
        c1, r1 = self.go("en-x--d__edu.parquet--rg0001-0001", "h")
        self.assertEqual([r["text"] for r in r0 + r1], [r["text"] for r in DIST])
        self.assertEqual(len({r["doc_id"] for r in r0 + r1}), 4)
        self.assertNotEqual(c0["part"], c1["part"])
        for k in range(2):   # one jsonl source split into two byte pieces
            (self.raw / f"j__pc{k:06d}.jsonl").write_bytes(jsonl([{"text": f"doc {k}{i}", "id": f"{k}{i}"} for i in range(2)]))
        a, ra = self.go("en-x--d__j.jsonl--pc000000", "h")
        b, rb = self.go("en-x--d__j.jsonl--pc000001", "h")
        self.assertEqual([r["text"] for r in ra + rb], ["doc 00", "doc 01", "doc 10", "doc 11"])
        self.assertEqual(len({r["doc_id"] for r in ra + rb}), 4)
        self.assertNotEqual(a["part"], b["part"])
        (self.raw / "e__pc000000.parquet").write_bytes(b"")
        with self.assertRaises(gp.Stop):   # a byte piece of a parquet file does not exist
            gp.convert("en-x--d__e.parquet--pc000000", "h", self.raw, self.out, split="train", text_column="text", id_column="id", lang_label="en")


if __name__ == "__main__":
    unittest.main()


# ---- PT-004: bounded decoding and flushing ---------------------------------------------------------------------------------------------------------

def _convert_fixture(tmp_path, lines, name="repo.jsonl", **kw):
    src = tmp_path / "src"
    src.mkdir(exist_ok=True)
    (src / name).write_text("".join(lines), encoding="utf-8")
    return gp.convert(f"code-x--{name}", "fixture/repo", src, tmp_path / "out", split="train", text_column=kw.pop("text_column", "files[].content"),
                     id_column=kw.pop("id_column", "files[].content_id"), lang_label="code", **kw)


import pytest  # noqa: E402


def test_a_row_that_fans_out_to_many_documents_flushes_inside_the_fan_out(tmp_path, monkeypatch):
    monkeypatch.setattr(gp, "BATCH_ROWS", 1000)
    docs = [{"content": f"file {i}: return value_{i}\n", "content_id": str(i)} for i in range(2501)]
    claim = _convert_fixture(tmp_path, [json.dumps({"repo_id": 1, "files": docs}) + "\n"])
    assert claim["rows"] == 2501 and claim["source_rows"] == 1                      # conservation
    assert claim["batches"] == {"count": 3, "max_documents": 1000, "max_bytes": claim["batches"]["max_bytes"]}
    assert claim["limits"]["batch_rows"] == 1000


def test_a_batch_also_ends_at_the_byte_bound(tmp_path, monkeypatch):
    monkeypatch.setattr(gp, "BATCH_BYTES", 20_000)
    docs = [{"content": "x" * 900 + str(i), "content_id": str(i)} for i in range(200)]
    claim = _convert_fixture(tmp_path, [json.dumps({"files": docs}) + "\n"])
    assert claim["rows"] == 200 and claim["batches"]["count"] > 5
    assert claim["batches"]["max_bytes"] < 20_000 + 2_000                          # at most one document over the bound


def test_a_json_line_above_the_row_bound_is_skipped_counted_and_listed_not_truncated(tmp_path, monkeypatch):
    monkeypatch.setattr(gp, "MAX_ROW_BYTES", 5_000)
    ok1 = json.dumps({"files": [{"content": "alpha", "content_id": "1"}]}) + "\n"
    big = json.dumps({"files": [{"content": "é" * 20_000, "content_id": "2"}]}) + "\n"   # multi-byte characters across the read blocks
    ok2 = json.dumps({"files": [{"content": "gamma", "content_id": "3"}]}) + "\n"
    claim = _convert_fixture(tmp_path, [ok1, big, ok2])
    assert claim["rows"] == 2 and claim["source_rows"] == 3 and claim["oversized_rows"] == 1
    assert claim["oversized_first"][0]["row"] == 1 and claim["oversized_first"][0]["bytes"] > 5_000
    assert claim["limits"]["max_row_bytes"] == 5_000


def test_a_json_line_is_measured_in_bytes_as_a_parquet_row_is(tmp_path, monkeypatch):
    """Team 12's review of #2390: `bytes` of an oversized JSON row counted characters while a Parquet row's counted bytes. Now both are UTF-8 bytes."""
    monkeypatch.setattr(gp, "MAX_ROW_BYTES", 5_000)
    ok = json.dumps({"files": [{"content": "alpha", "content_id": "1"}]}, ensure_ascii=False) + "\n"
    ok2 = json.dumps({"files": [{"content": "gamma", "content_id": "9"}]}, ensure_ascii=False) + "\n"
    two_byte = json.dumps({"files": [{"content": "é" * 2_600, "content_id": "2"}]}, ensure_ascii=False) + "\n"     # about 2,640 characters, about 5,240 bytes: within the bound in characters only
    claim = _convert_fixture(tmp_path, [ok, two_byte, ok2])
    assert claim["rows"] == 2 and claim["source_rows"] == 3 and claim["oversized_rows"] == 1, claim
    size = claim["oversized_first"][0]["bytes"]
    assert size == len(two_byte.rstrip("\n").encode("utf-8")) and size > 5_000 and len(two_byte) < 5_000          # bytes, not the characters
    long = json.dumps({"files": [{"content": "é" * 20_000, "content_id": "3"}]}, ensure_ascii=False) + "\n"       # also past the read blocks
    (tmp_path / "long").mkdir()
    claim = _convert_fixture(tmp_path / "long", [ok, long, ok2])
    assert claim["oversized_first"][0]["bytes"] == len(long.rstrip("\n").encode("utf-8"))


def test_a_multibyte_json_line_within_the_bound_in_bytes_is_kept(tmp_path, monkeypatch):
    monkeypatch.setattr(gp, "MAX_ROW_BYTES", 5_000)
    fits = json.dumps({"files": [{"content": "é" * 2_300, "content_id": "1"}]}, ensure_ascii=False) + "\n"        # about 4,640 bytes
    assert len(fits.encode("utf-8")) < 5_000
    claim = _convert_fixture(tmp_path, [fits])
    assert claim["rows"] == 1 and claim["oversized_rows"] == 0, claim


def _parquet_fixture(tmp_path, texts, extra=None, groups=1):
    src = tmp_path / "src"
    src.mkdir(exist_ok=True)
    cols = {"text": texts, "id": [str(i) for i in range(len(texts))]}
    cols.update(extra or {})
    table = pa.table(cols)
    with pq.ParquetWriter(src / "d.parquet", table.schema) as w:
        step = -(-len(texts) // groups)
        for k in range(0, len(texts), step):
            w.write_table(table.slice(k, step))
    return src


def test_a_parquet_row_above_the_row_bound_is_skipped_counted_and_listed_like_a_json_line(tmp_path, monkeypatch):
    """riteshverma's Data B read of #2343, point 4: the bound applied to JSON lines only, so `oversized_rows: 0` said nothing about a Parquet pack."""
    monkeypatch.setattr(gp, "MAX_ROW_BYTES", 5_000)
    src = _parquet_fixture(tmp_path, ["alpha", "é" * 20_000, "gamma"])
    claim = gp.convert("pk--d.parquet", "fixture/p", src, tmp_path / "out", split="train", text_column="text", id_column="id", lang_label="x")
    assert claim["rows"] == 2 and claim["source_rows"] == 3 and claim["oversized_rows"] == 1, claim
    assert claim["oversized_first"][0]["row"] == 1 and claim["oversized_first"][0]["bytes"] > 5_000
    assert claim["limits"]["max_row_bytes"] == 5_000
    kept = pq.read_table(tmp_path / "out" / claim["part"]).column("text").to_pylist() if "part" in claim else None
    assert kept is None or kept == ["alpha", "gamma"]                                       # the big row is skipped, not truncated


@pytest.mark.parametrize("groups", [1, 3])
def test_parquet_oversized_rows_keep_the_files_row_numbers_across_batches_and_row_groups(tmp_path, monkeypatch, groups):
    monkeypatch.setattr(gp, "MAX_ROW_BYTES", 2_000)
    monkeypatch.setattr(gp, "BATCH_ROWS", 4)                                                  # several batches per row group
    texts = [("B" * 3_000 if i in (1, 5, 6) else f"ok{i}") for i in range(9)]
    src = _parquet_fixture(tmp_path, texts, groups=groups)
    claim = gp.convert("pk--d.parquet", "fixture/p", src, tmp_path / "out", split="train", text_column="text", id_column="id", lang_label="x")
    assert claim["source_rows"] == 9 and claim["oversized_rows"] == 3 and claim["rows"] == 6, claim
    assert [o["row"] for o in claim["oversized_first"]] == [1, 5, 6]


def test_a_parquet_row_is_measured_over_every_column_not_only_the_text(tmp_path, monkeypatch):
    monkeypatch.setattr(gp, "MAX_ROW_BYTES", 5_000)
    src = _parquet_fixture(tmp_path, ["a", "b", "c"], extra={"meta_blob": ["x", "y" * 9_000, "z"]})
    claim = gp.convert("pk--d.parquet", "fixture/p", src, tmp_path / "out", split="train", text_column="text", id_column="id", lang_label="x")
    assert claim["oversized_rows"] == 1 and claim["oversized_first"][0]["row"] == 1, claim


def test_the_row_size_of_text_dictionary_fixed_width_and_nested_columns():
    flat = pa.record_batch([pa.array(["a", "bbb"]), pa.array(["x", "yy"]).dictionary_encode(), pa.array([1, 2], pa.int64()), pa.array([True, False])], names=["t", "d", "i", "b"])
    assert gp._row_bytes(flat) == [1 + 1 + 8 + 1, 3 + 2 + 8 + 1]          # text and dictionary values by length, int64 by width, bool by one byte
    big = pa.record_batch([pa.array(["k" * 10, "k" * 10]).dictionary_encode()], names=["d"])
    assert gp._row_bytes(big) == [10, 10]                                    # a dictionary column counts the value, not the whole dictionary
    nested = pa.record_batch([pa.array([[1], list(range(1000))], pa.list_(pa.int32()))], names=["l"])
    sizes = gp._row_bytes(nested)                                            # a type with no fixed width is measured by slicing the row out
    assert sizes[1] > 100 * sizes[0] // 10 and sizes[1] >= 4000, sizes


def test_a_batch_within_the_row_bound_is_converted_without_measuring_its_rows(tmp_path, monkeypatch):
    """Data B's review of #2390: no row is bigger than its batch, so a batch within MAX_ROW_BYTES needs no per-row measuring (nested columns made that 4x the conversion)."""
    src = _parquet_fixture(tmp_path, [f"doc {i}" for i in range(40)], extra={"meta": [{"k": i} for i in range(40)]})
    def refuse(batch):
        raise AssertionError("a batch within the bound was measured")
    monkeypatch.setattr(gp, "_row_bytes", refuse)
    claim = gp.convert("pk--d.parquet", "fixture/p", src, tmp_path / "out", split="train", text_column="text", id_column="id", lang_label="x")
    assert claim["rows"] == 40 and claim["oversized_rows"] == 0


def test_a_dictionary_column_next_to_a_nested_one_is_charged_its_values_not_the_whole_dictionary():
    vals = ["v%05d" % i + "x" * 100 for i in range(2000)]
    d = pa.DictionaryArray.from_arrays(pa.array(range(10), pa.int32()), pa.array(vals))
    meta = pa.array([{"k": 1}] * 10, pa.struct([("k", pa.int64())]))
    sizes = gp._row_bytes(pa.record_batch([pa.array(["short"] * 10), d, meta], names=["text", "src", "meta"]))
    assert all(5 + 106 <= x < 400 for x in sizes), sizes                  # the text, one 106-byte dictionary value and a small struct; it was 220,021 per row


@pytest.mark.skipif(not hasattr(pa, "string_view"), reason="this pyarrow has no view types")
def test_view_type_columns_are_measured_by_their_values():
    batch = pa.record_batch([pa.array(["y" * 100] * 50, pa.string_view()), pa.array([b"z" * 10] * 50, pa.binary_view())], names=["t", "b"])
    assert gp._batch_bytes(batch) is None or gp._batch_bytes(batch) > 0
    assert gp._row_bytes(batch) == [110] * 50                                      # it was 5,000,016 per row, or an ArrowTypeError, on a batch of 50,000


def test_a_parquet_file_with_no_oversized_row_is_read_as_before(tmp_path):
    src = _parquet_fixture(tmp_path, [f"doc {i}" for i in range(50)])
    claim = gp.convert("pk--d.parquet", "fixture/p", src, tmp_path / "out", split="train", text_column="text", id_column="id", lang_label="x")
    assert claim["rows"] == 50 and claim["oversized_rows"] == 0 and claim["oversized_first"] == []


def test_a_restart_gives_the_same_part_bytes(tmp_path, monkeypatch):
    monkeypatch.setattr(gp, "BATCH_ROWS", 7)
    docs = [{"content": f"doc {i}", "content_id": str(i)} for i in range(30)]
    lines = [json.dumps({"files": docs}) + "\n"]
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    a = _convert_fixture(tmp_path / "a", lines)
    b = _convert_fixture(tmp_path / "b", lines)
    assert a["sha256"] == b["sha256"] and a["rows"] == b["rows"] == 30


def test_skewed_parquet_row_groups_get_their_own_batch_size(tmp_path, monkeypatch):
    small = pa.table({"text": [f"s{i}" for i in range(200)], "id": [str(i) for i in range(200)]})
    large = pa.table({"text": ["L" * 50_000 + str(i) for i in range(20)], "id": [f"L{i}" for i in range(20)]})
    f = tmp_path / "src"
    f.mkdir()
    with pq.ParquetWriter(f / "d.parquet", small.schema) as w:
        w.write_table(small)
        w.write_table(large)
    monkeypatch.setattr(gp, "READ_BATCH_BYTES", 200_000)
    sizes = []
    real = pq.ParquetFile.iter_batches
    monkeypatch.setattr(pq.ParquetFile, "iter_batches", lambda self, batch_size=None, **k: (sizes.append(batch_size), real(self, batch_size=batch_size, **k))[1])
    claim = gp.convert("pk--d.parquet", "fixture/p", f, tmp_path / "out", split="train", text_column="text", id_column="id", lang_label="x")
    assert claim["rows"] == 220 and sizes[0] > sizes[1] * 100 and sizes[1] <= 4        # the large group is read a few rows at a time
