#!/usr/bin/env python3
"""test_new_langs_v1.py - tests of new_langs_v1.py with the Hub replaced by a stub (no network). Run from this folder:
    python3 test_new_langs_v1.py
"""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import new_langs_v1 as nl  # noqa: E402


class ByteTok:
    """A stand-in tokenizer: one token per UTF-8 byte."""
    def encode_batch(self, texts, add_special_tokens=False):
        return [SimpleNamespace(ids=list(t.encode("utf-8"))) for t in texts]


class Candidates(unittest.TestCase):
    def test_ids_unique_and_scripts_known(self):
        c = nl.candidates()
        self.assertEqual(len({x["pack_id"] for x in c}), len(c))
        self.assertTrue(all(x["script"] in nl.SCRIPT_WORD for x in c))

    def test_first_priority_sources(self):
        pa = sorted(x["pack_id"] for x in nl.candidates() if x["language"] == "pa")
        self.assertEqual(pa, ["ind-pa-fw2", "ind-pa-indiccorp", "ind-pa-sangraha-s", "ind-pa-sangraha-u",
                              "ind-pa-sangraha-v"])
        self.assertEqual({x["priority"] for x in nl.candidates() if x["language"] in ("pa", "as")}, {1})

    def test_meitei_indiccorp_left_out(self):  # IndicCorpV2's Manipuri is mni_Mtei, outside the tokenizer
        self.assertNotIn("ind-mni-indiccorp", {x["pack_id"] for x in nl.candidates()})


class Counts(unittest.TestCase):
    def test_script_counts_letters_only(self):
        c = nl.script_counts(["नमस्ते abc 123", "ਪੰਜਾਬੀ" + chr(0x200D)])
        self.assertEqual(c["LATIN"], 3)
        self.assertGreater(c["DEVANAGARI"], 0)
        self.assertGreater(c["GURMUKHI"], 0)
        self.assertEqual(sum(c.values()), c["LATIN"] + c["DEVANAGARI"] + c["GURMUKHI"])  # digits, ZWJ not counted

    def test_measure(self):
        self.assertEqual(nl.measure(["ab cd", "é"], ByteTok()), (7, 7, 3))


class Estimate(unittest.TestCase):
    def setUp(self):
        self.real_get = nl.get
        texts = ["ਪੰਜਾਬੀ ਭਾਸ਼ਾ", "ਇੱਕ ਹੋਰ ਵਾਕ abc"]

        def fake_get(url):
            if "/tree/" in url:
                return [{"type": "file", "path": "data/pa.txt", "size": 9000},
                        {"type": "file", "path": "data/as.txt", "size": 5}], ""
            if "/size?" in url:
                return {"size": {"splits": [{"split": "pan_Guru", "num_rows": 1000, "num_bytes_memory": 50000}]}}, ""
            if "/rows?" in url:
                return {"rows": [{"row": {"text": t}} for t in texts]}, ""
            raise AssertionError(url)
        self.real_sleep = nl.time.sleep
        nl.get, nl.time.sleep = fake_get, (lambda s: None)
        nl.split_size.__defaults__[0].clear()  # the per-config cache of /size answers
        self.bytes = sum(len(t.encode()) for t in texts)

    def tearDown(self):
        nl.get, nl.time.sleep = self.real_get, self.real_sleep

    def base(self, path):
        return dict(priority=1, language="pa", script="Guru", pack_id="x", dataset="d", config="c",
                    split="pan_Guru", path=path)

    def test_txt_source_uses_file_size(self):
        r = nl.row_for(self.base("data/pa.txt"), ByteTok(), {"d": "rev"})
        self.assertEqual((r["stored_bytes"], r["files"]), (9000, 1))
        self.assertEqual(r["tokens_est"], 9000)  # one token per byte in the stub
        self.assertEqual(r["sample_docs"], 6)  # 3 windows of 2 rows each
        g = nl.script_counts(["ਪੰਜਾਬੀ ਭਾਸ਼ਾ", "ਇੱਕ ਹੋਰ ਵਾਕ"])["GURMUKHI"]  # letters only: vowel signs are marks
        self.assertEqual(r["own_script_share"], round(3 * g / (3 * g + 9), 4))  # 3 windows, "abc" in each
        self.assertEqual((r["top_script"], r["latin_share"]), ("GURMUKHI", round(9 / (3 * g + 9), 4)))

    def test_viewer_serves_only_the_start(self):  # HTTP 422 past the converted part: windows from the start
        fake = nl.get

        def start_only(url):
            if "/rows?" in url and ("offset=333&" in url or "offset=666&" in url):  # 1/3 and 2/3 of 1,000 rows
                raise nl.urllib.error.HTTPError(url, 422, "Unprocessable", {}, None)
            return fake(url)
        nl.get = start_only
        r = nl.row_for(self.base("data/pan_Guru/train"), ByteTok(), {"d": "rev"})
        self.assertEqual((r["sample_how"], r["sample_docs"]), ("from the start", 6))

    def test_no_rows_served_uses_memory_bytes_and_fineweb2_rate(self):  # Sangraha verified: 422 at every offset
        fake = nl.get

        def no_rows(url):
            if "/rows?" in url:
                raise nl.urllib.error.HTTPError(url, 422, "Scan size limit exceeded", {}, None)
            return fake(url)
        nl.get = no_rows
        fw2 = dict(pack_id="ind-pa-fw2", sample_bytes=400, sample_tokens=100, bytes_per_token=4.0, tokens_per_word=2.5)
        r = nl.row_for(self.base("verified/pan"), ByteTok(), {"d": "rev"}, fallback=fw2)
        self.assertEqual((r["text_bytes_est"], r["tokens_est"]), (50000, 12500))  # 50,000 bytes / 4 bytes per token
        self.assertIn("ind-pa-fw2", r["sample_how"])
        with self.assertRaises(nl.urllib.error.HTTPError):  # with no FineWeb-2 row to lean on, the error stands
            nl.row_for(self.base("verified/pan"), ByteTok(), {"d": "rev"})

    def test_pack_table_rows_load_in_data_a_format(self):
        r = nl.row_for(dict(self.base("data/pa.txt"), dataset=nl.SANG, pack_id="ind-pa-sangraha-v"), ByteTok(),
                       {nl.SANG: "rev"})
        packs = nl.pack_table([r, dict(r, pack_id="ind-xx-fw2", docs=0)])
        self.assertEqual(list(packs), ["ind-pa-sangraha-v"])  # a source with no documents gets no row
        row = packs["ind-pa-sangraha-v"]
        self.assertEqual(set(row), {"language", "script", "domain", "lane", "license", "license_source"})
        self.assertEqual((row["language"], row["script"], row["lane"]), ("pa", "Guru", "indic"))
        self.assertIn("@rev", row["license_source"])

    def test_parquet_source_uses_docs_times_bytes(self):
        r = nl.row_for(self.base("data/pan_Guru/train"), ByteTok(), {"d": "rev"})
        self.assertEqual(r["text_bytes_est"], round(1000 * 3 * self.bytes / 6))
        self.assertEqual(r["tokens_est"], r["text_bytes_est"])


if __name__ == "__main__":
    unittest.main()
