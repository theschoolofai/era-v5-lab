#!/usr/bin/env python3
"""test_indic_path_v1.py - tests of indic_path_v1.py on tiny shards written in a temporary folder.

Standard library unittest; numpy, pyarrow and tokenizers as indic_path_v1.py needs them. The tokenizer is a byte-level
one with no merges (one id per byte, EOS 256), the cleaner a stub. Run from this folder:
    python3 test_indic_path_v1.py
"""
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer, decoders, models, pre_tokenizers

sys.path.insert(0, str(Path(__file__).resolve().parent))
import indic_path_v1 as ip  # noqa: E402

CS = ip.cap_shards
CLEANER = '''def clean(doc):
    if "DROP" in doc["text"]:
        return ("drop", doc["text"])
    if "X" in doc["text"]:
        return ("fix", doc["text"].replace("X", ""))
    return ("keep", doc["text"])
'''
A, C, D = "नमस्ते दुनिया, यह एक वाक्य है।", "DROP this one", "यह X ठीक होगा"


def byte_tokenizer(path):
    tok = Tokenizer(models.BPE(vocab=CS.byte_map(), merges=[]))  # character of byte b -> id b
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    tok.decoder = decoders.ByteLevel()
    tok.add_special_tokens(["<eos>"])  # id 256
    tok.save(str(path))
    return tok


def write_shard(folder, name, pack, texts, tok, tok_sha):
    docs = [tok.encode(t).ids + [256] for t in texts]
    tokens = np.array([t for d in docs for t in d], dtype="<u4")
    header = np.zeros(CS.HEADER_INTS, dtype="<i4")
    header[:3] = (CS.MAGIC, 2, len(tokens))
    (folder / f"{name}.bin").write_bytes(header.tobytes() + tokens.tobytes())
    np.save(folder / f"{name}.idx.npy", np.cumsum([0] + [len(d) for d in docs]).astype(np.int64))
    pq.write_table(pa.table({"doc_id": [f"{pack}_{i:08d}" for i in range(len(docs))]}), folder / f"{name}.docs.parquet")
    m = {"payload_uri": f"{name}.bin", "index_uri": f"{name}.idx.npy", "sample_metadata_uri": f"{name}.docs.parquet",
         "payload_sha256": CS.sha256(folder / f"{name}.bin"), "index_sha256": CS.sha256(folder / f"{name}.idx.npy"),
         "sample_metadata_sha256": CS.sha256(folder / f"{name}.docs.parquet"), "tokenizer_sha256": tok_sha,
         "token_count": len(tokens), "doc_count": len(docs), "eos_token_id": 256, "pack_id": pack,
         "language": "hi", "split": "train", "shard_id": name}
    (folder / f"{name}.json").write_text(json.dumps(m), encoding="utf-8")


def read_csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


class Keys(unittest.TestCase):
    def test_equal_ids_equal_key_and_sample(self):
        x = np.array([5, 6, 7], dtype="<u4")
        self.assertEqual(ip.key(x), ip.key(x.copy()))
        self.assertNotEqual(ip.key(x), ip.key(x[:2]))
        self.assertEqual(ip.in_sample(ip.key(x), 7), ip.in_sample(ip.key(x.copy()), 7))
        self.assertTrue(ip.in_sample(ip.key(x), 1))


class Pipeline(unittest.TestCase):
    """Pack p: A, a copy of A, C (dropped by the cleaner), D (fixed). Pack q: a copy of A. Every document sampled."""

    def run_path(self, cleaner_sha=None):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "shards").mkdir()
            tok = byte_tokenizer(d / "tokenizer.json")
            tok_sha = CS.sha256(d / "tokenizer.json")
            write_shard(d / "shards", "p-0", "ind-hi-p", [A, A, C, D], tok, tok_sha)
            write_shard(d / "shards", "q-0", "ind-hi-q", [A], tok, tok_sha)
            (d / "clean.py").write_text(CLEANER, encoding="utf-8")
            ip.main(["--shards-dir", str(d / "shards"), "--tokenizer", str(d / "tokenizer.json"),
                     "--tokenizer-sha256", tok_sha, "--cleaner", str(d / "clean.py"),
                     "--cleaner-sha256", cleaner_sha or CS.sha256(d / "clean.py"), "--sample-mod", "1",
                     "--out-dir", str(d / "out")])
            return ({(r["stage"], r["lang"]): r for r in read_csv(d / "out" / "indic_path_v1.csv")},
                    {r["pack_id"]: r for r in read_csv(d / "out" / "indic_path_v1_dups.csv")})

    def test_stages(self):
        rows, _ = self.run_path()
        get = lambda stage, col: int(rows[(stage, "all")][col])  # noqa: E731
        self.assertEqual((get("read", "docs_in"), get("read", "docs_out")), (5, 5))
        self.assertEqual(get("hash", "docs_out"), 3)  # A, C, D: the two copies of A leave before cleaning
        self.assertEqual((get("clean", "docs_in"), get("clean", "drop"), get("clean", "fix")), (3, 1, 1))
        self.assertEqual(get("clean_all", "docs_in"), 5)  # as now: the copies are cleaned too
        self.assertEqual(get("count", "docs_in"), 2)
        self.assertEqual(get("tokenize", "keep_not_shard_ids"), 0)  # A, kept as it was, re-encodes to its ids
        self.assertEqual(get("tokenize", "tokens_out"), len(A.encode()) + len(D.replace("X", "").encode()) + 2)
        self.assertEqual(get("read", "tokens_in"), 3 * (len(A.encode()) + 1) + len(C.encode()) + len(D.encode()) + 2)

    def test_duplicates_on_every_document(self):
        _, dups = self.run_path()
        self.assertEqual((dups["ind-hi-p"]["dup_docs_within"], dups["ind-hi-p"]["dup_docs_across"]), ("1", "0"))
        self.assertEqual((dups["ind-hi-q"]["dup_docs_within"], dups["ind-hi-q"]["dup_docs_across"]), ("0", "1"))
        self.assertEqual(dups["all"]["docs"], "5")

    def test_cleaner_sha256_is_checked(self):
        with self.assertRaises(SystemExit) as cm:
            self.run_path(cleaner_sha="00" * 32)
        self.assertIn("sha256", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
