#!/usr/bin/env python3
"""test_cap_shards.py - tests of cap_shards.py: labels, the cap, the byte map, the segment tokens and the shard checks.

Standard library unittest. cap_shards.py needs numpy and pyarrow, and the shard tests use them to write tiny shards in
a temporary folder. Run from this folder:
    python3 test_cap_shards.py
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cap_shards  # noqa: E402

TH = {"codemix_min_share": 0.10, "codemix_min_latin_words": 5, "english_heavy_min_share": 0.5,
      "english_min_function_share": 0.05, "function_words": {"and", "of", "with", "that", "was", "from"}}
NATIVE = "यह एक छोटा वाक्य है और इसमें कुछ शब्द हैं। "  # 10 words in Devanagari


def label(text):
    return cap_shards.classify(text, TH)[0]


class Labels(unittest.TestCase):
    def test_native(self):
        self.assertEqual(label(NATIVE * 5 + "Delhi"), "native")  # 1 Latin word of 51
        self.assertEqual(label(""), "native")

    def test_code_mixed(self):
        self.assertEqual(label(NATIVE * 3 + "Indian Railways Special Train Monthly Ticket"), "code_mixed")  # 6 of 36

    def test_few_latin_words_stay_native(self):
        self.assertEqual(label(NATIVE + "Indian Railways"), "native")  # 2 of 12: share above 10%, fewer than 5 words

    def test_english_heavy(self):
        text = NATIVE + "The minister said that the meeting was useful and that talks with them go on from Monday"
        self.assertEqual(label(text), "english_heavy")  # 17 of 27 Latin, 6 function words of 17

    def test_latin_other(self):
        text = NATIVE + "lorem ipsum dolor sit amet consectetur adipiscing elit sed eiusmod tempor incididunt labore"
        self.assertEqual(label(text), "latin_other")  # 13 of 23 Latin, no English function word

    def test_romanised(self):
        self.assertEqual(label("aap kaise ho? sab theek hai. kya haal hai bhai?"), "romanised")


class Cap(unittest.TestCase):
    DOCS = [("a", "p", 10), ("b", "p", 5), ("c", "q", 5)]

    def test_under_cap_drops_nothing(self):
        self.assertEqual(cap_shards.apply_cap(self.DOCS, 3000, 0.01, 0), [])  # 20 of 3000 = 0.67%

    def test_over_cap_drops_until_at_or_below(self):
        drop = cap_shards.apply_cap(self.DOCS, 1000, 0.01, 0)  # 20 of 1000 = 2%
        r, t = 20 - sum(d[2] for d in drop), 1000 - sum(d[2] for d in drop)
        self.assertLessEqual(r, 0.01 * t)
        last = drop[-1][2]
        self.assertGreater(r + last, 0.01 * (t + last))  # one document fewer would not do
        self.assertEqual(drop, cap_shards.apply_cap(list(reversed(self.DOCS)), 1000, 0.01, 0))  # order of input


class Decoding(unittest.TestCase):
    def test_byte_map(self):
        m = cap_shards.byte_map()
        self.assertEqual(sorted(m.values()), list(range(256)))
        self.assertEqual(m["Ġ"], 32)  # the space, shown as U+0120 in byte-level vocabularies
        self.assertEqual(m["a"], 97)

    def test_segment_tokens(self):
        text = "यह वाक्य है। aap kaise ho sab theek hai"
        lens = np.array([len(c.encode("utf-8")) for c in text])  # one token per character
        self.assertEqual(cap_shards.segment_tokens(text, lens), (len("aap kaise ho sab theek hai"), 1))


class ReadShard(unittest.TestCase):
    """read_shard refuses a shard that does not match its manifest. Tiny shards: vocab of 12 ids, EOS 9, id 10 special."""
    TOK_SHA, EOS, N_VOCAB = "ab" * 32, 9, 12
    IS_SPECIAL = np.array([i in (9, 10) for i in range(12)])
    GOOD = [[1, 2, 9], [3, 9]]  # two documents, each ending with EOS

    def write(self, folder, docs, **changes):
        """Write <folder>/s.{bin,idx.npy,docs.parquet,json} in the shard-v1 layout; changes overwrite manifest keys."""
        tokens = np.array([t for d in docs for t in d], dtype="<u4")
        header = np.zeros(cap_shards.HEADER_INTS, dtype="<i4")
        header[:3] = (cap_shards.MAGIC, 2, len(tokens))
        (folder / "s.bin").write_bytes(header.tobytes() + tokens.tobytes())
        np.save(folder / "s.idx.npy", np.cumsum([0] + [len(d) for d in docs]).astype(np.int64))
        pq.write_table(pa.table({"doc_id": [f"d{i}" for i in range(len(docs))]}), folder / "s.docs.parquet")
        m = {"payload_uri": "s.bin", "index_uri": "s.idx.npy", "sample_metadata_uri": "s.docs.parquet",
             "payload_sha256": cap_shards.sha256(folder / "s.bin"),
             "index_sha256": cap_shards.sha256(folder / "s.idx.npy"),
             "sample_metadata_sha256": cap_shards.sha256(folder / "s.docs.parquet"),
             "tokenizer_sha256": self.TOK_SHA, "token_count": len(tokens), "doc_count": len(docs),
             "eos_token_id": self.EOS, **changes}
        (folder / "s.json").write_text(json.dumps(m), encoding="utf-8")
        return folder / "s.json"

    def read(self, docs, **changes):
        with tempfile.TemporaryDirectory() as d:
            return cap_shards.read_shard(self.write(Path(d), docs, **changes), self.TOK_SHA, self.N_VOCAB,
                                         self.IS_SPECIAL)

    def refused(self, why, docs=GOOD, **changes):
        with self.assertRaises(SystemExit) as cm:
            self.read(docs, **changes)
        self.assertIn(why, str(cm.exception))

    def test_good_shard_is_read(self):
        m, tokens, starts, doc_ids = self.read(self.GOOD)
        self.assertEqual((tokens.tolist(), starts.tolist(), doc_ids), ([1, 2, 9, 3, 9], [0, 3, 5], ["d0", "d1"]))

    def test_wrong_tokenizer(self):
        self.refused("tokenizer_sha256", tokenizer_sha256="cd" * 32)

    def test_payload_sha256_mismatch(self):
        self.refused("payload_sha256", payload_sha256="0" * 64)

    def test_token_count_mismatch(self):
        self.refused("header or token_count", token_count=4)

    def test_doc_count_mismatch(self):
        self.refused("index or doc_count", doc_count=3)

    def test_document_without_eos(self):
        self.refused("does not end with EOS", [[1, 2, 3], [3, 9]])

    def test_special_id_inside_a_document(self):
        self.refused("special or unknown id", [[1, 10, 9], [3, 9]])

    def test_id_outside_the_vocab(self):
        self.refused("special or unknown id", [[1, 12, 9], [3, 9]])


if __name__ == "__main__":
    unittest.main(verbosity=2)
