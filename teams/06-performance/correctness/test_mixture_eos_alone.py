"""A document of one token, its EOS alone, must not open as a training document (#1948, fixed by #1953).

Team 1's shard writer leaves an empty document out (shard_writer.LEFT_OUT "empty"), so every document it writes is at
least one id and its EOS; Team 1's verify_shards.py and read_shards_strict.py refuse an index step of 1 (#1947).
On main 0863fad3 (the line numbers here are from it), read_shard checked that the index starts at 0, ends at
token_count and increases strictly, and that every document ends with EOS (shards.py:237-240). A step of 1, a document
that is its EOS alone, passed both, and doc_tables kept it (length.min() > 0, shards.py:394). The loader then trained
it as one window: input BOS, target EOS (loader.py:917-926; in a FIM pack, the three markers and then EOS).

The test builds Team 6's synthetic corpus (test_mixture_loader.Corpus) three times. In two copies it cuts the first
middle document of 3 or more tokens of en-web-train-000000 down to its last tokens, with the .bin header, the index and
the manifest (token_count, payload_bytes, payload_sha256, index_sha256) made to agree: to its EOS alone in one copy, to
one id and its EOS (the near miss) in the other. The first copy must not give a training document of one token: either
read_shard (verify full) or doc_tables refuses it with a ValueError, or doc_tables leaves the document out. Either fix
passes, and the message is not checked. If the fix leaves the document out elsewhere, change tables() with it. The
controls: the near miss and the uncut shard open with all their documents, none of one token. The setup checks (the cut
index has one step of 1, the others none; each manifest's hashes are its files') are in setUpClass, so a broken setup
is reported as an error.

On main 0863fad3 read_shard opened the shard and doc_tables kept the document. Release's #1953 added the check to
read_shard, and the test passes on main now.

  cd teams/06-performance/correctness && python -m pytest test_mixture_eos_alone.py -q
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]          # teams/06-performance (as conftest.py does) and this folder

from dataio.loader import HEADER_BYTES                 # noqa: E402
from dataio.mixture import shards                      # noqa: E402
from dataio.prepare_fineweb import write_shard         # noqa: E402
from test_mixture_loader import Corpus, DICT_SHA256, EOS_ID, P1536_SHA256   # noqa: E402

SID, DOCS = "en-web-train-000000", 40                  # the fixture's first en-web shard and its document count


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def shorten(root, keep):
    """Cut the first middle document of 3 or more tokens of SID down to its last `keep` tokens (keep=1: its EOS alone),
    with the header count, the index and the manifest made to agree. Returns the document's number."""
    b, ix, mj = root / f"{SID}.bin", root / f"{SID}.idx.npy", root / f"{SID}.json"
    tokens, idx = np.fromfile(b, dtype="<u4", offset=HEADER_BYTES), np.load(ix)
    k = 1 + int(np.flatnonzero(np.diff(idx)[1:-1] >= 3)[0])
    cut = int(idx[k + 1] - idx[k]) - keep
    tokens = np.concatenate([tokens[:idx[k]], tokens[idx[k + 1] - keep:]])
    idx[k + 1:] -= cut
    write_shard(b, tokens, header_sha256=DICT_SHA256)
    np.save(ix, idx)
    m = json.loads(mj.read_text())
    m.update(token_count=len(tokens), payload_bytes=HEADER_BYTES + 4 * len(tokens), payload_sha256=sha(b),
             index_sha256=sha(ix))
    mj.write_text(json.dumps(m, indent=1))
    return k


def open_shard(root):
    return shards.read_shard(root / f"{SID}.json", P1536_SHA256, EOS_ID, verify="full", dictionary_sha256=DICT_SHA256)


def tables(root):
    """(documents, documents of one token) in the doc tables the loader builds from the shard (read_shard, then
    doc_tables)."""
    lengths = np.concatenate([t.length for t in shards.doc_tables([open_shard(root)]).values()])
    return len(lengths), int((lengths == 1).sum())


class EosAloneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = TemporaryDirectory()
        base = Path(cls.temp.name)
        cls.alone, cls.short, cls.whole = (Corpus(base / name).root for name in ("alone", "short", "whole"))
        cls.doc = shorten(cls.alone, keep=1)
        # The setup checks raise RuntimeError, so a broken setup is reported as an error.
        if shorten(cls.short, keep=2) != cls.doc:
            raise RuntimeError("setup: the two copies cut different documents")
        ones = {name: int((np.diff(np.load(root / f"{SID}.idx.npy")) == 1).sum())
                for name, root in (("alone", cls.alone), ("short", cls.short), ("whole", cls.whole))}
        if ones != {"alone": 1, "short": 0, "whole": 0}:
            raise RuntimeError(f"setup: index steps of 1 per copy {ones}, expected 1, 0, 0")
        for root in (cls.alone, cls.short):
            m = json.loads((root / f"{SID}.json").read_text())
            if (m["payload_sha256"], m["index_sha256"]) != (sha(root / f"{SID}.bin"), sha(root / f"{SID}.idx.npy")):
                raise RuntimeError(f"setup: {root.name}: the manifest's hashes are not its files'")

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_control_the_uncut_shard_opens(self):
        self.assertEqual(tables(self.whole), (DOCS, 0))

    def test_control_a_document_of_one_id_and_its_eos_opens(self):
        self.assertEqual(tables(self.short), (DOCS, 0))

    def test_a_document_of_its_eos_alone_is_refused_or_left_out(self):
        try:
            docs, ones = tables(self.alone)
        except ValueError:
            return                                      # refused, by read_shard or doc_tables
        self.assertEqual(ones, 0, f"{SID}: document {self.doc} is its EOS alone (an index step of 1); the shard opened "
                                  f"and the doc tables keep it ({docs} documents, {ones} of one token)")


if __name__ == "__main__":
    unittest.main()
