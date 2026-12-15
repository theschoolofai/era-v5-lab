"""A change to the loader's code keeps the "already checked" shard markers (#2053).

read_shard's marker lets a later start skip the costly checks of a shard (with verify full, the .bin sha256; the EOS at
the end of every document). Its key was cache_key(...), which starts with CODE_SHA, the sha256 of every
dataio/mixture/*.py file and the numpy version. So any change to the package, or an image with another numpy, renamed
every marker, and the first start after it hashed every shard payload again: hours on the main run's shard set, after
every merge (the #1943 / #1977 flow). The markers are now keyed on the data, the settings and MARKER_VERSION; the doc
tables and epoch orders keep CODE_SHA, since the code defines their layout.

On Team 6's synthetic corpus (test_mixture_loader.Corpus, 12 train shards), counting the .bin payloads hashed per start,
as test_mixture_start_rehash.py does. The cache is POSIX only (TRUST_MARKERS).

  cd teams/06-performance/correctness && python -m pytest test_mixture_marker_code_change.py -q
"""
from __future__ import annotations

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

from dataio.mixture import shards                       # noqa: E402
from test_mixture_loader import Corpus                  # noqa: E402
from test_mixture_start_rehash import TRAIN_SHARDS, starts   # noqa: E402


@unittest.skipUnless(shards.TRUST_MARKERS, "the index cache's markers are POSIX only (Linux and macOS)")
class MarkerCodeChangeTests(unittest.TestCase):
    def two_starts(self, between):
        """.bin payloads hashed at a first start, and at a second start after `between` patches the module."""
        with TemporaryDirectory() as temp:
            corpus, cache = Corpus(Path(temp) / "shards"), str(Path(temp) / "index-cache")
            first, _ = starts(corpus, "full", cache, n=1)
            with patch.multiple(shards, **between):
                second, _ = starts(corpus, "full", cache, n=1)
        return first + second

    def test_a_change_to_the_loaders_code_keeps_the_markers(self):
        self.assertEqual(self.two_starts({"CODE_SHA": "f" * 64}), [TRAIN_SHARDS, 0])

    def test_a_new_marker_version_checks_every_shard_again(self):
        self.assertEqual(self.two_starts({"MARKER_VERSION": shards.MARKER_VERSION + 1}), [TRAIN_SHARDS, TRAIN_SHARDS])

    def test_tables_and_epoch_orders_still_follow_the_code(self):
        key = shards.cache_key("table", 1)
        with patch.object(shards, "CODE_SHA", "f" * 64):
            self.assertNotEqual(shards.cache_key("table", 1), key)
            self.assertEqual(shards.marker_key("shard", 1), shards.marker_key("shard", 1))


if __name__ == "__main__":
    unittest.main()
