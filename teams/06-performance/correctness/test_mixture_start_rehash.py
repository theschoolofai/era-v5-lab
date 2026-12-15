"""A restart of the main run's loader must not hash every shard payload again (#1927).

Team 1 found it (#1927, with the first version of this test): the stage config, configs/mixture/stage1_placeholder.yaml,
set shards.verify: full and runtime.index_cache_dir: null, and Team 7's launch path set no other value. With verify
full and no cache, read_shard hashes the whole .bin of every shard and reads the last token of every document at every
start (shards.py read_shard). Every rank builds its own MixtureLoader over every shard, so every rank of every node read
every payload byte at every start and again at every requeue.

The fix: the stage config names the launcher's node-local folder, index_cache_dir: $G6_INDEX_CACHE_DIR, and Team 7's
mainrun.sbatch exports it as /nvme/index-cache (kept across requeues, like /nvme/ckpt). With the cache, the hash and the
EOS check run once per shard per node, and a later start trusts the marker. Where the variable is not set (tests,
proofs, other runs), there is no cache, as with null, and the loader's notes say so.

The tests build the loader twice (a start and a restart) on Team 6's synthetic corpus (test_mixture_loader.Corpus, 12
train shards) with the stage config's verify and index_cache_dir, and count the .bin payloads hashed at each start.
The cache is POSIX only (TRUST_MARKERS), so the test with the folder set needs Linux or macOS; the others run anywhere.

  cd teams/06-performance/correctness && python -m pytest test_mixture_start_rehash.py -q
"""
from __future__ import annotations

import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import yaml

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]          # teams/06-performance (as conftest.py does) and this folder

from dataio.mixture import loader as ml, shards       # noqa: E402
from test_mixture_loader import Corpus                 # noqa: E402

STAGE = HERE.parent / "configs" / "mixture" / "stage1_placeholder.yaml"
MAINRUN = HERE.parents[1] / "07-infrastructure" / "slurm" / "mainrun.sbatch"
VAR = "G6_INDEX_CACHE_DIR"
TRAIN_SHARDS = 12                                       # the fixture's packs: 2 + 1 + 1 + 2 + 1 + 1 + 1 + 1 + 1 + 1
POSIX_CACHE = ml.CAN_PROBE_PIDS and shards.TRUST_MARKERS


def stage_values():
    stage = yaml.safe_load(STAGE.read_text(encoding="utf8"))
    return stage["shards"]["verify"], stage["runtime"]["index_cache_dir"]


def starts(corpus, verify, cache_dir, n=2):
    """([.bin payloads hashed] for each of `n` loader builds with these verify and index_cache_dir values, the last
    loader)."""
    real, hashed = shards._sha256_file, []

    def counting(path, *args, **kwargs):
        if Path(path).suffix == ".bin":
            hashed.append(Path(path).name)
        return real(path, *args, **kwargs)

    counts, loader = [], None
    with patch.object(shards, "_sha256_file", counting):
        for _ in range(n):
            before = len(hashed)
            cfg = corpus.config()
            cfg["shards"]["verify"] = verify
            cfg["runtime"]["index_cache_dir"] = cache_dir
            loader = ml.MixtureLoader(cfg)
            counts.append(len(hashed) - before)
    return counts, loader


class StageConfigTests(unittest.TestCase):
    def test_the_stage_config_names_the_launchers_node_local_folder(self):
        verify, cache = stage_values()
        self.assertEqual(verify, "full")                # #1898: production keeps the full check
        self.assertEqual(cache, f"${VAR}")
        exported = re.findall(rf'^export {VAR}="\$\{{{VAR}:-([^}}]+)\}}"', MAINRUN.read_text(encoding="utf8"), re.M)
        self.assertEqual(exported, ["/nvme/index-cache"], f"mainrun.sbatch must export {VAR} once, on node-local /nvme")

    def test_index_cache_setting(self):
        from dataio.mixture.config import index_cache_setting   # new with #1927
        with patch.dict(os.environ, {VAR: "/x/cache"}):
            self.assertEqual(index_cache_setting(f"${VAR}"), (f"${VAR}", []))
        with patch.dict(os.environ):
            os.environ.pop(VAR, None)
            value, notes = index_cache_setting(f"${VAR}")
            self.assertIsNone(value)
            self.assertEqual(len(notes), 1)
            self.assertIn("not set", notes[0])
        self.assertEqual(index_cache_setting(None), (None, []))
        self.assertEqual(index_cache_setting("/a/folder"), ("/a/folder", []))


class StartRehashTests(unittest.TestCase):
    def test_without_the_variable_there_is_no_cache_and_a_note_says_so(self):
        """Tests, proofs and runs without the launcher: no cache, as with null (and no refusal on Windows)."""
        verify, cache = stage_values()
        with TemporaryDirectory() as temp, patch.dict(os.environ):
            os.environ.pop(VAR, None)
            counts, loader = starts(Corpus(Path(temp) / "shards"), verify, cache)
        self.assertIsNone(loader.cache)
        self.assertEqual(counts, [TRAIN_SHARDS, TRAIN_SHARDS])
        self.assertTrue(any("index_cache_dir" in n and "not set" in n for n in loader.notes), loader.notes)

    @unittest.skipUnless(POSIX_CACHE, "the index cache is POSIX only (Linux and macOS)")
    def test_with_the_launchers_folder_a_restart_hashes_no_payload_again(self):
        """Team 1's case (#1927): on main (index_cache_dir: null) every restart hashes all 12 again."""
        verify, cache = stage_values()
        with TemporaryDirectory() as temp, patch.dict(os.environ, {VAR: str(Path(temp) / "index-cache")}):
            corpus = Corpus(Path(temp) / "shards")
            self.assertEqual(len(list(corpus.root.glob("*-train-*.bin"))), TRAIN_SHARDS)
            counts, loader = starts(corpus, verify, cache)
            self.assertEqual(loader.cache, Path(temp) / "index-cache")
        self.assertEqual(counts, [TRAIN_SHARDS, 0],
                         f"stage config (verify: {verify}, index_cache_dir: {cache}): .bin payloads hashed per start")


if __name__ == "__main__":
    unittest.main()
