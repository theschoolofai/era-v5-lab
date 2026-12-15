"""Row 34b (All-CAP): refuse verify:size outside smoke; old open_shard dictionary stamp; comment drift.

CPU only. Uses the synthetic Corpus from test_mixture_loader.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from dataio.loader import HEADER_BYTES, open_shard
from dataio.mixture import loader as ml
from dataio.mixture.shards import read_shard
from dataio.prepare_fineweb import write_shard
from test_mixture_loader import DICT_SHA256, EOS_ID, P1536_SHA256, Corpus, SPECIALS

OTHER_DICT = hashlib.sha256(b"g6 row34b other dictionary").hexdigest()
SHARD = "en-web-train-000000"


def test_verify_size_refused_without_allow_flag(tmp_path):
    c = Corpus(tmp_path)
    cfg = c.config()
    assert cfg["shards"]["verify"] == "size"
    cfg["shards"].pop("allow_verify_size", None)
    with pytest.raises(ValueError, match=r"verify=.size.: set shards.allow_verify_size"):
        ml.MixtureLoader(cfg)


def test_verify_size_allowed_for_smoke(tmp_path):
    c = Corpus(tmp_path)
    cfg = c.config()
    cfg["shards"]["allow_verify_size"] = True
    loader = ml.MixtureLoader(cfg)
    assert loader.header()["pins"]["dictionary_sha256"] == DICT_SHA256


def test_verify_full_accepts_without_allow_flag(tmp_path):
    c = Corpus(tmp_path)
    cfg = c.config()
    cfg["shards"]["verify"] = "full"
    cfg["shards"].pop("allow_verify_size", None)
    loader = ml.MixtureLoader(cfg)
    assert loader.header()["pins"]["dictionary_sha256"] == DICT_SHA256


def test_same_size_payload_swap_caught_by_verify_full(tmp_path):
    """verify:size would miss a same-size payload rewrite; verify:full must refuse."""
    c = Corpus(tmp_path)
    bin_path = tmp_path / f"{SHARD}.bin"
    m = __import__("json").loads((tmp_path / f"{SHARD}.json").read_text())
    n = int(m["token_count"])
    # rewrite payload bytes only (keep header + size), so size checks still pass
    header = np.fromfile(bin_path, dtype="<i4", count=256)
    fake = np.arange(n, dtype="<u4") % 1000
    with bin_path.open("wb") as f:
        header.tofile(f)
        fake.tofile(f)
    assert bin_path.stat().st_size == int(m["payload_bytes"])
    with pytest.raises(ValueError, match="sha256 differs from payload_sha256"):
        read_shard(tmp_path / f"{SHARD}.json", P1536_SHA256, EOS_ID, verify="full",
                   dictionary_sha256=DICT_SHA256)


def test_open_shard_refuses_wrong_dictionary_stamp(tmp_path):
    tokens = np.array([1, 2, EOS_ID], dtype=np.int64)
    path = tmp_path / "one.bin"
    write_shard(path, tokens, header_sha256=OTHER_DICT)
    open_shard(path)  # no pin: legacy path still opens
    with pytest.raises(ValueError, match="dictionary"):
        open_shard(path, dictionary_sha256=DICT_SHA256)
    write_shard(path, tokens, header_sha256=DICT_SHA256)
    mm = open_shard(path, dictionary_sha256=DICT_SHA256)
    assert len(mm) == 3
