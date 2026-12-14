"""read_shard refuses a document of one token, its EOS alone (#1948). CPU only, no download.

Team 1's shard writer leaves an empty document out (shard_writer.LEFT_OUT "empty"), so every document it writes is at
least one id and its EOS. read_shard checked that the index increases strictly and that every document ends with EOS.
A step of 1 passed both, and the loader trained that document as one window: input BOS, target EOS.

The check sits beside the strict-increase check, so it runs at every start, with or without the index cache.
The cut follows Team 1's test in #1930 (test_mixture_eos_alone.py): a middle document of the fixture's first en-web
shard is cut to its last `keep` tokens, with the .bin header, the index and the manifest made to agree.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from dataio.loader import HEADER_BYTES
from dataio.mixture import loader as ml
from dataio.mixture.shards import read_shard
from dataio.prepare_fineweb import write_shard
from test_mixture_loader import DICT_SHA256, EOS_ID, P1536_SHA256, Corpus

SID, DOCS = "en-web-train-000000", 40                  # the fixture's first en-web shard and its document count


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _cut(root: Path, keep: int, nth: int = 0) -> int:
    """Cut the nth middle document of 3 or more tokens of SID to its last `keep` tokens (keep=1: its EOS alone).
    The header count, the index and the manifest (sizes and both sha256) are made to agree. Returns the document."""
    b, ix, mj = root / f"{SID}.bin", root / f"{SID}.idx.npy", root / f"{SID}.json"
    tokens, idx = np.fromfile(b, dtype="<u4", offset=HEADER_BYTES), np.load(ix)
    k = 1 + int(np.flatnonzero(np.diff(idx)[1:-1] >= 3)[nth])
    drop = int(idx[k + 1] - idx[k]) - keep
    tokens = np.concatenate([tokens[:idx[k]], tokens[idx[k + 1] - keep:]])
    idx[k + 1:] -= drop
    write_shard(b, tokens, header_sha256=DICT_SHA256)
    np.save(ix, idx)
    m = json.loads(mj.read_text())
    m.update(token_count=len(tokens), payload_bytes=HEADER_BYTES + 4 * len(tokens), payload_sha256=_sha(b),
             index_sha256=_sha(ix))
    mj.write_text(json.dumps(m, indent=1))
    return k


def _open(root: Path, verify: str = "full", cache: Path | None = None):
    return read_shard(root / f"{SID}.json", P1536_SHA256, EOS_ID, verify=verify, cache=cache,
                      dictionary_sha256=DICT_SHA256)


def _steps_of_one(root: Path) -> int:
    return int((np.diff(np.load(root / f"{SID}.idx.npy")) == 1).sum())


@pytest.mark.parametrize("verify", ["size", "full"])
def test_a_document_of_its_eos_alone_is_refused(tmp_path, verify):
    c = Corpus(tmp_path / "alone")
    doc = _cut(c.root, keep=1)
    assert _steps_of_one(c.root) == 1                  # the setup made exactly one such document
    with pytest.raises(ValueError) as e:
        _open(c.root, verify=verify)
    assert f"shard {SID}" in str(e.value)
    assert f"1 of {DOCS} documents are one token, the EOS alone (first: document {doc})" in str(e.value)


def test_the_message_counts_them_and_names_the_first(tmp_path):
    c = Corpus(tmp_path / "two")
    first = _cut(c.root, keep=1)
    _cut(c.root, keep=1, nth=1)                        # the next middle document of 3 or more tokens
    assert _steps_of_one(c.root) == 2
    with pytest.raises(ValueError, match=rf"2 of {DOCS} documents are one token, the EOS alone "
                                         rf"\(first: document {first}\)"):
        _open(c.root)


def test_refused_at_every_start_with_the_index_cache(tmp_path):
    """The cache skips the costly checks of a shard it has seen. This check is not one of them, and a refused shard
    leaves no marker, so the next start refuses it again."""
    c = Corpus(tmp_path / "alone")
    _cut(c.root, keep=1)
    cache = tmp_path / "cache"
    for _ in range(2):
        with pytest.raises(ValueError, match="the EOS alone"):
            _open(c.root, verify="size", cache=cache)
    verified = cache / "verified"
    assert not verified.exists() or not any(verified.iterdir())


def test_one_id_and_its_eos_still_opens(tmp_path):
    """The near miss: the same document cut to one id and its EOS is a real document, and opens."""
    c = Corpus(tmp_path / "short")
    _cut(c.root, keep=2)
    assert _steps_of_one(c.root) == 0
    for verify in ("size", "full"):
        assert _open(c.root, verify=verify).doc_count == DOCS


def test_the_uncut_corpus_opens(tmp_path):
    c = Corpus(tmp_path / "whole")
    assert _open(c.root).doc_count == DOCS
    ml.MixtureLoader(c.config(rows=4, seq_len=64))     # the whole shard set opens as before


def test_the_loader_refuses_the_shard_set(tmp_path):
    """read_shard is the last check every rank runs: the loader does not start on such a shard set."""
    c = Corpus(tmp_path / "alone")
    _cut(c.root, keep=1)
    with pytest.raises(ValueError, match=rf"shard {SID} .*the EOS alone"):
        ml.MixtureLoader(c.config(rows=4, seq_len=64))
