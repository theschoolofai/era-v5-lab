"""#1928: the stage config can pin the release's shard list, so a run started before every part is committed is refused.

A synced store is read through its done markers: every committed part, nothing else (V2-LD-004). Without a pin, a run
started while some parts of the release are still uploading trains on the parts that are there: a pack with half its
parts gets half its weight, and reaches its cap after half its tokens. The next restart, after the last parts commit,
sees another shard list and is refused, but by then the run has trained on the partial set.

`shards.shard_list_sha256` (optional) pins the shard list (the loader's `manifest`, the same value as Data A's
leak_summary.json `sets.train.shard_list_sha256`). The loader refuses at start when the committed shards give another.
`shards.catalog_sha256` (optional, #1950) pins the loader's catalog: the shard list plus each shard's index, counts and
labels, so the same payloads with other document boundaries are refused at the first start too. The main run
(V5_PRODUCTION=1, Team 7's part of #1928) must set at least one. Without the keys and outside the main run nothing
changes. CPU only, no download.
"""
from __future__ import annotations

import hashlib
import json
import shutil

import numpy as np
from pathlib import Path

import pytest

from dataio.mixture import loader as ml
from dataio.mixture.shards import manifest_sha256, read_shards
from test_mixture_loader import DICT_SHA256, EOS_ID, P1536_SHA256, Corpus

PARTS = {"part-a": "000000", "part-b": "000001"}     # part -> shard number it holds (every pack has shards 0 and 1)
ATTEMPT = "aaaaaaaaaaaa-000"


def release(tmp_path):
    """A corpus split into two parts of a synced store: (corpus, store). No part is committed yet."""
    c = Corpus(tmp_path / "corpus")
    store = tmp_path / "store"
    (store / "done").mkdir(parents=True)
    for part, num in PARTS.items():
        folder = store / "out" / part / ATTEMPT
        folder.mkdir(parents=True)
        for p in sorted(c.root.glob(f"*-train-{num}.*")):
            shutil.move(str(p), folder / p.name)
    return c, store


def commit(store, part):
    """Write the part's done marker, as Team 1's store does when the part's upload is complete."""
    folder = store / "out" / part / ATTEMPT
    outs = [{"key": f"out/{part}/{ATTEMPT}/{p.name}", "bytes": p.stat().st_size,
             "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(folder.iterdir()) if p.is_file()]
    (store / "done" / f"{part}.json").write_text(json.dumps({"part": part, "outputs": outs}))


def full_list(store):
    """The release's shard list, as Data A would publish it once every part is committed."""
    marker = {p: (store / "done" / f"{p}.json").exists() for p in PARTS}
    for part in PARTS:
        commit(store, part)
    pin = manifest_sha256(read_shards(store, P1536_SHA256, EOS_ID, dictionary_sha256=DICT_SHA256))
    for part, had in marker.items():
        if not had:
            (store / "done" / f"{part}.json").unlink()
    return pin


def config(c, store, pin=None):
    cfg = c.config(rows=4, seq_len=64)
    cfg["shards"]["roots"] = [str(store)]
    if pin is not None:
        cfg["shards"]["shard_list_sha256"] = pin
    return cfg


def test_a_run_started_before_the_last_part_is_committed_is_refused(tmp_path):
    c, store = release(tmp_path)
    pin = full_list(store)
    commit(store, "part-a")                          # part-b is still uploading
    with pytest.raises(ValueError, match="shards.shard_list_sha256 pins") as e:
        ml.MixtureLoader(config(c, store, pin))
    assert pin in str(e.value) and "is not committed yet" in str(e.value)


def test_without_the_pin_the_partial_set_still_loads(tmp_path):
    """Today's behaviour, kept for configs that do not pin: the loader reads the committed half."""
    c, store = release(tmp_path)
    pin = full_list(store)
    commit(store, "part-a")
    loader = ml.MixtureLoader(config(c, store))
    assert loader.manifest != pin
    assert {s.split("-train-")[1] for t in loader.tables.values() for s in (x.shard_id for x in t.shards)} == {"000000"}


def test_once_every_part_is_committed_the_pinned_run_starts(tmp_path):
    c, store = release(tmp_path)
    pin = full_list(store)
    for part in PARTS:
        commit(store, part)
    loader = ml.MixtureLoader(config(c, store, pin))
    assert loader.manifest == pin
    assert loader.next().shape[0] == 4


def test_a_store_with_more_than_the_release_is_refused_too(tmp_path):
    c, store = release(tmp_path)
    commit(store, "part-a")
    pin = manifest_sha256(read_shards(store, P1536_SHA256, EOS_ID, dictionary_sha256=DICT_SHA256))
    commit(store, "part-b")                          # the roots now hold a later, larger release
    with pytest.raises(ValueError, match="shards.shard_list_sha256 pins"):
        ml.MixtureLoader(config(c, store, pin))


def test_the_pin_does_not_change_the_batches_or_the_config_hash(tmp_path):
    c = Corpus(tmp_path / "corpus")
    plain = ml.MixtureLoader(c.config(rows=4, seq_len=64))
    pinned_cfg = c.config(rows=4, seq_len=64)
    pinned_cfg["shards"]["shard_list_sha256"] = plain.manifest
    pinned = ml.MixtureLoader(pinned_cfg)
    assert pinned.config_sha256 == plain.config_sha256
    assert all(bool((pinned.next() == plain.next()).all()) for _ in range(3))


def test_an_unknown_shards_key_is_still_refused(tmp_path):
    c = Corpus(tmp_path / "corpus")
    cfg = c.config(rows=4, seq_len=64)
    cfg["shards"]["shard_list"] = "x"
    with pytest.raises(ValueError, match="unknown \\['shard_list'\\]"):
        ml.MixtureLoader(cfg)


def merge_two_documents(root):
    """One train shard with its first two documents made one: the same payload, another index (other boundaries)."""
    m_path = next(p for p in sorted(root.glob("*-train-*.json")) if json.loads(p.read_text())["doc_count"] >= 2)
    m = json.loads(m_path.read_text())
    idx_path = root / m["index_uri"]
    idx = np.load(idx_path)
    np.save(idx_path, np.delete(idx, 1))
    m["index_sha256"] = hashlib.sha256(idx_path.read_bytes()).hexdigest()
    m["doc_count"] -= 1
    m_path.write_text(json.dumps(m, indent=1))


def pinned(c, key, value):
    cfg = c.config(rows=4, seq_len=64)
    cfg["shards"][key] = value
    return ml.MixtureLoader(cfg)


def test_a_catalog_pin_opens_its_release_and_refuses_another(tmp_path):
    """#1950: release B has the same packs and pins as A, other documents."""
    a, b = Corpus(tmp_path / "a", seed=0), Corpus(tmp_path / "b", seed=1)
    cat_a = ml.MixtureLoader(a.config(rows=4, seq_len=64)).catalog
    assert pinned(a, "catalog_sha256", cat_a).catalog == cat_a
    with pytest.raises(ValueError, match="shards.catalog_sha256 pins") as e:
        pinned(b, "catalog_sha256", cat_a)
    assert cat_a in str(e.value)


def test_only_the_catalog_pin_refuses_the_same_payloads_with_another_index(tmp_path):
    """#1950: what the catalog adds to the shard list. Both open on A; after two documents are made one, the shard
    list (payloads only) still opens and the catalog refuses."""
    a = Corpus(tmp_path / "a")
    plain = ml.MixtureLoader(a.config(rows=4, seq_len=64))
    shard_list, catalog = plain.manifest, plain.catalog
    merge_two_documents(a.root)
    assert pinned(a, "shard_list_sha256", shard_list).manifest == shard_list
    with pytest.raises(ValueError, match="shards.catalog_sha256 pins"):
        pinned(a, "catalog_sha256", catalog)


def test_the_catalog_pin_does_not_change_the_batches_or_the_config_hash(tmp_path):
    c = Corpus(tmp_path / "corpus")
    plain = ml.MixtureLoader(c.config(rows=4, seq_len=64))
    both = c.config(rows=4, seq_len=64)
    both["shards"].update(shard_list_sha256=plain.manifest, catalog_sha256=plain.catalog)
    pinned_loader = ml.MixtureLoader(both)
    assert pinned_loader.config_sha256 == plain.config_sha256
    assert all(bool((pinned_loader.next() == plain.next()).all()) for _ in range(3))


def test_the_main_run_needs_a_pin(tmp_path, monkeypatch):
    """#1928, Team 7's part: V5_PRODUCTION=1 (the main run, as for the checkpoint pins) refuses a stage config that
    pins no shard set, before any shard is read. Either pin is enough. Outside the main run nothing changes."""
    c = Corpus(tmp_path / "corpus")
    plain = ml.MixtureLoader(c.config(rows=4, seq_len=64))
    monkeypatch.setenv("V5_PRODUCTION", "1")
    with pytest.raises(ValueError, match="V5_PRODUCTION=1 .*must pin the shard set"):
        ml.MixtureLoader(c.config(rows=4, seq_len=64))
    assert pinned(c, "shard_list_sha256", plain.manifest).manifest == plain.manifest
    assert pinned(c, "catalog_sha256", plain.catalog).catalog == plain.catalog
    monkeypatch.setenv("V5_PRODUCTION", "0")
    assert ml.MixtureLoader(c.config(rows=4, seq_len=64)).manifest == plain.manifest
