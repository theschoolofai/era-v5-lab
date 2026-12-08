"""V2-LD-004: the loader and the token ledger read a synced store through its committed attempt folders only. CPU only, no download.

A store has done/<part>.json naming the committed out/<part>/<attempt>/ folder. A losing or partial attempt sits next to it. Pointing the
loader at the store root used to find both attempts and stop on a duplicate shard_id (or, with a partial attempt, read uncommitted output).
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from dataio.mixture import shards as sh
from test_mixture_loader import DICT_SHA256, EOS_ID, P1536_SHA256, Corpus

TEAMS = Path(__file__).resolve().parents[2]
WIN, LOSE = "aaaaaaaaaaaa-000", "bbbbbbbbbbbb-001"
PART = "ind-xx-fw2--p0"


def _ledger():
    spec = importlib.util.spec_from_file_location("token_ledger_t", TEAMS / "02-data-b" / "registry" / "token_ledger.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_store(tmp_path, with_loser=True, partial_loser=False):
    store = tmp_path / "store"
    win = store / "out" / PART / WIN
    Corpus(win, seed=1)
    if with_loser:
        lose = store / "out" / PART / LOSE
        Corpus(lose, seed=2)
        if partial_loser:                                           # a worker killed after some of its files
            for p in sorted(lose.glob("*.bin"))[1:]:
                p.unlink()
    (store / "done").mkdir()
    outs = [{"key": f"out/{PART}/{WIN}/{p.name}", "bytes": p.stat().st_size, "sha256": "0" * 64} for p in sorted(win.iterdir()) if p.is_file()]
    (store / "done" / f"{PART}.json").write_text(json.dumps({"part": PART, "outputs": outs}))
    return store, win


def read(root):
    return sh.read_shards(root, P1536_SHA256, EOS_ID, dictionary_sha256=DICT_SHA256)


def test_the_store_root_loads_exactly_the_committed_winner(tmp_path):
    store, win = make_store(tmp_path)
    got = read(store)
    assert got and all(s.bin_path.parent == win for s in got)
    assert [s.shard_id for s in got] == [s.shard_id for s in read(win)]


def test_a_partial_losing_attempt_is_not_read(tmp_path):
    store, win = make_store(tmp_path, partial_loser=True)
    assert all(s.bin_path.parent == win for s in read(store))


def test_the_old_behaviour_would_have_found_both_attempts(tmp_path):
    store, win = make_store(tmp_path)
    assert len(list((store / "out").rglob("*-train-*.json"))) == 2 * len(list(win.glob("*-train-*.json")))   # what rglob over the root sees
    assert len(sh.find_manifests(store)) == len(list(win.glob("*.json")))                                       # what find_manifests returns now


def test_a_raw_attempt_tree_without_done_markers_is_refused_with_instructions(tmp_path):
    store, _ = make_store(tmp_path)
    for p in (store / "done").glob("*.json"):
        p.unlink()
    with pytest.raises(ValueError) as e:
        read(store)
    assert "attempt folders" in str(e.value) and "store_roots" in str(e.value)
    with pytest.raises(ValueError):
        read(store / "out")


def test_a_committed_folder_given_directly_still_loads(tmp_path):
    store, win = make_store(tmp_path)
    assert read(win)


def test_a_store_whose_committed_folder_is_missing_is_refused(tmp_path):
    store, win = make_store(tmp_path)
    import shutil
    shutil.rmtree(win)
    with pytest.raises(ValueError) as e:
        read(store)
    assert "not in the store" in str(e.value)


def test_the_loader_and_the_ledger_use_the_same_catalog_digest_and_the_same_shards(tmp_path):
    store, win = make_store(tmp_path)
    tl = _ledger()
    led = tl.build(store, TEAMS / "02-data-b" / "registry" / "TEN_T_LEDGER.md")
    assert led["catalog_sha256"] == sh.catalog_of_roots(store) and len(led["catalog_sha256"]) == 64


def test_the_ledger_ignores_the_losing_attempt_and_refuses_a_raw_tree(tmp_path, capsys):
    store, win = make_store(tmp_path)
    tl = _ledger()
    with_loser = tl.build(store, TEAMS / "02-data-b" / "registry" / "TEN_T_LEDGER.md")["total_tokens"]
    only_winner = tl.build(win, TEAMS / "02-data-b" / "registry" / "TEN_T_LEDGER.md")["total_tokens"]
    assert with_loser == only_winner
    for p in (store / "done").glob("*.json"):
        p.unlink()
    assert tl.main(["--store", str(store), "--json-out", str(tmp_path / "o.json")]) == 2
    assert "attempt folders" in capsys.readouterr().err


def test_the_catalog_digest_changes_when_a_committed_object_changes(tmp_path):
    store, _ = make_store(tmp_path)
    before = sh.catalog_of_roots(store)
    m = store / "done" / f"{PART}.json"
    d = json.loads(m.read_text())
    d["outputs"][0]["sha256"] = "1" * 64
    m.write_text(json.dumps(d))
    assert sh.catalog_of_roots(store) != before
