"""Tests for pipeline/view_leak_check.py: the leak summary the trainer needs, for the train shards of a frozen store view.

The parts are dictionary shards that Data A's shard writer makes in dictionary mode, with the stand-in dictionary, encoder and plain
byte table of its own tests, committed to a made-up synced store (done/ markers listing out/<part>/<attempt>/ files, as stream_v1.py
writes them) and frozen with frozen_store_view.py. The summary is judged by the trainer's own guard, mixture_source.check_leak_summary.

  python -m pytest teams/01-data-a/pipeline/tests/test_view_leak_check.py
"""
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import pytest

pytest.importorskip("pyarrow")
PIPELINE = Path(__file__).resolve().parents[1]
TEAMS = PIPELINE.parents[1]
sys.path.insert(0, str(PIPELINE))
sys.path.insert(0, str(TEAMS / "01-data-a" / "shards" / "tests"))
import frozen_store_view as fsv  # noqa: E402
import store_layout as sl  # noqa: E402
import view_leak_check as V  # noqa: E402
import test_writer_byte_table as W  # noqa: E402  (Data A's dictionary mode: a part, the writer and its words)
from test_writer_byte_table import cfg, dic, run  # noqa: E402,F401  (its fixtures: the cleaner config, the stand-in dictionary)
sys.path.insert(0, str(TEAMS / "05-architecture" / "harness"))
from week2 import mixture_source  # noqa: E402

pytestmark = pytest.mark.skipif(os.name == "nt", reason="Data A's stand-in encoder is a shell script")
HELD = [" w1 w2 the tide", "w3 w4 w5 w6"]
CLEAN_A = [W.doc("a0", " w5 w6 another text"), W.doc("a1", "w9 w9")]
CLEAN_B = [W.doc("b0", " w7 w8 more text"), W.doc("b1", "w2 w9")]
PLANTED = [W.doc("c0", " w8 w8 other text"), W.doc("c1", HELD[0])]


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def commit(tmp_path, store, cfg, dic, pid, docs, index):
    """One part through Data A's writer in dictionary mode, committed to the store: out/<pid>/<attempt>/ and done/<pid>.json listing
    every file (key, bytes, sha256). index is the part's first shard number: each part of a run has its own block of numbers.
    Returns {shard_id: payload_sha256} of its train shards."""
    work = tmp_path / f"w-{pid}"
    W.sw.main(W.argv(dic, W.part(work, cfg, docs), cfg, work / "shards", extra=("--index", str(index))))
    folder = Path(store) / "out" / pid / "aaaaaaaaaaaa-000"
    shutil.copytree(work / "shards", folder)
    (Path(store) / "done").mkdir(parents=True, exist_ok=True)
    outs = [{"key": f"out/{pid}/aaaaaaaaaaaa-000/{p.name}", "bytes": p.stat().st_size, "sha256": _sha(p)}
            for p in sorted(folder.iterdir()) if p.is_file()]
    (Path(store) / "done" / f"{pid}.json").write_text(json.dumps({"part": pid, "outputs": outs}), encoding="utf-8")
    manifests = [json.loads(p.read_text(encoding="utf-8")) for p in folder.glob("*.json") if sl.is_shard_manifest(p.name)]
    return {m["shard_id"]: m["payload_sha256"] for m in manifests if m.get("split") == "train"}


@pytest.fixture
def leak_check(tmp_path, dic, monkeypatch):
    """heldout_leak_check as view_leak_check loads it, with the stand-in dictionary's byte-table pin."""
    pins = tmp_path / "pins.json"
    pins.write_text(json.dumps({dic.dictionary_sha256: {"byte_table_sha256": dic.pin, "rows": len(dic.rows)}}), encoding="utf-8")
    module = V.load_heldout_leak_check()
    monkeypatch.setattr(module, "PINS", pins)
    monkeypatch.setattr(V, "load_heldout_leak_check", lambda: module)
    held = tmp_path / "heldout.jsonl"
    held.write_text("".join(json.dumps({"text": t}) + "\n" for t in HELD), encoding="utf-8")
    return held


def check_view(dic, view, held, out):
    code = V.main(["--view", str(view), "--heldout", str(held), "--tokenizer", str(dic.package / "tokenizer_p1536.json"),
                   "--byte-table", str(dic.byte_table), "--out", str(out)])
    summary = out / "leak_summary.json"
    return code, (json.loads(summary.read_text(encoding="utf-8")) if summary.is_file() else None)


def guard(held, summary, shards, dic):
    return mixture_source.check_leak_summary(summary, shards, None, heldout_sha256=_sha(held), dictionary_sha256=dic.dictionary_sha256)


def test_a_clean_view_gives_the_summary_the_trainer_accepts(tmp_path, cfg, dic, leak_check):
    store, view = tmp_path / "store", tmp_path / "view"
    shards = {**commit(tmp_path, store, cfg, dic, "pk-a--p0", CLEAN_A, 64), **commit(tmp_path, store, cfg, dic, "pk-a--p1", CLEAN_B, 128)}
    assert fsv.main(["freeze", "--store", str(store), "--view", str(view)]) == 0
    code, s = check_view(dic, view, leak_check, tmp_path / "leak")
    assert code == 0 and s["passed"] is True and s["leaks"]["pairs"] == 0
    assert s["sets"]["train"]["shards"] == len(shards) >= 2          # both parts' folders were read
    assert guard(leak_check, s, shards, dic) == []                   # the trainer's own check accepts it for the loader's shards


def test_a_leak_in_the_view_is_found_and_the_trainer_refuses_the_summary(tmp_path, cfg, dic, leak_check):
    store, view = tmp_path / "store", tmp_path / "view"
    shards = {**commit(tmp_path, store, cfg, dic, "pk-a--p0", CLEAN_A, 192), **commit(tmp_path, store, cfg, dic, "pk-a--p1", PLANTED, 256)}
    assert fsv.main(["freeze", "--store", str(store), "--view", str(view)]) == 0
    code, s = check_view(dic, view, leak_check, tmp_path / "leak")
    assert code == 1 and s["passed"] is False and s["leaks"]["pairs"] >= 1
    assert any("did not pass" in p for p in guard(leak_check, s, shards, dic))


def test_only_the_views_parts_are_checked_not_a_part_committed_after_the_freeze(tmp_path, cfg, dic, leak_check):
    store, view = tmp_path / "store", tmp_path / "view"
    shards = commit(tmp_path, store, cfg, dic, "pk-a--p0", CLEAN_A, 320)
    assert fsv.main(["freeze", "--store", str(store), "--view", str(view)]) == 0
    commit(tmp_path, store, cfg, dic, "pk-a--p1", PLANTED, 384)            # commits after the freeze: in the store, not in the view
    code, s = check_view(dic, view, leak_check, tmp_path / "leak-view")
    assert code == 0 and s["sets"]["train"]["shards"] == len(shards)
    assert guard(leak_check, s, shards, dic) == []
    code, _ = check_view(dic, store, leak_check, tmp_path / "leak-store")    # the live store holds the planted part
    assert code == 1


def test_a_view_whose_committed_file_changed_is_refused_and_nothing_is_written(tmp_path, cfg, dic, leak_check, capsys):
    store, view = tmp_path / "store", tmp_path / "view"
    commit(tmp_path, store, cfg, dic, "pk-a--p0", CLEAN_A, 448)
    assert fsv.main(["freeze", "--store", str(store), "--view", str(view)]) == 0
    manifest = next(p for p in (store / "out" / "pk-a--p0").rglob("*.json") if sl.is_shard_manifest(p.name))
    manifest.write_text(manifest.read_text(encoding="utf-8") + " ", encoding="utf-8")
    code, s = check_view(dic, view, leak_check, tmp_path / "leak")
    assert code == 2 and s is None
    assert "does not check" in capsys.readouterr().out


def test_a_folder_that_is_not_a_view_is_refused(tmp_path, dic, leak_check, capsys):
    code, s = check_view(dic, tmp_path, leak_check, tmp_path / "leak")
    assert code == 2 and s is None
    assert "not a store or a frozen view" in capsys.readouterr().out
