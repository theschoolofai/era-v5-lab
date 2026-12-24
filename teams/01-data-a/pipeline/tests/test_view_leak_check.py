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


def commit(tmp_path, store, cfg, dic, pid, docs, index, drop=(), edit=None):
    """One part through Data A's writer in dictionary mode, committed to the store: out/<pid>/<attempt>/ and done/<pid>.json listing
    every file (key, bytes, sha256). index is the part's first shard number: each part of a run has its own block of numbers. drop:
    manifest keys taken out of its train shard manifests before the done marker is written (so the marker lists them as they are);
    edit: a change made to each of them the same way. Returns {shard_id: payload_sha256} of its train shards (string IDs only)."""
    work = tmp_path / f"w-{pid}"
    W.sw.main(W.argv(dic, W.part(work, cfg, docs), cfg, work / "shards", extra=("--index", str(index))))
    folder = Path(store) / "out" / pid / "aaaaaaaaaaaa-000"
    shutil.copytree(work / "shards", folder)
    for p in sorted(folder.glob("*.json")) if drop or edit else ():
        m = json.loads(p.read_text(encoding="utf-8"))
        if sl.is_shard_manifest(p.name) and m.get("split") == "train":
            m = {k: v for k, v in m.items() if k not in drop}
            if edit:
                edit(m)
            p.write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")
    (Path(store) / "done").mkdir(parents=True, exist_ok=True)
    outs = [{"key": f"out/{pid}/aaaaaaaaaaaa-000/{p.name}", "bytes": p.stat().st_size, "sha256": _sha(p)}
            for p in sorted(folder.iterdir()) if p.is_file()]
    (Path(store) / "done" / f"{pid}.json").write_text(json.dumps({"part": pid, "outputs": outs}), encoding="utf-8")
    manifests = [json.loads(p.read_text(encoding="utf-8")) for p in folder.glob("*.json") if sl.is_shard_manifest(p.name)]
    return {m["shard_id"]: m["payload_sha256"] for m in manifests if m.get("split") == "train" and isinstance(m.get("shard_id"), str)}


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


def test_the_live_store_is_refused_only_a_frozen_view_is_checked(tmp_path, cfg, dic, leak_check, capsys):
    store = tmp_path / "store"
    commit(tmp_path, store, cfg, dic, "pk-a--p0", PLANTED, 400)             # the live store even holds a leak: it is still refused
    code, s = check_view(dic, store, leak_check, tmp_path / "leak-store")
    assert code == 2 and s is None
    assert "not a frozen view (no FROZEN.json)" in capsys.readouterr().out


def test_a_done_marker_changed_after_the_freeze_is_refused(tmp_path, cfg, dic, leak_check, capsys):
    store, view = tmp_path / "store", tmp_path / "view"
    commit(tmp_path, store, cfg, dic, "pk-a--p0", CLEAN_A, 464)
    assert fsv.main(["freeze", "--store", str(store), "--view", str(view)]) == 0
    marker = view / "done" / "pk-a--p0.json"
    marker.write_text(marker.read_text(encoding="utf-8") + "\n", encoding="utf-8")   # same outputs, but not the frozen bytes
    code, s = check_view(dic, view, leak_check, tmp_path / "leak")
    assert code == 2 and s is None
    assert "done markers differ from the freeze" in capsys.readouterr().out


def test_a_shard_manifest_no_done_marker_lists_is_refused(tmp_path, cfg, dic, leak_check, capsys):
    """heldout_leak_check reads every manifest of a folder: an unlisted one in a view folder would be checked, so it is refused."""
    store, view = tmp_path / "store", tmp_path / "view"
    commit(tmp_path, store, cfg, dic, "pk-a--p0", CLEAN_A, 480)
    assert fsv.main(["freeze", "--store", str(store), "--view", str(view)]) == 0
    listed = sl.committed_manifests(view, sl.is_shard_manifest)
    extra = Path(listed[0]).parent / "pk-a-train-999999.json"           # a manifest name the loader would accept, not in any marker
    shutil.copy(listed[0], extra)
    assert sl.is_shard_manifest(extra.name)
    code, s = check_view(dic, view, leak_check, tmp_path / "leak")
    assert code == 2 and s is None
    assert "not listed by a done marker" in capsys.readouterr().out


PICK = {   # case: the line view_leak_check refuses with
    "new_shard_id": "heldout_leak_check would read 1 train shard(s) that no done marker lists",
    "left_out": "heldout_leak_check would leave out 1 committed train shard(s)",
    "replaced": "heldout_leak_check would read another file than the committed manifest for 1 train shard(s)",
}


@pytest.mark.parametrize("case", PICK)
def test_a_train_shard_the_checker_would_pick_that_is_not_the_committed_one_is_refused(tmp_path, cfg, dic, leak_check, capsys, case):
    """Review of 43ece438: shard_folders() finds unlisted manifests by name (<pack>-<split>-<6 digits>.json), but heldout_leak_check
    picks train shards by content (every *.json with the manifest fields and split train). Its pick must be exactly the view's committed
    train manifests. Two parts; the second's manifest is the one the case is about:
      new_shard_id  extra.json, its fields with another shard_id, no done marker listing it: read as one more shard
      left_out      its committed manifest has no sample_metadata_sha256 (a field the checker needs): the shard would be left out
      replaced      as left_out, plus extra.json with that shard's full fields: the checker would read extra.json instead"""
    store, view = tmp_path / "store", tmp_path / "view"
    commit(tmp_path, store, cfg, dic, "pk-a--p0", CLEAN_A, 528)
    second = commit(tmp_path, store, cfg, dic, "pk-a--p1", CLEAN_B, 560, drop=() if case == "new_shard_id" else ("sample_metadata_sha256",))
    assert fsv.main(["freeze", "--store", str(store), "--view", str(view)]) == 0
    manifest = next(Path(p) for p in sl.committed_manifests(view, sl.is_shard_manifest)
                    if json.loads(Path(p).read_text(encoding="utf-8"))["shard_id"] in second)
    m = json.loads(manifest.read_text(encoding="utf-8"))
    if case == "new_shard_id":
        (manifest.parent / "extra.json").write_text(json.dumps({**m, "shard_id": "pk-a-train-999998"}), encoding="utf-8")
    elif case == "replaced":
        full = {**m, "sample_metadata_sha256": _sha(manifest.parent / m["sample_metadata_uri"])}
        (manifest.parent / "extra.json").write_text(json.dumps(full), encoding="utf-8")
    code, s = check_view(dic, view, leak_check, tmp_path / "leak")
    assert code == 2 and s is None
    assert PICK[case] in capsys.readouterr().out


@pytest.mark.parametrize("incomplete", ["first", "second"])
def test_two_committed_train_manifests_with_one_shard_id_are_refused(tmp_path, cfg, dic, leak_check, capsys, incomplete):
    """Data A lead on #2260 (f03c99bf): two parts committed with the same shard numbers give two committed train manifests with one
    shard_id. When the first lacks a field the checker needs, the checker skips it and picks the second; a {shard_id: manifest} map of
    the committed manifests kept only the second, so the two agreed and a committed shard went unchecked. Either order is refused."""
    store, view = tmp_path / "store", tmp_path / "view"
    lacks = ("sample_metadata_sha256",)
    a = commit(tmp_path, store, cfg, dic, "pk-a--p0", CLEAN_A, 704, drop=lacks if incomplete == "first" else ())
    b = commit(tmp_path, store, cfg, dic, "pk-a--p1", CLEAN_B, 704, drop=lacks if incomplete == "second" else ())
    assert set(a) & set(b)                                                 # one shard_id in both parts
    assert fsv.main(["freeze", "--store", str(store), "--view", str(view)]) == 0
    code, s = check_view(dic, view, leak_check, tmp_path / "leak")
    assert code == 2 and s is None
    assert "two committed train manifests have shard_id" in capsys.readouterr().out


MISSING = object()
BAD_SHARD_ID = {   # a committed train manifest's shard_id that is not a nonempty string
    "a list": ["pk-a-train-000000"],
    "an object": {"id": "pk-a-train-000000"},
    "a number": 7,
    "null": None,
    "empty": "",
    "missing": MISSING,
}


@pytest.mark.parametrize("case", BAD_SHARD_ID)
def test_a_committed_train_manifest_whose_shard_id_is_not_a_nonempty_string_is_refused(tmp_path, cfg, dic, leak_check, capsys,
                                                                                         monkeypatch, case):
    """Data A lead on #2415: check_pick() keys its map by shard_id, so a list or an object stopped it with a TypeError. Every
    shard_id that is not a nonempty string is now refused (exit 2, nothing written), naming the manifest. The view is frozen as
    where Team 6's loader does not import (no loader pins), since the loader's own read_shards stops on a list or an object
    with a TypeError of its own when freeze computes the pins, and as before freeze refused such a store (the follow-up PR to
    #2415: refuse_bad_shard_ids), so the test has a view of it to check."""
    def no_loader(*a, **k):
        raise ImportError("No module named 'torch'")
    monkeypatch.setattr(fsv, "loader_pins", no_loader)
    monkeypatch.setattr(fsv, "refuse_bad_shard_ids", lambda paths: None, raising=False)
    store, view = tmp_path / "store", tmp_path / "view"
    bad = BAD_SHARD_ID[case]
    commit(tmp_path, store, cfg, dic, "pk-a--p0", CLEAN_A, 720,
           edit=(lambda m: m.pop("shard_id")) if bad is MISSING else (lambda m: m.update(shard_id=bad)))
    assert fsv.main(["freeze", "--store", str(store), "--view", str(view)]) == 0
    code, s = check_view(dic, view, leak_check, tmp_path / "leak")
    assert code == 2 and s is None
    out = capsys.readouterr().out
    assert "has shard_id" in out and "not a nonempty string" in out


def test_a_second_manifest_for_a_committed_shard_is_refused_before_the_check_runs(tmp_path, cfg, dic, leak_check, capsys):
    """extra.json with a committed manifest's fields and the same shard_id: heldout_leak_check's train_shards() refuses a shard_id
    twice. The wrapper now asks it before the check runs, so it is refused there, with the checker's own words, and the run
    (its "shard folders in the view" line) never starts."""
    store, view = tmp_path / "store", tmp_path / "view"
    commit(tmp_path, store, cfg, dic, "pk-a--p0", CLEAN_A, 624)
    assert fsv.main(["freeze", "--store", str(store), "--view", str(view)]) == 0
    manifest = next(Path(p) for p in sl.committed_manifests(view, sl.is_shard_manifest)
                    if json.loads(Path(p).read_text(encoding="utf-8"))["split"] == "train")
    shutil.copy(manifest, manifest.parent / "extra.json")
    code, s = check_view(dic, view, leak_check, tmp_path / "leak")
    out = capsys.readouterr().out
    assert code == 2 and s is None
    assert "appears twice" in out and "shard folders in the view" not in out


def test_a_json_file_that_is_not_a_train_manifest_beside_the_shards_is_not_refused(tmp_path, cfg, dic, leak_check):
    """The near miss: a JSON file no done marker lists but without a manifest's fields (and the writer's quality reports) is not a
    shard heldout_leak_check would read, so the view checks and the trainer accepts the summary for the loader's shards."""
    store, view = tmp_path / "store", tmp_path / "view"
    shards = commit(tmp_path, store, cfg, dic, "pk-a--p0", CLEAN_A, 592)
    assert fsv.main(["freeze", "--store", str(store), "--view", str(view)]) == 0
    folder = Path(sl.committed_manifests(view, sl.is_shard_manifest)[0]).parent
    (folder / "notes.json").write_text(json.dumps({"shard_id": "pk-a-train-999997", "split": "train"}), encoding="utf-8")
    assert any(p.name.endswith(".quality_report.json") for p in folder.iterdir())
    code, s = check_view(dic, view, leak_check, tmp_path / "leak")
    assert code == 0 and s["sets"]["train"]["shards"] == len(shards)
    assert guard(leak_check, s, shards, dic) == []


def test_a_refused_rerun_leaves_no_summary_from_an_earlier_passing_run(tmp_path, cfg, dic, leak_check, capsys):
    store, view, out = tmp_path / "store", tmp_path / "view", tmp_path / "leak"
    commit(tmp_path, store, cfg, dic, "pk-a--p0", CLEAN_A, 496)
    assert fsv.main(["freeze", "--store", str(store), "--view", str(view)]) == 0
    code, s = check_view(dic, view, leak_check, out)
    assert code == 0 and s["passed"] is True and (out / "leaks.csv").is_file()
    marker = view / "done" / "pk-a--p0.json"
    marker.write_text(marker.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    code, s = check_view(dic, view, leak_check, out)                       # same --out, the view no longer checks
    assert code == 2 and s is None and not (out / "leaks.csv").exists()
    assert "removed leak_summary.json, leaks.csv of an earlier run" in capsys.readouterr().out


def test_a_run_prints_its_time_for_the_rehearsal_record(tmp_path, cfg, dic, leak_check, capsys):
    store, view = tmp_path / "store", tmp_path / "view"
    commit(tmp_path, store, cfg, dic, "pk-a--p0", CLEAN_A, 512)
    assert fsv.main(["freeze", "--store", str(store), "--view", str(view)]) == 0
    code, _ = check_view(dic, view, leak_check, tmp_path / "leak")
    assert code == 0
    assert "heldout_leak_check: exit 0, 1 shard folders," in capsys.readouterr().out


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
