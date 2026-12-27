"""finish_data_a.py step 8, the freeze (TSAI's row 28a ruling on #1996): "complete release. The finish step freezes the verified store
once and writes the view path and both pins into the finish receipt. Later parts at a stage boundary are not used."

The step runs for the main run's case, minhash off and dictionary mode, so these tests use dictionary shards: Data A's shard writer in
dictionary mode, with the stand-in dictionary, encoder and byte table of its own tests (test_writer_byte_table.py), committed to a made-up
synced store (done/ markers listing out/<part>/<attempt>/ files, as stream_v1.py writes them). The step's commands are the finish's own
(freeze_commands), run as the finish runs them (run_command: python -I, from the repository root), and the links are the finish's own
(check_step). The pins are compared with frozen_store_view.loader_pins, Team 6's own functions. The whole finish on a p1536 store, where
this step is skipped, is in test_finish_data_a.py.

  python -m pytest teams/01-data-a/pipeline/tests/test_finish_freeze.py -q
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("pyarrow")
PIPELINE = Path(__file__).resolve().parents[1]
TEAMS = PIPELINE.parents[1]
sys.path.insert(0, str(PIPELINE))
sys.path.insert(0, str(TEAMS / "01-data-a" / "shards" / "tests"))
import finish_data_a as fin  # noqa: E402
import frozen_store_view as fsv  # noqa: E402
import test_writer_byte_table as W  # noqa: E402  (Data A's dictionary mode: a part, the writer and its words)
from test_writer_byte_table import cfg, dic, run  # noqa: E402,F401  (its fixtures: the cleaner config, the stand-in dictionary)


def loader_importable():
    return subprocess.run([sys.executable, "-I", "-c", "import torch"], capture_output=True).returncode == 0


# the step runs frozen_store_view.py with python -I, and the pins import Team 6's loader (torch); the stand-in encoder is a shell script
pytestmark = [pytest.mark.skipif(not loader_importable(), reason="the pins need Team 6's loader (torch) importable with python -I"),
              pytest.mark.skipif(os.name == "nt", reason="Data A's stand-in encoder is a shell script")]
DOCS = {"pk-a--part-00000": [W.doc("a0", " w5 w6 another text"), W.doc("a1", "w9 w9")],
        "pk-a--part-00001": [W.doc("b0", " w7 w8 more text"), W.doc("b1", "w2 w9")],
        "pk-b--part-00000": [W.doc("c0", " w8 w8 other text"), W.doc("c1", "w3 w4")]}


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def commit(tmp_path, store, cfg, dic, pid, index):
    """One part through Data A's writer in dictionary mode, committed to the store: out/<pid>/<attempt>/ and done/<pid>.json listing every
    file (key, bytes, sha256). index is the part's first shard number: each part has its own block of numbers."""
    work = tmp_path / f"w-{pid}"
    W.sw.main(W.argv(dic, W.part(work, cfg, DOCS[pid]), cfg, work / "shards", extra=("--index", str(index))))
    folder = Path(store) / "out" / pid / "aaaaaaaaaaaa-000"
    shutil.copytree(work / "shards", folder)
    (Path(store) / "done").mkdir(parents=True, exist_ok=True)
    outs = [{"key": f"out/{pid}/aaaaaaaaaaaa-000/{p.name}", "bytes": p.stat().st_size, "sha256": _sha(p)}
            for p in sorted(folder.iterdir()) if p.is_file()]
    (Path(store) / "done" / f"{pid}.json").write_text(json.dumps({"part": pid, "outputs": outs}), encoding="utf-8")


@pytest.fixture
def store(tmp_path, cfg, dic):
    """A verified store of three dictionary-mode parts, and the finish's config keys the step reads."""
    s = tmp_path / "store"
    for i, pid in enumerate(DOCS):
        commit(tmp_path, s, cfg, dic, pid, 64 * (i + 1))
    conf = {"store": str(s), "view": str(tmp_path / "train_view"), "out": str(tmp_path / "finish"),
            "shards": {"tokenizer": None, "dictionary": str(dic.package)}}
    (tmp_path / "finish" / "logs").mkdir(parents=True)
    return conf


def step(conf, parts, state=None):
    """Step 8 as finish() runs it: its commands, their exit codes, then the links (Failed when one does not hold). `state` is what finish()
    passes: on a resume, the FROZEN.json sha256 of the last successful freeze (bound_frozen_sha256)."""
    cmds = fin.freeze_commands(conf, sys.executable, (state or {}).get("bound_frozen_sha256"))   # as finish() builds them
    codes = [fin.run_command(c, Path(conf["out"]) / "logs" / "freeze.log") for c in cmds]
    return [c[3] for c in cmds], codes, (lambda: fin.check_step("freeze", conf, {"out": conf["out"] + "/r2b"}, parts, state or {}))


def test_the_step_freezes_the_verified_store_and_records_the_view_and_both_loader_pins(store):
    parts = sorted(DOCS)
    names, codes, links = step(store, parts)
    assert names == ["freeze", "check"] and codes == [0, 0]
    got = links()
    view = Path(store["view"])
    pins = fsv.loader_pins(view)                     # Team 6's own values, computed again here
    assert got["loader_pins"] == pins and pins["shards"] >= 3 and pins["split"] == "train"
    assert got["view"] == str(view.resolve()) and got["part_count"] == 3
    assert got["frozen_sha256"] == _sha(view / fin.FROZEN) and fsv.check(view) == []


def test_a_resume_only_checks_the_view_and_a_part_committed_later_is_not_in_it(store, tmp_path, cfg, dic):
    parts = sorted(DOCS)
    step(store, parts)
    view = Path(store["view"])
    before = (view / fin.FROZEN).read_bytes()
    first = fin.check_step("freeze", store, {"out": "r2b"}, parts, {})
    DOCS["pk-c--part-00000"] = [W.doc("d0", " w1 w2 a later part")]
    try:
        commit(tmp_path, store["store"], cfg, dic, "pk-c--part-00000", 512)   # commits after the freeze: in the store, not the view
    finally:
        del DOCS["pk-c--part-00000"]
    names, codes, links = step(store, parts)
    assert names == ["check"] and codes == [0]                                 # never frozen again
    assert (view / fin.FROZEN).read_bytes() == before and links() == first
    assert not (view / "done" / "pk-c--part-00000.json").exists()


def test_a_view_that_does_not_hold_every_queued_part_is_refused(store, tmp_path):
    names, codes, links = step(store, sorted(DOCS) + ["pk-z--part-00000"])     # a queued part the view does not hold
    assert codes == [0, 0]
    with pytest.raises(fin.Failed, match=r"the view holds 3 parts, the queue has 4 \(not in the view: \['pk-z--part-00000'\]"):
        links()


def test_a_done_marker_that_changed_in_the_store_after_the_freeze_is_refused(store):
    parts = sorted(DOCS)
    _, codes, links = step(store, parts)
    marker = Path(store["store"]) / "done" / "pk-b--part-00000.json"
    marker.write_text(json.dumps({**json.loads(marker.read_text(encoding="utf-8")), "note": "rewritten"}), encoding="utf-8")
    with pytest.raises(fin.Failed, match=r"done markers that differ from the store's now .*pk-b--part-00000"):
        links()


def test_a_view_of_another_store_is_refused(store, tmp_path):
    other = tmp_path / "other_store"
    shutil.copytree(store["store"], other)
    fsv.freeze(other, store["view"])
    names, codes, links = step(store, sorted(DOCS))
    assert names == ["check"] and codes == [0]
    with pytest.raises(fin.Failed, match="the view was frozen from .*other_store, not this run's store"):
        links()


def test_without_team_6s_loader_the_view_has_no_pins_and_the_step_fails_naming_torch_and_the_ruling(store, monkeypatch):
    def no_loader(view, split="train"):
        raise ImportError("No module named 'torch'")
    monkeypatch.setattr(fsv, "loader_pins", no_loader)
    assert fsv.freeze(store["store"], store["view"])["loader_pins"] is None   # what freeze records where torch is missing
    monkeypatch.undo()
    with pytest.raises(fin.Failed) as e:
        fin.check_step("freeze", store, {"out": "r2b"}, sorted(DOCS), {})
    assert "no loader pins" in str(e.value) and "torch" in str(e.value) and "#1996" in str(e.value)
    assert "remove" in str(e.value)


def test_a_view_folder_left_by_a_freeze_that_stopped_is_refused(store):
    (Path(store["view"]) / "done").mkdir(parents=True)                       # no FROZEN.json: freeze runs, and refuses
    names, codes, _ = step(store, sorted(DOCS))
    assert names == ["freeze", "check"] and codes[0] == 2
    assert "is not empty" in (Path(store["out"]) / "logs" / "freeze.log").read_text(encoding="utf-8")


@pytest.mark.parametrize("minhash_off, dictionary, reason", [(False, "dict", fin.STAMPED_STORE), (True, None, fin.TOKENIZER_MODE),
                                                              (False, None, fin.STAMPED_STORE), (True, "dict", None)])
def test_the_step_runs_only_for_the_main_runs_case_minhash_off_and_dictionary_mode(minhash_off, dictionary, reason):
    assert fin.freeze_skipped({"view": "train_view", "shards": {"dictionary": dictionary}}, minhash_off) == reason


@pytest.mark.parametrize("minhash_off, dictionary", [(True, "dict"), (False, "dict"), (True, None), (False, None)])
def test_with_view_null_the_step_never_runs_not_even_in_the_main_runs_case(minhash_off, dictionary):
    """#2309's per-pack finish writes "view": null: its store is a local copy deleted after the receipt, so nothing is frozen from it."""
    assert fin.freeze_skipped({"view": None, "shards": {"dictionary": dictionary}}, minhash_off) == fin.VIEW_NULL


def test_the_training_handover_is_ready_only_with_a_view_and_both_loader_pins():
    pins = {"shard_list_sha256": "a" * 64, "catalog_sha256": "b" * 64}
    assert fin.training_handover({"status": "passed"}, {"view": "v", **pins}) == {"training_handover": "ready"}
    for view in (None, {"view": "v"}, {"view": "v", **pins, "catalog_sha256": None}, {"view": "v", **pins, "shard_list_sha256": "x"}):
        got = fin.training_handover({"status": "passed"}, view)
        assert got["training_handover"] == "blocked" and got["training_handover_reason"]
    assert fin.training_handover({"status": "skipped", "reason": fin.VIEW_NULL}, None) == {
        "training_handover": "blocked", "training_handover_reason": fin.VIEW_NULL}


# --- Data A review on #2267 (19 Dec): the frozen markers are exactly the queued parts, and a resumed freeze is bound to the last good one ---

def reseal(view, claimed_parts):
    """Rewrite FROZEN.json to match the view's done/ as it now is (markers, store catalog, loader pins), while its "parts" claims
    `claimed_parts`: a view that frozen_store_view.py check passes, but whose frozen markers are not the parts it claims."""
    f = Path(view) / fin.FROZEN
    rec = json.loads(f.read_text(encoding="utf-8"))
    rec["markers_sha256"] = {m.stem: _sha(m) for m in sorted((Path(view) / "done").glob("*.json"))}
    rec["store_catalog_sha256"] = fsv.sl.committed_catalog_sha256(Path(view))
    rec["loader_pins"] = fsv.loader_pins(Path(view))
    rec["parts"], rec["part_count"] = sorted(claimed_parts), len(claimed_parts)
    f.write_text(json.dumps(rec, indent=1, sort_keys=True), encoding="utf-8")


def test_data_a_review_an_incomplete_view_is_refused_even_when_its_frozen_record_claims_every_queued_part(store):
    parts = sorted(DOCS)
    step(store, parts)
    view = Path(store["view"])
    (view / "done" / "pk-b--part-00000.json").unlink()                      # a frozen marker gone ...
    reseal(view, parts)                                                       # ... and FROZEN.json still claiming all three parts
    assert fsv.check(view) == []                                              # the view reads as its record says
    names, codes, links = step(store, parts)
    assert names == ["check"] and codes == [0]
    with pytest.raises(fin.Failed, match=r"not exactly the queued parts: 2 marker files, 2 in FROZEN.json's markers_sha256, 3 queued "
                                         r"\(queued, no marker: \['pk-b--part-00000'\]"):
        links()


def test_data_a_review_a_view_with_a_marker_of_a_part_not_queued_is_refused(store, tmp_path, cfg, dic):
    parts = sorted(DOCS)
    DOCS["pk-c--part-00000"] = [W.doc("d0", " w1 w2 a part that is not queued")]
    try:
        commit(tmp_path, store["store"], cfg, dic, "pk-c--part-00000", 512)
    finally:
        del DOCS["pk-c--part-00000"]
    step(store, parts)                                                        # the view freezes all four committed parts
    view = Path(store["view"])
    reseal(view, parts)                                                       # FROZEN.json claims only the three queued ones
    names, codes, links = step(store, parts)
    assert names == ["check"] and codes == [0]
    with pytest.raises(fin.Failed, match=r"not exactly the queued parts: 4 marker files, .*marker, not queued: \['pk-c--part-00000'\]"):
        links()


def test_data_a_review_a_view_replaced_after_a_successful_freeze_is_refused_on_the_resume(store):
    import datetime
    parts = sorted(DOCS)
    _, codes, links = step(store, parts)
    first = links()["frozen_sha256"]
    view = Path(store["view"])
    shutil.rmtree(view)
    fsv.freeze(store["store"], view, now=datetime.datetime(2026, 12, 31, tzinfo=datetime.timezone.utc))   # the same store, frozen again
    assert fsv.check(view) == [] and _sha(view / fin.FROZEN) != first
    names, codes, links = step(store, parts, {"bound_frozen_sha256": first})
    assert names == ["check"] and codes == [0]
    with pytest.raises(fin.Failed, match=r"not the .* that the last successful finish in this out folder recorded: the view was replaced"):
        links()
    assert step(store, parts, {"bound_frozen_sha256": _sha(view / fin.FROZEN)})[2]()["frozen_sha256"] == _sha(view / fin.FROZEN)


def test_data_a_review_the_binding_comes_from_the_last_successful_freeze_and_survives_a_failed_run():
    good = {"steps": {"freeze": {"status": "passed", "checked": {"frozen_sha256": "a" * 64}}}}
    assert fin.bound_frozen_sha256(good) == "a" * 64
    failed_later = {"status": "failed", "failed_step": "store_check", "steps": {"store_check": {"status": "failed"}}, "bound_frozen_sha256": "a" * 64}
    assert fin.bound_frozen_sha256(failed_later) == "a" * 64                  # a run that failed before step 8 keeps the binding
    assert fin.bound_frozen_sha256({}) is None                                 # no earlier receipt: the first freeze
    assert fin.bound_frozen_sha256({"steps": {"freeze": {"status": "failed", "checked": {"frozen_sha256": "a" * 64}}}}) is None
    assert fin.bound_frozen_sha256({"bound_frozen_sha256": "not hex"}) is None


def test_data_a_review_a_view_lost_after_a_successful_freeze_is_never_made_again(store):
    """#2267 review (21 Dec): with a successful freeze recorded, a resume whose view is gone schedules only check, which fails
    and creates nothing; freeze is never scheduled again (a view is made once, #1996 row 28a)."""
    parts = sorted(DOCS)
    _, codes, links = step(store, parts)
    first = links()["frozen_sha256"]
    view = Path(store["view"])
    shutil.rmtree(view)
    names, codes, links = step(store, parts, {"bound_frozen_sha256": first})
    assert names == ["check"] and codes[0] != 0                                # no freeze scheduled; check finds no view
    assert not (view / fin.FROZEN).exists()                                   # and nothing made one
    with pytest.raises(fin.Failed):
        links()
    assert fin.freeze_commands(store, sys.executable)[0][3] == "freeze"       # without a recorded freeze, the first run freezes
