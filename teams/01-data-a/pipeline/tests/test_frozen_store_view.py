"""Tests for pipeline/frozen_store_view.py: a loader that trains while the stream still commits parts.

A made-up synced store (done/ markers naming committed out/<part>/<attempt>/ folders, as stream_v1.py writes it) with tiny shard-v1 files.
The mixture loader fixes its shard list at start and refuses a resume on another one; these tests show that a loader pointed at the live store
cannot resume once another part commits, and that a loader pointed at a frozen view can. No real data and no network.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

PIPELINE = Path(__file__).resolve().parents[1]
TEAMS = PIPELINE.parents[1]
sys.path.insert(0, str(PIPELINE))
sys.path.insert(0, str(TEAMS / "06-performance"))
import frozen_store_view as fsv  # noqa: E402
import store_layout as sl  # noqa: E402

TOKENIZER = hashlib.sha256(b"frozen view test tokenizer").hexdigest()
DICTIONARY = hashlib.sha256(b"frozen view test dictionary").hexdigest()
ENCODER = hashlib.sha256(b"frozen view test encoder").hexdigest()
EOS = 130822


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write_part(store, pid, pack, seed, attempt="aaaaaaaaaaaa-000", shards=2, docs=12):
    """One committed part: its shard files under out/<pid>/<attempt>/ and done/<pid>.json listing every file (key, bytes, sha256)."""
    from dataio.prepare_fineweb import write_shard
    folder = Path(store) / "out" / pid / attempt
    folder.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    for num in range(shards):
        docs_ = [np.concatenate([rng.integers(1, 1000, int(rng.integers(3, 40))), [EOS]]).astype(np.int64) for _ in range(docs)]
        tokens = np.concatenate(docs_)
        starts = np.cumsum([0] + [len(d) for d in docs_]).astype(np.int64)
        sid = f"{pack}-train-{seed * 100 + num:06d}"
        write_shard(folder / f"{sid}.bin", tokens, header_sha256=DICTIONARY)
        np.save(folder / f"{sid}.idx.npy", starts)
        m = {"schema_version": "shard-v1", "dataset_version": "test", "shard_id": sid, "format": "brahmic_u32_v2+doc_index",
             "token_dtype": "uint32", "payload_uri": f"{sid}.bin", "payload_sha256": _sha(folder / f"{sid}.bin"),
             "payload_bytes": 1024 + 4 * len(tokens), "index_uri": f"{sid}.idx.npy", "index_sha256": _sha(folder / f"{sid}.idx.npy"),
             "doc_count": len(docs_), "token_count": len(tokens), "eos_token_id": EOS, "tokenizer_sha256": TOKENIZER,
             "dictionary_sha256": DICTIONARY, "encoder_sha256": ENCODER, "pack_id": pack, "language": "en", "script": "Latn",
             "domain": "english", "capability_lane": "english", "split": "train"}
        (folder / f"{sid}.json").write_text(json.dumps(m, indent=1))
    (Path(store) / "done").mkdir(exist_ok=True)
    outs = [{"key": f"out/{pid}/{attempt}/{p.name}", "bytes": p.stat().st_size, "sha256": _sha(p)} for p in sorted(folder.iterdir())]
    (Path(store) / "done" / f"{pid}.json").write_text(json.dumps({"part": pid, "outputs": outs}))


def loader_config(tmp_path, root):
    table = tmp_path / "bytes.npz"
    if not table.exists():
        np.savez(table, lengths=np.ones(131072, dtype=np.int16), tokenizer_sha256=np.array(TOKENIZER))
    return {"seed": 7, "byte_table": str(table),
            "packing": {"pool": 16, "always_on": {"min_windows": 64, "max_windows": 256, "span_batches": [2, 8], "max_wait_batches": 4}},
            "runtime": {"snapshot_every": 64, "max_open_shards": 256, "resume_check_batches": 2, "index_cache_dir": None},
            "shards": {"roots": [str(root)], "split": "train", "verify": "full", "missing": "error", "tokenizer_sha256": TOKENIZER,
                       "dictionary_sha256": DICTIONARY, "eos_id": EOS, "bos_id": EOS, "pad_id": 130726},
            "stages": [{"from_batch": 0, "seq_len": 32, "rows": 4}], "total_batches": None,
            "weights": {"lanes": {"english": 1.0}, "always_on": []}, "caps": {}}


@pytest.fixture
def store(tmp_path):
    s = tmp_path / "store"
    write_part(s, "en-a--p0", "en-a", seed=1)
    return s


def test_a_view_holds_exactly_the_parts_committed_when_it_was_made(tmp_path, store):
    record = fsv.freeze(store, tmp_path / "view")
    assert record["parts"] == ["en-a--p0"] and record["store_catalog_sha256"] == sl.committed_catalog_sha256(store)
    write_part(store, "en-b--p0", "en-b", seed=2)                           # the stream commits another part
    assert sl.committed_catalog_sha256(store) != record["store_catalog_sha256"]   # the live store has moved on
    assert sl.committed_catalog_sha256(tmp_path / "view") == record["store_catalog_sha256"]
    assert fsv.check(tmp_path / "view") == []
    assert len(sl.committed_manifests(tmp_path / "view", sl.is_shard_manifest)) == 2   # only en-a's two shards


def test_the_loader_on_the_live_store_cannot_resume_after_another_part_commits(tmp_path, store):
    pytest.importorskip("torch")
    from dataio.mixture.loader import MixtureLoader
    cfg = loader_config(tmp_path, store)
    state = MixtureLoader(cfg).state_dict()
    write_part(store, "en-b--p0", "en-b", seed=2)
    with pytest.raises(ValueError, match="manifest"):
        MixtureLoader(cfg).load_state_dict(state)


def test_the_loader_on_a_frozen_view_resumes_after_another_part_commits(tmp_path, store):
    pytest.importorskip("torch")
    from dataio.mixture.loader import MixtureLoader
    fsv.freeze(store, tmp_path / "view")
    cfg = loader_config(tmp_path, tmp_path / "view")
    first = MixtureLoader(cfg)
    state = first.state_dict()
    write_part(store, "en-b--p0", "en-b", seed=2)
    again = MixtureLoader(cfg)
    again.load_state_dict(state)
    assert again.manifest == first.manifest and again.catalog == first.catalog


def test_check_names_a_committed_object_that_changed(tmp_path, store):
    fsv.freeze(store, tmp_path / "view")
    payload = next((store / "out").rglob("*.bin"))
    payload.write_bytes(payload.read_bytes() + b"\0")
    problems = fsv.check(tmp_path / "view")
    assert problems and "bytes" in problems[0]


def test_check_names_a_marker_added_to_the_view(tmp_path, store):
    fsv.freeze(store, tmp_path / "view")
    write_part(store, "en-b--p0", "en-b", seed=2)
    (tmp_path / "view" / "done" / "en-b--p0.json").write_bytes((store / "done" / "en-b--p0.json").read_bytes())
    problems = fsv.check(tmp_path / "view")
    assert any("added ['en-b--p0']" in p for p in problems)


def test_freeze_refuses_a_folder_that_is_not_empty_and_a_folder_that_is_not_a_store(tmp_path, store):
    (tmp_path / "used").mkdir()
    (tmp_path / "used" / "x").write_text("x")
    with pytest.raises(fsv.ViewError, match="not empty"):
        fsv.freeze(store, tmp_path / "used")
    with pytest.raises(fsv.ViewError, match="not a synced store"):
        fsv.freeze(tmp_path / "used", tmp_path / "view")


def test_a_second_freeze_into_the_same_view_is_refused_and_leaves_the_view_as_it_was(tmp_path, store):
    """Restarts reuse the view: a launch script that freezes again on restart gets a refusal, not a new, larger view."""
    first = fsv.freeze(store, tmp_path / "view")
    write_part(store, "en-b--p0", "en-b", seed=2)
    with pytest.raises(fsv.ViewError, match="not empty"):
        fsv.freeze(store, tmp_path / "view")
    assert sl.committed_catalog_sha256(tmp_path / "view") == first["store_catalog_sha256"] and fsv.check(tmp_path / "view") == []


def test_freeze_refuses_a_store_whose_committed_object_is_missing(tmp_path, store):
    next((store / "out").rglob("*.idx.npy")).unlink()
    with pytest.raises(fsv.ViewError, match="does not check"):
        fsv.freeze(store, tmp_path / "view")


def test_the_cli_freezes_and_checks(tmp_path, store, capsys):
    assert fsv.main(["freeze", "--store", str(store), "--view", str(tmp_path / "view")]) == 0
    assert fsv.main(["check", "--view", str(tmp_path / "view")]) == 0
    assert "view OK" in capsys.readouterr().out


# ---- the loader's pins (#1928, #1939): FROZEN.json publishes the values the loader compares --------------------------------------------

def _loader_on(tmp_path, root, pins, monkeypatch):
    """A V5_PRODUCTION=1 loader on `root`, pinned with `pins` (any of shard_list_sha256 / catalog_sha256)."""
    from dataio.mixture.loader import MixtureLoader
    monkeypatch.setenv("V5_PRODUCTION", "1")
    cfg = loader_config(tmp_path, root)
    cfg["shards"].update(pins)
    return MixtureLoader(cfg)


def test_freeze_records_the_loaders_own_pins_and_a_production_loader_starts_with_them(tmp_path, store, monkeypatch):
    pytest.importorskip("torch")
    from dataio.mixture.shards import catalog_sha256, manifest_sha256, read_shards
    record = fsv.freeze(store, tmp_path / "view")
    pins = record["loader_pins"]
    shards = read_shards([str(tmp_path / "view")], TOKENIZER, EOS, "train", "full", None, dictionary_sha256=DICTIONARY)
    assert pins == {"split": "train", "shards": 2, "shard_list_sha256": manifest_sha256(shards), "catalog_sha256": catalog_sha256(shards)}
    assert pins["catalog_sha256"] != record["store_catalog_sha256"]          # two different values: only loader_pins are loader pins
    loader = _loader_on(tmp_path, tmp_path / "view", {k: pins[k] for k in ("shard_list_sha256", "catalog_sha256")}, monkeypatch)
    assert loader.manifest == pins["shard_list_sha256"] and loader.catalog == pins["catalog_sha256"]


def test_the_store_catalog_is_not_a_loader_pin(tmp_path, store, monkeypatch):
    """The value v1 of this tool published as catalog_sha256: a production loader pinned with it is refused at start."""
    pytest.importorskip("torch")
    record = fsv.freeze(store, tmp_path / "view")
    with pytest.raises(ValueError, match="shards.catalog_sha256 pins"):
        _loader_on(tmp_path, tmp_path / "view", {"catalog_sha256": record["store_catalog_sha256"]}, monkeypatch)


def test_with_the_views_pins_the_live_store_is_refused_at_start_and_the_view_starts_after_another_commit(tmp_path, store, monkeypatch):
    pytest.importorskip("torch")
    pins = fsv.freeze(store, tmp_path / "view")["loader_pins"]
    pin = {k: pins[k] for k in ("shard_list_sha256", "catalog_sha256")}
    write_part(store, "en-b--p0", "en-b", seed=2)                           # the stream commits another part
    with pytest.raises(ValueError, match="shards.shard_list_sha256 pins"):
        _loader_on(tmp_path, store, pin, monkeypatch)
    assert _loader_on(tmp_path, tmp_path / "view", pin, monkeypatch).manifest == pins["shard_list_sha256"]
    assert fsv.check(tmp_path / "view") == []


def test_without_the_trainer_environment_freeze_still_makes_the_view_and_says_how_to_get_the_pins(tmp_path, store, monkeypatch, capsys):
    def no_loader(*a, **k):
        raise ImportError("No module named 'torch'")
    monkeypatch.setattr(fsv, "loader_pins", no_loader)
    assert fsv.main(["freeze", "--store", str(store), "--view", str(tmp_path / "view")]) == 0
    record = json.loads((tmp_path / "view" / "FROZEN.json").read_text())
    assert record["loader_pins"] is None and "pins" in record["loader_pins_note"]
    out = capsys.readouterr().out
    assert "frozen_store_view.py pins --view" in out and fsv.check(tmp_path / "view") == []


def test_the_cli_prints_the_shards_block_and_pins_matches_the_freeze(tmp_path, store, capsys):
    pytest.importorskip("torch")
    assert fsv.main(["freeze", "--store", str(store), "--view", str(tmp_path / "view")]) == 0
    out = capsys.readouterr().out
    pins = json.loads((tmp_path / "view" / "FROZEN.json").read_text())["loader_pins"]
    assert f"shard_list_sha256: {pins['shard_list_sha256']}" in out and f"catalog_sha256: {pins['catalog_sha256']}" in out
    assert fsv.main(["pins", "--view", str(tmp_path / "view")]) == 0


def test_a_view_made_by_the_first_version_still_checks(tmp_path, store):
    record = fsv.freeze(store, tmp_path / "view")
    old = {k: v for k, v in record.items() if k not in ("store_catalog_sha256", "loader_pins", "loader_pins_note")}
    old.update(schema="frozen-store-view-v1", catalog_sha256=record["store_catalog_sha256"])
    (tmp_path / "view" / "FROZEN.json").write_text(json.dumps(old))
    assert fsv.check(tmp_path / "view") == []


def test_check_says_when_it_could_not_compare_the_loader_pins(tmp_path, store, monkeypatch, capsys):
    """Without the trainer environment, check still runs the store-level checks but says the pins were not compared."""
    pytest.importorskip("torch")
    fsv.freeze(store, tmp_path / "view")                                    # pins recorded
    def no_loader(*a, **k):
        raise ImportError("No module named 'torch'")
    monkeypatch.setattr(fsv, "loader_pins", no_loader)
    notes = []
    assert fsv.check(tmp_path / "view", notes) == [] and "loader pins not checked" in notes[0]
    assert fsv.main(["check", "--view", str(tmp_path / "view")]) == 0
    out = capsys.readouterr().out
    assert "NOTE: loader pins not checked" in out and "view OK (loader pins not checked)" in out


# ---- the tokenizer and dictionary pins (follow-up to #1996, #1995): one output for the stage config and cluster.env ----------------

def test_freeze_prints_the_tokenizer_and_dictionary_pins_for_the_stage_config_and_cluster_env(tmp_path, store, monkeypatch, capsys):
    """Read from the manifests alone, so they are printed and recorded even without the trainer environment."""
    def no_loader(*a, **k):
        raise ImportError("No module named 'torch'")
    monkeypatch.setattr(fsv, "loader_pins", no_loader)
    assert fsv.main(["freeze", "--store", str(store), "--view", str(tmp_path / "view")]) == 0
    out = capsys.readouterr().out
    assert f"  tokenizer_sha256: {TOKENIZER}\n" in out and f"  dictionary_sha256: {DICTIONARY}\n" in out
    assert f"\nTOKENIZER_SHA={TOKENIZER}\n" in out and f"\nDICTIONARY_SHA={DICTIONARY}\n" in out
    record = json.loads((tmp_path / "view" / "FROZEN.json").read_text())
    assert record["vocabulary_pins"] == {"tokenizer_sha256": TOKENIZER, "dictionary_sha256": DICTIONARY}
    assert fsv.check(tmp_path / "view") == []


def test_the_printed_shards_block_is_yaml_with_the_manifests_values(tmp_path, store):
    yaml = pytest.importorskip("yaml")
    view = tmp_path / "view"
    fsv.freeze(store, view)
    vocab = fsv.vocabulary_pins(view)
    block = yaml.safe_load(fsv.shards_block(view, None, vocab))["shards"]
    assert block["tokenizer_sha256"] == TOKENIZER and block["dictionary_sha256"] == DICTIONARY
    assert vocab["eos_token_id"] == EOS


def test_a_view_whose_shards_name_two_dictionaries_has_no_vocabulary_pins(tmp_path, store):
    other = tmp_path / "other"
    write_part(other, "en-b--p0", "en-b", seed=2)
    marker = json.loads((other / "done" / "en-b--p0.json").read_text())
    for f in (other / "out" / "en-b--p0" / "aaaaaaaaaaaa-000").glob("*.json"):
        m = json.loads(f.read_text())
        m["dictionary_sha256"] = "c" * 64
        f.write_text(json.dumps(m, indent=1))
    for o in marker["outputs"]:
        p = other / o["key"]
        o["bytes"], o["sha256"] = p.stat().st_size, _sha(p)
    import shutil
    shutil.copytree(other / "out" / "en-b--p0", store / "out" / "en-b--p0")
    (store / "done" / "en-b--p0.json").write_text(json.dumps(marker))
    with pytest.raises(fsv.ViewError, match="2 values of dictionary_sha256"):
        fsv.vocabulary_pins(store)
    record = fsv.freeze(store, tmp_path / "view")
    assert record["vocabulary_pins"] is None


def test_pins_prints_the_cluster_env_lines_and_names_a_changed_record(tmp_path, store, capsys):
    pytest.importorskip("torch")
    view = tmp_path / "view"
    assert fsv.main(["freeze", "--store", str(store), "--view", str(view)]) == 0
    capsys.readouterr()
    assert fsv.main(["pins", "--view", str(view)]) == 0
    out = capsys.readouterr().out
    assert f"TOKENIZER_SHA={TOKENIZER}" in out and f"DICTIONARY_SHA={DICTIONARY}" in out
    record = json.loads((view / "FROZEN.json").read_text())
    record["vocabulary_pins"]["dictionary_sha256"] = "c" * 64
    (view / "FROZEN.json").write_text(json.dumps(record))
    assert fsv.main(["pins", "--view", str(view)]) == 1
    assert "vocabulary_pins" in capsys.readouterr().out


# ---- #2261: the tokenizer and dictionary pins without torch, and `check` against FROZEN.json's vocabulary_pins ----------------------

def _no_loader(*a, **k):
    raise ImportError("No module named 'torch'")


def test_pins_without_the_trainer_environment_still_prints_the_tokenizer_and_dictionary_pins(tmp_path, store, monkeypatch, capsys):
    """They are read from the manifests alone. The loader pins are not computed, so `pins` still exits 2 (#2261, point 1)."""
    monkeypatch.setattr(fsv, "loader_pins", _no_loader)
    view = tmp_path / "view"
    assert fsv.main(["freeze", "--store", str(store), "--view", str(view)]) == 0
    capsys.readouterr()
    assert fsv.main(["pins", "--view", str(view)]) == 2
    got = capsys.readouterr()
    assert f"  tokenizer_sha256: {TOKENIZER}\n" in got.out and f"  dictionary_sha256: {DICTIONARY}\n" in got.out
    assert f"\nTOKENIZER_SHA={TOKENIZER}\n" in got.out and f"\nDICTIONARY_SHA={DICTIONARY}\n" in got.out
    assert "loader pins not computed here" in got.out and "shard_list_sha256" not in got.out and "PROBLEM" not in got.out
    assert "REFUSED: ImportError" in got.err


def test_pins_without_the_trainer_environment_names_a_changed_vocabulary_record(tmp_path, store, monkeypatch, capsys):
    monkeypatch.setattr(fsv, "loader_pins", _no_loader)
    view = tmp_path / "view"
    fsv.freeze(store, view)
    record = json.loads((view / "FROZEN.json").read_text())
    record["vocabulary_pins"]["tokenizer_sha256"] = "c" * 64
    (view / "FROZEN.json").write_text(json.dumps(record))
    assert fsv.main(["pins", "--view", str(view)]) == 1
    assert "PROBLEM: the pins differ from FROZEN.json's vocabulary_pins" in capsys.readouterr().out


@pytest.mark.parametrize("key", ["tokenizer_sha256", "dictionary_sha256"])
def test_check_names_a_hand_edit_of_the_vocabulary_pins(tmp_path, store, monkeypatch, capsys, key):
    """The store catalog covers the manifests, not FROZEN.json, so before #2261 (point 2) only `pins` caught this edit."""
    monkeypatch.setattr(fsv, "loader_pins", _no_loader)
    view = tmp_path / "view"
    fsv.freeze(store, view)
    assert fsv.check(view) == []
    record = json.loads((view / "FROZEN.json").read_text())
    record["vocabulary_pins"][key] = "c" * 64
    (view / "FROZEN.json").write_text(json.dumps(record))
    problems = fsv.check(view)
    assert len(problems) == 1 and key in problems[0] and "vocabulary_pins" in problems[0]
    assert fsv.main(["check", "--view", str(view)]) == 1
    assert "PROBLEM:" in capsys.readouterr().out
