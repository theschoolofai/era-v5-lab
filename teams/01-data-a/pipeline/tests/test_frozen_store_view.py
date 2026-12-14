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
    assert record["parts"] == ["en-a--p0"] and record["catalog_sha256"] == sl.committed_catalog_sha256(store)
    write_part(store, "en-b--p0", "en-b", seed=2)                           # the stream commits another part
    assert sl.committed_catalog_sha256(store) != record["catalog_sha256"]   # the live store has moved on
    assert sl.committed_catalog_sha256(tmp_path / "view") == record["catalog_sha256"]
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
    assert sl.committed_catalog_sha256(tmp_path / "view") == first["catalog_sha256"] and fsv.check(tmp_path / "view") == []


def test_freeze_refuses_a_store_whose_committed_object_is_missing(tmp_path, store):
    next((store / "out").rglob("*.idx.npy")).unlink()
    with pytest.raises(fsv.ViewError, match="does not check"):
        fsv.freeze(store, tmp_path / "view")


def test_the_cli_freezes_and_checks(tmp_path, store, capsys):
    assert fsv.main(["freeze", "--store", str(store), "--view", str(tmp_path / "view")]) == 0
    assert fsv.main(["check", "--view", str(tmp_path / "view")]) == 0
    assert "view OK" in capsys.readouterr().out
