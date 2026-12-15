"""The streamed-store fixture of test_global_dedup.py (stream_store, write_done_marker) writes done markers the way stream_v1.py does.

#1672 (V3-LD-002) made the store reading strict: a done marker with no `outputs` is refused, there is no fallback to a folder
listing. The fixture wrote {"part": <id>} only, so every test built on it stopped at "the done marker lists no outputs". These tests
pin the fixture to the real writer instead of to the reader's current wording: the `outputs` of a fixture marker are exactly what
Team 2's own upload_verified() returns for the same files, and the production strict reader accepts the marker and finds every
listed object on disk with the listed size and sha256.

  python -B -m pytest -p no:cacheprovider teams/01-data-a/dedup/tests/test_global_dedup_fixture_marker.py -q
"""
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pytest

from test_global_dedup import ATTEMPT, mh, run_gd, sample, sign_all, store_layout, stream_config, stream_store, write

STREAM_V1 = Path(__file__).resolve().parents[3] / "02-data-b" / "pipeline" / "stream_v1.py"  # Team 2's writer (standard library only at import)


def real_writer():
    spec = importlib.util.spec_from_file_location("stream_v1_for_fixture_marker", STREAM_V1)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def built(tmp_path, **kw):
    parts = sample()
    write(tmp_path, parts)
    sign_all(tmp_path, parts)
    return stream_store(tmp_path, parts, **kw), parts


def test_the_fixture_outputs_are_what_stream_v1_upload_verified_lists_for_the_same_files(tmp_path):
    sv1 = real_writer()
    store, parts = built(tmp_path)
    for marker_file in sorted((store / "done").glob("*.json")):
        pid = marker_file.stem
        marker = json.loads(marker_file.read_text())
        out = tmp_path / "work" / pid                                           # the last stage's output folder of that part
        shutil.copytree(store / "out" / pid / ATTEMPT, out)
        real_store = sv1.LocalStore(tmp_path / "real_store")
        outputs, left = sv1.upload_verified({"part": pid}, out, real_store, allow=["*"], inputs=set(), skip=(),
                                            prefix=f"out/{pid}/{ATTEMPT}")
        assert left == [] and outputs, pid
        assert marker["outputs"] == outputs, pid                                # same keys, bytes, sha256, same order
        assert marker["part"] == pid and marker["attempt"] == ATTEMPT


def test_the_strict_store_reading_accepts_every_fixture_marker_and_finds_the_listed_objects(tmp_path):
    store, parts = built(tmp_path)
    objs = store_layout.committed_objects(store)
    assert objs and {p for p, *_ in objs} == {m.stem for m in (store / "done").glob("*.json")}
    for part, key, nbytes, sha in objs:
        path = store / key
        assert path.is_file() and path.stat().st_size == nbytes and mh.sha256_file(path) == sha, key
        folder, layout, problems = store_layout.upload_dir(store, part)
        assert problems == [] and layout == "attempt" and folder == store / "out" / part / ATTEMPT


def test_the_legacy_layout_is_still_available_and_is_read_as_legacy(tmp_path):
    store, parts = built(tmp_path, attempt=None)
    for marker_file in sorted((store / "done").glob("*.json")):
        pid = marker_file.stem
        marker = json.loads(marker_file.read_text())
        assert marker["attempt"] is None and all(o["key"].startswith(f"out/{pid}/") for o in marker["outputs"])
        folder, layout, problems = store_layout.upload_dir(store, pid)
        assert problems == [] and layout == "legacy" and folder == store / "out" / pid


def test_a_marker_without_outputs_is_what_the_strict_reading_refuses(tmp_path):
    """What the old fixture wrote. This is the reader's contract, so the fixture must not go back to it."""
    store, parts = built(tmp_path)
    pid = sorted(p.stem for p in (store / "done").glob("*.json"))[0]
    (store / "done" / f"{pid}.json").write_text(json.dumps({"part": pid}))
    with pytest.raises(store_layout.StoreLayoutError, match="lists no outputs"):
        store_layout.upload_dir_strict(store, pid)


def test_a_streamed_run_reads_the_part_manifest_of_the_committed_attempt_folder(tmp_path, monkeypatch):
    """End to end on the fixture as it is now: the run takes the folder from the marker's keys (out/<id>/<attempt>/)."""
    store, parts = built(tmp_path)
    s = run_gd(monkeypatch, tmp_path, stream_config(tmp_path))
    assert s["manifest_checked"]["part_manifests"] == len(parts) and all(s["invariants"].values())
