"""global_dedup.py reads a streamed store whose parts were published with attempt keys (out/<part id>/<attempt>/..., #1604): the
part manifests and the signature files come from the folder the done marker's keys name. A stale attempt's folder next to it (a
copy of the part manifests and signature files, one signature file changed) is not read: with the committed folder alone the drop
list is byte-identical to the legacy layout's, and the stale copy's manifests do not count as "two source files under one part name".

  python -m pytest teams/01-data-a/dedup/tests/test_global_dedup_attempt_layout.py
"""
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shards" / "tests"))
from attempt_layout import STALE, orphan_dirs, to_attempt_layout  # noqa: E402
from test_global_dedup import gd, run_gd, sample, sign_all, stream_config, stream_store, write  # noqa: E402,F401


def test_a_stale_attempts_folder_is_not_read_and_the_drop_list_is_the_same(tmp_path, monkeypatch):
    parts = sample()
    write(tmp_path, parts)
    sign_all(tmp_path, parts)
    store = stream_store(tmp_path, parts, attempt=None)   # the legacy layout; to_attempt_layout moves it
    legacy = run_gd(monkeypatch, tmp_path, stream_config(tmp_path))
    ref = (tmp_path / "out/gd_stream/drop_list.csv").read_bytes()
    to_attempt_layout(store)
    assert orphan_dirs(store) and all(STALE in str(p) for p in orphan_dirs(store))
    now = run_gd(monkeypatch, tmp_path, stream_config(tmp_path))
    assert (tmp_path / "out/gd_stream/drop_list.csv").read_bytes() == ref
    assert now["manifest_checked"]["part_manifests"] == legacy["manifest_checked"]["part_manifests"] == len(parts)   # orphans not counted
    assert now["documents_in"] == legacy["documents_in"] and all(now["invariants"].values())


def test_a_marker_with_outputs_under_two_prefixes_is_refused(tmp_path, monkeypatch):
    parts = sample()
    write(tmp_path, parts)
    sign_all(tmp_path, parts)
    store = stream_store(tmp_path, parts, attempt=None)   # the legacy layout; to_attempt_layout moves it
    to_attempt_layout(store, with_orphans=False)
    marker = sorted((store / "done").glob("*.json"))[0]
    m = json.loads(marker.read_text())
    m["outputs"][0]["key"] = m["outputs"][0]["key"].replace("0123456789ab-001", STALE)
    marker.write_text(json.dumps(m))
    with pytest.raises(gd.Fatal, match="more than one prefix"):
        run_gd(monkeypatch, tmp_path, stream_config(tmp_path))
