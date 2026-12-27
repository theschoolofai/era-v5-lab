"""frozen_store_view.py and a committed shard manifest whose shard_id is not a nonempty string.

Team 6's read_shards keys and sorts a view's shards by shard_id. A list or an object stopped `freeze` (and `check`, where the
view has loader pins) with read_shards' own TypeError; a number, null or "" made a view the loader cannot read. freeze now
refuses such a store (exit 2, no FROZEN.json), and check reports such a view, before it computes the loader pins (follow-up to
#2415, Data A lead).

The store is test_frozen_store_view.py's made-up synced store, with one train manifest changed and its done marker listing the
file as changed, as a writer would have committed it.

  python -I -m pytest teams/01-data-a/pipeline/tests/test_frozen_store_view_shard_id.py
"""
import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_frozen_store_view import fsv, sl, write_part  # noqa: E402

MISSING = object()
BAD_SHARD_ID = {
    "a list": ["en-a-train-000100"],
    "an object": {"id": "en-a-train-000100"},
    "a number": 7,
    "null": None,
    "empty": "",
    "missing": MISSING,
}


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def set_shard_id(store, pid, value):
    """Give the part's first train manifest this shard_id (MISSING: no shard_id), and list the file as it now is in its marker."""
    marker = Path(store) / "done" / f"{pid}.json"
    d = json.loads(marker.read_text(encoding="utf-8"))
    key = next(o["key"] for o in d["outputs"] if o["key"].endswith(".json"))
    p = Path(store) / key
    m = json.loads(p.read_text(encoding="utf-8"))
    if value is MISSING:
        m.pop("shard_id")
    else:
        m["shard_id"] = value
    p.write_text(json.dumps(m, indent=1), encoding="utf-8")
    for o in d["outputs"]:
        if o["key"] == key:
            o.update(bytes=p.stat().st_size, sha256=_sha(p))
    marker.write_text(json.dumps(d), encoding="utf-8")
    return p


@pytest.fixture
def store(tmp_path):
    s = tmp_path / "store"
    write_part(s, "en-a--p0", "en-a", seed=1)
    return s


@pytest.mark.parametrize("case", BAD_SHARD_ID)
def test_freeze_refuses_a_store_whose_shard_id_is_not_a_nonempty_string(tmp_path, store, capsys, case):
    p = set_shard_id(store, "en-a--p0", BAD_SHARD_ID[case])
    view = tmp_path / "view"
    assert fsv.main(["freeze", "--store", str(store), "--view", str(view)]) == 2      # no TypeError escapes
    err = capsys.readouterr().err
    assert "the store does not check" in err and f"{p.name} has shard_id" in err and "not a nonempty string" in err
    assert not (view / "FROZEN.json").exists()


def test_a_store_with_good_shard_ids_still_freezes(tmp_path, store):
    assert fsv.main(["freeze", "--store", str(store), "--view", str(tmp_path / "view")]) == 0
    assert (tmp_path / "view" / "FROZEN.json").exists()


@pytest.mark.parametrize("case", BAD_SHARD_ID)
def test_check_reports_a_view_whose_shard_id_is_not_a_nonempty_string(tmp_path, store, capsys, case):
    """A view frozen before this check, with the loader pins recorded: check reports the manifest and does not compute the pins
    (where read_shards would stop with its TypeError on a list or an object)."""
    view = tmp_path / "view"
    assert fsv.main(["freeze", "--store", str(store), "--view", str(view)]) == 0
    p = set_shard_id(store, "en-a--p0", BAD_SHARD_ID[case])           # the view's out/ is the store's
    (view / "done" / "en-a--p0.json").write_bytes((store / "done" / "en-a--p0.json").read_bytes())
    record = json.loads((view / "FROZEN.json").read_text(encoding="utf-8"))
    record["markers_sha256"]["en-a--p0"] = _sha(view / "done" / "en-a--p0.json")
    record["store_catalog_sha256"] = sl.committed_catalog_sha256(view)
    record["loader_pins"] = record.get("loader_pins") or {"split": "train", "shards": 2, "shard_list_sha256": "a" * 64,
                                                          "catalog_sha256": "b" * 64}
    (view / "FROZEN.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    problems = fsv.check(view)
    assert len(problems) == 1 and f"{p.name} has shard_id" in problems[0] and "not a nonempty string" in problems[0]
    assert fsv.main(["check", "--view", str(view)]) == 1
    assert "not a nonempty string" in capsys.readouterr().out
