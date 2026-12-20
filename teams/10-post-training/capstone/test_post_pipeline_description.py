"""`sft/post_pipeline.py` passes each set's descriptive metadata to the cutter and reuses an existing cut only if it holds that description.

Data A's review of #2330: the pipeline produced all-null descriptive fields and reused a cut without looking at them. With `--set-descriptions` (set
id to the nine descriptive fields), `--split` and the one-set-per-shard cut, every shard says which set it holds and what that set is; a rerun with the same
arguments reuses the cut, and a rerun with another description, a changed manifest on disk or another set mode is refused with nothing deleted.

    python -m pytest capstone/test_post_pipeline_description.py -q

Uses the fake converter of test_post_pipeline.py; needs Team 5's stand-in harness and pyarrow."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("safetensors")
pytest.importorskip("pyarrow")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
try:
    from test_post_pipeline import _licence_table, _run, conv, native_standin  # noqa: F401  (fixtures and helpers)
    from test_sft_g5_resume import deterministic, standin  # noqa: F401  (fixtures)
except ImportError as exc:       # Team 5's harness is not in this checkout
    pytest.skip(f"Team 5 harness not available: {exc}", allow_module_level=True)
import post_shard as ps  # noqa: E402

SETS = {"set-a": {"language": "en", "script": "latin", "domain": "chat", "capability_lane": "instruction", "dataset_version": "a-v1",
                  "translation_provenance": "native"},
        "set-b": {"language": "hi", "script": "devanagari", "domain": "math", "capability_lane": "reasoning", "dataset_version": "b-v1",
                  "translation_provenance": "translated"}}


def table(tmp_path, data=None, name="descriptions.json"):
    f = tmp_path / name
    f.write_text(json.dumps(SETS if data is None else data), encoding="utf-8")
    return f


def shard_manifests(man):
    folder = Path(man["release"]["folder"])
    rel = json.loads((folder / "release.manifest").read_text(encoding="utf-8"))
    return rel, {s["shard_id"]: json.loads((folder / f"{s['shard_id']}.json").read_text(encoding="utf-8")) for s in rel["shards"]}


def test_every_shard_carries_its_sets_description_its_set_as_pack_id_and_the_split(tmp_path, conv, monkeypatch):
    code, man = _run(tmp_path, conv, monkeypatch, set_descriptions=table(tmp_path), split="train")
    assert code == 0 and man["result"] == "cut"
    rel, manifests = shard_manifests(man)
    assert {m["pack_id"] for m in manifests.values()} == {"set-a", "set-b"}
    for entry in rel["shards"]:
        m = manifests[entry["shard_id"]]
        for key, value in SETS[entry["set"]].items():
            assert m[key] == value
        assert m["split"] == "train" and m["programming_language"] is None
        assert entry["description"] == {k: m[k] for k in ps.DESCRIPTION_KEYS}
    assert rel["set_descriptions"]["set-b"]["language"] == "hi" and rel["description"]["split"] == "train"


def test_without_descriptions_the_fields_stay_null_and_the_pack_id_is_the_set(tmp_path, conv, monkeypatch):
    code, man = _run(tmp_path, conv, monkeypatch)
    assert code == 0
    rel, manifests = shard_manifests(man)
    for m in manifests.values():
        assert m["pack_id"] in {"set-a", "set-b"} and m["split"] is None
        assert all(m[k] is None for k in ps.DESCRIPTION_KEYS if k not in ("pack_id",))


def test_a_rerun_with_the_same_description_reuses_the_cut(tmp_path, conv, monkeypatch):
    _run(tmp_path, conv, monkeypatch, set_descriptions=table(tmp_path), split="train")
    code, man = _run(tmp_path, conv, monkeypatch, set_descriptions=table(tmp_path), split="train")
    assert code == 0 and man["release"]["reused"] is True


@pytest.mark.parametrize("change", [
    dict(set_descriptions=None, split="train"),                                   # the description is dropped
    dict(split="validation"),                                                    # another split
    dict(split=None),                                                             # no split
])
def test_a_rerun_with_another_description_is_refused_and_nothing_is_deleted(tmp_path, conv, monkeypatch, change):
    _run(tmp_path, conv, monkeypatch, set_descriptions=table(tmp_path), split="train")
    before = ps.sha256_file(tmp_path / "w" / "shards" / "post" / "release.manifest")
    over = dict(set_descriptions=table(tmp_path), split="train") | change
    code, man = _run(tmp_path, conv, monkeypatch, **over)
    assert code == 1 and man["release"] is None and "holds these inputs but not this description" in man["result"] and "nothing was deleted" in man["result"]
    assert ps.sha256_file(tmp_path / "w" / "shards" / "post" / "release.manifest") == before


def test_a_changed_value_in_the_table_is_refused_on_a_rerun(tmp_path, conv, monkeypatch):
    _run(tmp_path, conv, monkeypatch, set_descriptions=table(tmp_path))
    other = json.loads(json.dumps(SETS))
    other["set-b"]["domain"] = "code"
    code, man = _run(tmp_path, conv, monkeypatch, set_descriptions=table(tmp_path, other, "other.json"))
    assert code == 1 and "the release's set descriptions are not the ones given" in man["result"]


def test_a_manifest_on_disk_that_was_changed_after_the_cut_is_refused_naming_the_shard_and_the_field(tmp_path, conv, monkeypatch):
    _, man = _run(tmp_path, conv, monkeypatch, set_descriptions=table(tmp_path), split="train")
    rel, manifests = shard_manifests(man)
    first = rel["shards"][0]["shard_id"]
    path = Path(man["release"]["folder"]) / f"{first}.json"
    data = manifests[first]
    data["language"] = "fr"
    path.write_text(json.dumps(data), encoding="utf-8")
    code, again = _run(tmp_path, conv, monkeypatch, set_descriptions=table(tmp_path), split="train")
    assert code == 1 and f"{first}: the manifest on disk differs from the release entry in language" in again["result"]


def test_a_release_entry_that_was_edited_is_refused(tmp_path, conv, monkeypatch):
    _, man = _run(tmp_path, conv, monkeypatch, set_descriptions=table(tmp_path))
    folder = Path(man["release"]["folder"])
    rel = json.loads((folder / "release.manifest").read_text(encoding="utf-8"))
    rel["shards"][0]["description"]["domain"] = "code"
    (folder / "release.manifest").write_text(json.dumps(rel), encoding="utf-8")
    code, again = _run(tmp_path, conv, monkeypatch, set_descriptions=table(tmp_path))
    assert code == 1 and "the release entry's description is not what this run states" in again["result"]


def test_a_cut_made_before_the_description_existed_is_not_reused_as_a_described_one(tmp_path, conv, monkeypatch):
    _, man = _run(tmp_path, conv, monkeypatch)
    folder = Path(man["release"]["folder"])
    rel = json.loads((folder / "release.manifest").read_text(encoding="utf-8"))
    for key in ("set_descriptions", "one_set_per_shard", "sets"):
        rel.pop(key)
    (folder / "release.manifest").write_text(json.dumps(rel), encoding="utf-8")
    code, again = _run(tmp_path, conv, monkeypatch)
    assert code == 1 and "one_set_per_shard=None" in again["result"]


def test_a_cut_with_mixed_sets_is_not_reused_by_a_by_set_run_and_the_other_way_round(tmp_path, conv, monkeypatch):
    _run(tmp_path, conv, monkeypatch, mixed_sets=True)
    code, man = _run(tmp_path, conv, monkeypatch)
    assert code == 1 and "one_set_per_shard=False" in man["result"]
    code, man = _run(tmp_path, conv, monkeypatch, mixed_sets=True)
    assert code == 0 and man["release"]["reused"] is True


def test_require_set_descriptions_refuses_a_set_that_is_not_stated_and_nothing_is_cut(tmp_path, conv, monkeypatch):
    only_a = table(tmp_path, {"set-a": SETS["set-a"]})
    code, man = _run(tmp_path, conv, monkeypatch, set_descriptions=only_a, require_set_descriptions=True)
    assert code == 1 and "does not state" in man["result"] and "set-b" in man["result"]
    assert not (tmp_path / "w" / "shards" / "post").exists()
    code, man = _run(tmp_path, conv, monkeypatch, set_descriptions=only_a)        # without the flag the missing set is described by nulls
    assert code == 0


def test_a_set_in_the_table_that_has_no_record_is_refused(tmp_path, conv, monkeypatch):
    code, man = _run(tmp_path, conv, monkeypatch, set_descriptions=table(tmp_path, SETS | {"set-z": {"language": "en"}}))
    assert code == 1 and "no record is of that set" in man["result"] and "set-z" in man["result"]
    assert not (tmp_path / "w" / "shards" / "post").exists()


@pytest.mark.parametrize("data, match", [({"set-a": {"split": "test"}}, "split"), ({"set-a": {"colour": "red"}}, "unknown description keys"),
                                         ({"set-a": "en"}, "must map a set id"), (["set-a"], "must be a JSON object")])
def test_a_malformed_table_is_refused_before_any_file_is_made(tmp_path, conv, monkeypatch, data, match):
    code, man = _run(tmp_path, conv, monkeypatch, set_descriptions=table(tmp_path, data))
    assert code == 1 and match in man["result"]
    assert not (tmp_path / "w" / "shards" / "post").exists()


def test_a_table_that_is_not_json_is_refused(tmp_path, conv, monkeypatch):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    code, man = _run(tmp_path, conv, monkeypatch, set_descriptions=bad)
    assert code == 1 and "not a JSON file" in man["result"]


def test_a_sets_own_split_in_the_table_is_its_shards_split(tmp_path, conv, monkeypatch):
    code, man = _run(tmp_path, conv, monkeypatch, set_descriptions=table(tmp_path, {"set-a": {"split": "validation"}, "set-b": {"split": "validation"}}))
    assert code == 0
    rel, _ = shard_manifests(man)
    assert {s["split"] for s in rel["shards"]} == {"validation"}
