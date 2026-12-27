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


# ---- the resume path (Data A's review of #2330 at 9c669540): a rerun reuses a cut only when it holds what THIS run asks for

def edit_cut(man, entry_change=None, manifest_change=None, release_change=None):
    """Rewrite a finished cut so that it stays consistent with itself (entries and manifests agree) while differing from the request."""
    folder = Path(man["release"]["folder"])
    rel = json.loads((folder / "release.manifest").read_text(encoding="utf-8"))
    for entry in rel["shards"]:
        if entry_change:
            entry_change(entry)
        if manifest_change:
            path = folder / f"{entry['shard_id']}.json"
            data = json.loads(path.read_text(encoding="utf-8"))
            manifest_change(data)
            path.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8")
            entry["manifest_sha256"] = ps.sha256_file(path)
    if release_change:
        release_change(rel)
    (folder / "release.manifest").write_text(json.dumps(rel, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def relabel_split(to):
    def entry(e):
        e["split"] = to
        e["description"]["split"] = to

    def manifest(m):
        m["split"] = to
    return entry, manifest


def test_a_cut_consistently_relabelled_to_another_split_is_not_reused_for_the_requested_one(tmp_path, conv, monkeypatch):
    _, man = _run(tmp_path, conv, monkeypatch, set_descriptions=table(tmp_path), split="train")
    entry, manifest = relabel_split("validation")
    edit_cut(man, entry, manifest)                                   # entries, manifests and the hashes agree: only the request disagrees
    code, again = _run(tmp_path, conv, monkeypatch, set_descriptions=table(tmp_path), split="train")
    assert code == 1 and "the release entry's split 'validation' is not the 'train' this run asks for" in again["result"]
    assert "nothing was deleted" in again["result"]


def test_the_same_cut_is_reused_for_the_split_it_was_made_for(tmp_path, conv, monkeypatch):
    _run(tmp_path, conv, monkeypatch, set_descriptions=table(tmp_path), split="train")
    code, again = _run(tmp_path, conv, monkeypatch, set_descriptions=table(tmp_path), split="train")
    assert code == 0 and again["release"]["reused"] is True


def test_a_sets_own_split_in_the_table_is_what_a_rerun_binds_that_set_to(tmp_path, conv, monkeypatch):
    own = {**SETS, "set-b": {**SETS["set-b"], "split": "validation"}}
    _run(tmp_path, conv, monkeypatch, set_descriptions=table(tmp_path, own), split="train")
    code, again = _run(tmp_path, conv, monkeypatch, set_descriptions=table(tmp_path, own), split="train")
    assert code == 0 and again["release"]["reused"] is True
    rel, manifests = shard_manifests(again)
    assert {e["set"]: e["split"] for e in rel["shards"]} == {"set-a": "train", "set-b": "validation"}


@pytest.mark.parametrize("field, value, why", [
    ("pack_id", "set-b", "the release entry's pack_id 'set-b' is not 'set-a' (the source set)"),
    ("pack_id", "elsewhere", "the release entry's pack_id 'elsewhere' is not"),
    ("set", "set-b", "the release entry's pack_id 'set-a' is not 'set-b' (the source set)"),
])
def test_a_release_entry_whose_source_set_attribution_contradicts_the_shard_is_not_reused(tmp_path, conv, monkeypatch, field, value, why):
    _, man = _run(tmp_path, conv, monkeypatch, set_descriptions=table(tmp_path), split="train")
    rel = json.loads((Path(man["release"]["folder"]) / "release.manifest").read_text(encoding="utf-8"))
    first = next(e["shard_id"] for e in rel["shards"] if e["set"] == "set-a")

    def one(e):
        if e["shard_id"] == first:
            e[field] = value
    edit_cut(man, one)
    code, again = _run(tmp_path, conv, monkeypatch, set_descriptions=table(tmp_path), split="train")
    assert code == 1 and "this description" in again["result"] and why in again["result"], again["result"]


def test_a_release_whose_sets_list_is_not_the_sets_of_its_shards_is_not_reused(tmp_path, conv, monkeypatch):
    _, man = _run(tmp_path, conv, monkeypatch, set_descriptions=table(tmp_path), split="train")
    edit_cut(man, release_change=lambda r: r.update(sets=["set-a"]))
    code, again = _run(tmp_path, conv, monkeypatch, set_descriptions=table(tmp_path), split="train")
    assert code == 1 and "the release's `sets`" in again["result"]


def test_require_set_descriptions_holds_on_a_rerun_of_a_cut_made_without_the_flag(tmp_path, conv, monkeypatch):
    only_a = table(tmp_path, {"set-a": SETS["set-a"]})
    code, man = _run(tmp_path, conv, monkeypatch, set_descriptions=only_a)             # made without the flag: set-b is described by nulls
    assert code == 0
    code, again = _run(tmp_path, conv, monkeypatch, set_descriptions=only_a, require_set_descriptions=True)
    assert code == 1 and "--require-set-descriptions" in again["result"] and "set-b" in again["result"], again["result"]
    assert "nothing was deleted" in again["result"]
    code, plain = _run(tmp_path, conv, monkeypatch, set_descriptions=only_a)           # without the flag the same cut is still reused
    assert code == 0 and plain["release"]["reused"] is True


def test_require_set_descriptions_accepts_a_rerun_whose_table_states_every_set(tmp_path, conv, monkeypatch):
    _run(tmp_path, conv, monkeypatch, set_descriptions=table(tmp_path), require_set_descriptions=True)
    code, again = _run(tmp_path, conv, monkeypatch, set_descriptions=table(tmp_path), require_set_descriptions=True)
    assert code == 0 and again["release"]["reused"] is True


def test_a_shard_relabelled_to_another_source_set_everywhere_but_in_its_documents_is_not_reused(tmp_path, conv, monkeypatch):
    """Entry set, entry pack_id, both descriptions and the manifest all say set-b and the hashes agree; only the set_id column of the shard's own documents says set-a."""
    _, man = _run(tmp_path, conv, monkeypatch, set_descriptions=table(tmp_path, {"set-a": SETS["set-a"], "set-b": SETS["set-a"]}), split="train")
    folder = Path(man["release"]["folder"])
    rel = json.loads((folder / "release.manifest").read_text(encoding="utf-8"))
    first = next(e["shard_id"] for e in rel["shards"] if e["set"] == "set-a")

    def entry(e):
        if e["shard_id"] == first:
            e["set"] = e["pack_id"] = e["description"]["pack_id"] = "set-b"

    def manifest(m):
        if m["shard_id"] == first:
            m["pack_id"] = "set-b"
    edit_cut(man, entry, manifest, release_change=lambda r: r.update(sets=sorted({e["set"] for e in r["shards"]})))
    code, again = _run(tmp_path, conv, monkeypatch, set_descriptions=table(tmp_path, {"set-a": SETS["set-a"], "set-b": SETS["set-a"]}), split="train")
    assert code == 1 and f"{first}: the documents are of sets ['set-a'], the release entry says 'set-b'" in again["result"], again["result"]


# ---- Data A's re-review of #2330 at ed4abc6f (21 Dec): a null split in a set row, and --require-set-descriptions on a resume

import test_post_pipeline as tpp  # noqa: E402


def test_a_null_split_in_a_set_row_does_not_clear_the_split_the_cut_asks_for(tmp_path, conv, monkeypatch):
    data = {"set-a": SETS["set-a"], "set-b": {**SETS["set-b"], "split": None}}
    code, man = _run(tmp_path, conv, monkeypatch, set_descriptions=table(tmp_path, data), split="train")
    assert code == 1 and "set-b" in man["result"] and "split is null" in man["result"] and "'train'" in man["result"], man["result"]
    assert not (tmp_path / "w" / "shards" / "post").exists(), "no file may be written"


def test_a_null_split_in_a_set_row_is_fine_when_the_cut_asks_for_no_split(tmp_path, conv, monkeypatch):
    data = {"set-a": SETS["set-a"], "set-b": {**SETS["set-b"], "split": None}}
    code, man = _run(tmp_path, conv, monkeypatch, set_descriptions=table(tmp_path, data))
    assert code == 0 and man["result"] == "cut"


def test_a_set_row_that_states_its_own_split_still_sets_it(tmp_path, conv, monkeypatch):
    data = {"set-a": {**SETS["set-a"], "split": "validation"}, "set-b": SETS["set-b"]}
    code, man = _run(tmp_path, conv, monkeypatch, set_descriptions=table(tmp_path, data), split="train")
    assert code == 0
    rel, _ = shard_manifests(man)
    assert {s["set"]: s["split"] for s in rel["shards"]} == {"set-a": "validation", "set-b": "train"}


def _drop_all_of_set_b(monkeypatch):
    """Set-b's records get the ids of set-a: the cut keeps the first copy and leaves every record of set-b out (duplicate_id)."""
    original = tpp.nat.records

    def records(codec, n, set_id, *args, **kwargs):
        rows = original(codec, n, set_id, *args, **kwargs)
        if set_id == "set-b":
            for r in rows:
                r["id"] = r["id"].replace("set-b/", "set-a/")
        return rows
    monkeypatch.setattr(tpp.nat, "records", records)


def test_a_planned_set_whose_records_were_all_left_out_must_be_stated_on_a_rerun_as_on_a_fresh_cut(tmp_path, conv, monkeypatch):
    _drop_all_of_set_b(monkeypatch)
    only_a = table(tmp_path, {"set-a": SETS["set-a"]})
    code, made = _run(tmp_path, conv, monkeypatch, set_descriptions=only_a)             # made without the flag
    assert code == 0 and made["release"]["left_out_by_reason"] == {"duplicate_id": 6}
    rel, _ = shard_manifests(made)
    assert {s["set"] for s in rel["shards"]} == {"set-a"}, "set-b has no shard"
    code, fresh = _run(tmp_path, conv, monkeypatch, set_descriptions=only_a, require_set_descriptions=True, name="other")
    assert code == 1 and "set-b" in fresh["result"] and "does not state" in fresh["result"], fresh["result"]      # a fresh cut refuses it
    code, again = _run(tmp_path, conv, monkeypatch, set_descriptions=only_a, require_set_descriptions=True)
    assert code == 1 and "--require-set-descriptions" in again["result"] and "set-b" in again["result"], again["result"]   # and so does the rerun
    assert "nothing was deleted" in again["result"]


class _KeepsItsSet(dict):
    """A record whose `set` the converter's `r["set"] = set_id` cannot overwrite: the way to hand the cutter a record whose set is not text."""

    def __setitem__(self, key, value):
        if key != "set":
            super().__setitem__(key, value)


def _spoil_every_record_of_set_b(monkeypatch, how):
    """Every record of set-b is left out by the cutter for `how`: `invalid_record` (a record the record validator refuses) or `bad_set` (a `set` that is not text)."""
    original = tpp.nat.records

    def records(codec, n, set_id, *args, **kwargs):
        rows = original(codec, n, set_id, *args, **kwargs)
        if set_id != "set-b":
            return rows
        if how == "invalid_record":
            for r in rows:
                r["input_ids"] = "not a list"
            return rows
        spoilt = [_KeepsItsSet(r) for r in rows]
        for r in spoilt:
            dict.__setitem__(r, "set", None)
        return spoilt
    monkeypatch.setattr(tpp.nat, "records", records)


@pytest.mark.parametrize("how", ["invalid_record", "bad_set"])
def test_a_planned_set_whose_records_were_all_dropped_as_invalid_must_be_stated_on_a_fresh_cut_as_on_a_rerun(tmp_path, conv, monkeypatch, how):
    _spoil_every_record_of_set_b(monkeypatch, how)
    only_a = table(tmp_path, {"set-a": SETS["set-a"]})
    code, made = _run(tmp_path, conv, monkeypatch, set_descriptions=only_a)             # made without the flag
    assert code == 0 and made["release"]["left_out_by_reason"] == {how: 6}, made
    code, fresh = _run(tmp_path, conv, monkeypatch, set_descriptions=only_a, require_set_descriptions=True, name="other")
    assert code == 1 and "set-b" in fresh["result"] and "--require-set-descriptions" in fresh["result"], fresh["result"]      # a fresh cut refuses it
    assert not (tmp_path / "w" / "shards" / "other").exists(), "nothing is cut"
    code, again = _run(tmp_path, conv, monkeypatch, set_descriptions=only_a, require_set_descriptions=True)
    assert code == 1 and "--require-set-descriptions" in again["result"] and "set-b" in again["result"], again["result"]         # and so does the rerun


def test_a_rerun_with_every_planned_set_stated_reuses_a_cut_in_which_one_set_was_left_out(tmp_path, conv, monkeypatch):
    _drop_all_of_set_b(monkeypatch)
    _run(tmp_path, conv, monkeypatch, set_descriptions=table(tmp_path), require_set_descriptions=True)
    code, again = _run(tmp_path, conv, monkeypatch, set_descriptions=table(tmp_path), require_set_descriptions=True)
    assert code == 0 and again["release"]["reused"] is True


def test_a_mixed_sets_cut_does_not_pass_the_flag_on_a_rerun_either(tmp_path, conv, monkeypatch):
    code, made = _run(tmp_path, conv, monkeypatch, mixed_sets=True)                      # made without the flag
    assert code == 0
    code, fresh = _run(tmp_path, conv, monkeypatch, mixed_sets=True, require_set_descriptions=True, name="other")
    assert code == 1 and "--require-set-descriptions" in fresh["result"], fresh["result"]                     # a fresh cut refuses it
    code, again = _run(tmp_path, conv, monkeypatch, mixed_sets=True, require_set_descriptions=True)
    assert code == 1 and "--require-set-descriptions" in again["result"] and "mixed-sets" in again["result"], again["result"]
    code, plain = _run(tmp_path, conv, monkeypatch, mixed_sets=True)                      # without the flag the same cut is still reused
    assert code == 0 and plain["release"]["reused"] is True


# ---- each input row's set is bound to the set of the file it is in (Data A's re-review of #2330 at e6e6790b) ----

def _swap_the_set_labels_of_the_two_sets(monkeypatch):
    """The records of set-a say set-b and the records of set-b say set-a, with the part hashes and the record content hashes consistent: the conversion record of each set is right."""
    original = tpp.nat.records

    def records(codec, n, set_id, *args, **kwargs):
        rows = original(codec, n, set_id, *args, **kwargs)
        other = "set-b" if set_id == "set-a" else "set-a"
        pinned = [_KeepsItsSet(r) for r in rows]
        for r in pinned:
            dict.__setitem__(r, "set", other)
        return pinned
    monkeypatch.setattr(tpp.nat, "records", records)


@pytest.mark.parametrize("mixed", [False, True])
def test_swapped_set_labels_between_two_planned_sets_are_refused_before_a_cut(tmp_path, conv, monkeypatch, mixed):
    _swap_the_set_labels_of_the_two_sets(monkeypatch)
    extra = {} if mixed else {"set_descriptions": table(tmp_path), "require_set_descriptions": True}          # a mixed-sets cut has no per-set descriptions
    code, man = _run(tmp_path, conv, monkeypatch, mixed_sets=mixed, **extra)
    assert code == 1 and man["result"].startswith("not cut"), man["result"]
    assert "part of set" in man["result"] and "set-a" in man["result"] and "set-b" in man["result"], man["result"]
    assert not (tmp_path / "w" / "shards" / "post").exists(), "nothing is cut"


def test_a_cut_whose_inputs_do_not_say_which_set_each_file_is_of_is_not_reused(tmp_path, conv, monkeypatch):
    """A cut made before the binding has `inputs` of file and sha256 only: its attribution was never checked against the files, so it is cut again under another --name."""
    code, made = _run(tmp_path, conv, monkeypatch, set_descriptions=table(tmp_path))
    assert code == 0
    rel_path = Path(made["release"]["folder"]) / "release.manifest"
    rel = json.loads(rel_path.read_text(encoding="utf-8"))
    assert all(i.get("set") in ("set-a", "set-b") for i in rel["inputs"]), rel["inputs"]      # the positive control: a cut made now says it
    for i in rel["inputs"]:
        i.pop("set")
    rel_path.write_text(json.dumps(rel, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    code, again = _run(tmp_path, conv, monkeypatch, set_descriptions=table(tmp_path))
    assert code == 1 and "does not hold exactly these inputs" in again["result"] and "nothing was deleted" in again["result"], again["result"]


@pytest.mark.parametrize("name", ["../escape.jsonl.gz", "sub/x.jsonl.gz", "/abs/x.jsonl.gz", "..", "", None, 7])
def test_a_conversion_record_that_lists_a_part_that_is_not_a_plain_file_name_is_a_recorded_failure(tmp_path, name):
    """Data A's re-review of #2330 at 791ca1a7: a part name that is not a basename raised KeyError when the wanted inputs were built."""
    import types
    import post_pipeline as pp
    entries = [{"set": "set-a", "tokenizer_sha256": "t" * 64, "parts": [{"name": name}], "rows_out": 1}]
    with pytest.raises(pp.PipelineError, match="not a plain file name"):
        pp.cut_release(entries, types.SimpleNamespace(name="post"), tmp_path)


def test_two_sets_with_a_part_of_the_same_name_are_refused_because_a_file_name_would_name_two_sets(tmp_path):
    import types
    import post_pipeline as pp
    entries = [{"set": "set-a", "tokenizer_sha256": "t" * 64, "parts": [{"name": "same.part0000.jsonl.gz"}], "rows_out": 1},
               {"set": "set-b", "tokenizer_sha256": "t" * 64, "parts": [{"name": "same.part0000.jsonl.gz"}], "rows_out": 1}]
    with pytest.raises(pp.PipelineError, match="same.part0000.jsonl.gz.*sets set-a and set-b|part name .* two sets"):
        pp.cut_release(entries, types.SimpleNamespace(name="post"), tmp_path)


PINS = {"dictionary_sha256": tpp.D, "encoder_sha256": tpp.E}


def _rewrite_a_sets_part_files(tmp_path, man, frm, transform):
    """Replace the lines of every part file of set `frm` by `transform(lines)` and rewrite the conversion record, its note, the pipeline manifest and the existing release's `inputs`
    to the new hashes: nothing but the rows disagrees."""
    import gzip
    import hashlib
    work = tmp_path / "w"
    new = {}
    for path in sorted((work / "converted" / frm).glob("*.jsonl.gz")):
        lines = [line for line in gzip.open(path, "rt", encoding="utf-8").read().split("\n") if line.strip()]
        path.write_bytes(gzip.compress(("\n".join(transform(lines)) + "\n").encode("utf-8"), mtime=0))
        new[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    record = work / "records" / f"{frm}.full.record.json"
    d = json.loads(record.read_text(encoding="utf-8"))
    for part in d.get("parts", []):
        if part.get("name") in new:
            part["gz_sha256"] = new[part["name"]]
    record.write_text(json.dumps(d, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    note = work / "records" / f"{frm}.pipeline.json"
    n = json.loads(note.read_text(encoding="utf-8"))
    n["record_sha256"] = ps.sha256_file(record)                                        # the note the pipeline keeps of the record it accepted
    note.write_text(json.dumps(n, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    pm = work / "pipeline.manifest"
    d = json.loads(pm.read_text(encoding="utf-8"))
    for e in d["sets"]:
        if e.get("set") == frm:
            e["record_sha256"] = ps.sha256_file(record)
        for part in e.get("parts", []):
            if part.get("name") in new:
                part["gz_sha256"] = new[part["name"]]
    pm.write_text(json.dumps(d, indent=1, sort_keys=True) + "\n", encoding="utf-8")

    def inputs(rel):
        for i in rel["inputs"]:
            if i["file"] in new:
                i["sha256"] = new[i["file"]]
    edit_cut(man, release_change=inputs)


def _relabel_the_rows_of_a_set_and_rewrite_every_hash(tmp_path, man, frm, to):
    _rewrite_a_sets_part_files(tmp_path, man, frm, lambda lines: [json.dumps(dict(json.loads(line), set=to)) for line in lines])


def test_an_existing_cut_is_not_reused_when_the_input_rows_were_relabelled_and_every_hash_rewritten(tmp_path, conv, monkeypatch):
    """Data A's re-review of #2330 at 791ca1a7: the release's own `inputs` and the conversion record can be rewritten together, so reuse reads the rows."""
    code, man = _run(tmp_path, conv, monkeypatch, set_descriptions=table(tmp_path), split="train")
    assert code == 0
    code, ok = _run(tmp_path, conv, monkeypatch, set_descriptions=table(tmp_path), split="train")
    assert code == 0 and ok["release"]["reused"] is True                                  # the positive control: the honest cut is reused
    _relabel_the_rows_of_a_set_and_rewrite_every_hash(tmp_path, man, "set-a", "set-b")
    code, again = _run(tmp_path, conv, monkeypatch, set_descriptions=table(tmp_path), split="train")
    assert code == 1 and "nothing was deleted" in again["result"] and "not what these inputs give" in again["result"], again["result"]


def test_the_documents_of_an_existing_cut_are_checked_against_the_set_their_input_row_names(tmp_path, conv, monkeypatch):
    """The shard side of the same binding: a file that moved to the other set (rows relabelled with it) while the shards still say the old set."""
    import shutil
    import post_pipeline as pp
    code, man = _run(tmp_path, conv, monkeypatch, set_descriptions=table(tmp_path), split="train")
    final = Path(man["release"]["folder"])
    have = json.loads((final / "release.manifest").read_text(encoding="utf-8"))
    files = sorted((tmp_path / "w" / "converted").glob("*/*.jsonl.gz"))
    file_sets = {f.name: f.parent.name for f in files}
    assert pp.attribution_problems(final, have, files, file_sets, PINS) == []                    # the honest inputs
    moved = tmp_path / "moved"
    moved.mkdir()
    import gzip
    swapped = []
    for f in files:
        rows = [json.loads(line) for line in gzip.open(f, "rt", encoding="utf-8") if line.strip()]
        to = "set-b" if f.parent.name == "set-a" else "set-a"
        for r in rows:
            r["set"] = to
        g = moved / f.name
        g.write_bytes(gzip.compress("".join(json.dumps(r) + "\n" for r in rows).encode("utf-8"), mtime=0))
        swapped.append(g)
    other = {"set-a": "set-b", "set-b": "set-a"}
    problems = pp.attribution_problems(final, have, swapped, {f.name: other[f.parent.name] for f in files}, PINS)
    assert problems and "in the shard but the input rows say" in problems[0], problems
    shutil.rmtree(moved)




# ---- Data A's re-review of #2330 at b8c63e2c: the scan reads the rows as the cutter does; mixed-sets resume; the document columns' types ----

def _the_dropped_row_of_one_set_shares_an_id_with_a_valid_row_of_another(monkeypatch):
    """set-a's first record has id `dup` and does not validate (left out); set-b's first record has id `dup` and is valid, so the cutter keeps it, as set-b's."""
    original = tpp.nat.records

    def records(codec, n, set_id, *args, **kwargs):
        rows = [dict(r) for r in original(codec, n, set_id, *args, **kwargs)]
        rows[0]["id"] = "dup"
        if set_id == "set-a":
            rows[0]["input_ids"] = "not a list"
        return rows
    monkeypatch.setattr(tpp.nat, "records", records)


def test_an_honest_cut_that_dropped_an_invalid_row_before_a_valid_row_of_the_same_id_in_another_set_is_reused(tmp_path, conv, monkeypatch):
    _the_dropped_row_of_one_set_shares_an_id_with_a_valid_row_of_another(monkeypatch)
    code, made = _run(tmp_path, conv, monkeypatch, set_descriptions=table(tmp_path), split="train")
    assert code == 0 and made["release"]["left_out_by_reason"] == {"invalid_record": 1}, made.get("result")
    code, again = _run(tmp_path, conv, monkeypatch, set_descriptions=table(tmp_path), split="train")
    assert code == 0 and again["release"]["reused"] is True, again["result"]                 # the fresh cut kept set-b's row; the resume must agree


def test_replacing_a_dropped_row_by_malformed_json_with_every_hash_rewritten_is_not_reused_as_a_fresh_cut_would_refuse(tmp_path, conv, monkeypatch):
    _the_dropped_row_of_one_set_shares_an_id_with_a_valid_row_of_another(monkeypatch)
    code, man = _run(tmp_path, conv, monkeypatch, set_descriptions=table(tmp_path), split="train")
    assert code == 0
    _rewrite_a_sets_part_files(tmp_path, man, "set-a", lambda lines: ["{not json"] + lines[1:])
    code, again = _run(tmp_path, conv, monkeypatch, set_descriptions=table(tmp_path), split="train")
    assert code == 1 and "not what these inputs give" in again["result"] and "not JSON" in again["result"], again["result"]
    _rewrite_a_sets_part_files(tmp_path, man, "set-a", lambda lines: ["[1, 2]"] + lines[1:])
    code, again = _run(tmp_path, conv, monkeypatch, set_descriptions=table(tmp_path), split="train")
    assert code == 1 and "must be a JSON object" in again["result"], again["result"]


def test_the_scan_and_a_fresh_cut_agree_on_the_same_inputs(tmp_path, conv, monkeypatch):
    """The scan is `post_shard_cut.row_sets`: on the honest inputs it names, for every kept document of the cut, the set the cut gave it."""
    import pyarrow.parquet as pq
    _the_dropped_row_of_one_set_shares_an_id_with_a_valid_row_of_another(monkeypatch)
    code, man = _run(tmp_path, conv, monkeypatch, set_descriptions=table(tmp_path), split="train")
    final = Path(man["release"]["folder"])
    rel = json.loads((final / "release.manifest").read_text(encoding="utf-8"))
    files = sorted((tmp_path / "w" / "converted").glob("*/*.jsonl.gz"))
    import post_shard_cut as cut_
    row_set = cut_.row_sets(files, PINS, {f.name: f.parent.name for f in files})
    kept = {}
    for e in rel["shards"]:
        t = pq.read_table(final / f"{e['shard_id']}.docs.parquet", columns=["record_id", "set_id"])
        kept.update(zip(t.column("record_id").to_pylist(), t.column("set_id").to_pylist()))
    assert kept == {k: v for k, v in row_set.items() if k in kept} and row_set["dup"] == "set-b" and kept["dup"] == "set-b"


def test_a_mixed_sets_resume_reads_the_rows_too(tmp_path, conv, monkeypatch):
    code, man = _run(tmp_path, conv, monkeypatch, mixed_sets=True)
    assert code == 0
    code, ok = _run(tmp_path, conv, monkeypatch, mixed_sets=True)
    assert code == 0 and ok["release"]["reused"] is True                                  # the control
    _relabel_the_rows_of_a_set_and_rewrite_every_hash(tmp_path, man, "set-a", "set-b")
    code, again = _run(tmp_path, conv, monkeypatch, mixed_sets=True)
    assert code == 1 and "not what these inputs give" in again["result"], again["result"]


@pytest.mark.parametrize("column, value", [("record_id", [["a"]]), ("set_id", [["set-a"]]), ("record_id", [7]), ("set_id", [None])])
def test_a_document_sidecar_whose_id_columns_are_not_text_is_a_recorded_refusal_not_a_traceback(tmp_path, conv, monkeypatch, column, value):
    import pyarrow as pa
    import pyarrow.parquet as pq
    code, man = _run(tmp_path, conv, monkeypatch, set_descriptions=table(tmp_path), split="train")
    final = Path(man["release"]["folder"])
    rel = json.loads((final / "release.manifest").read_text(encoding="utf-8"))
    first = rel["shards"][0]["shard_id"]
    path = final / f"{first}.docs.parquet"
    t = pq.read_table(path).to_pydict()
    t[column] = value * len(t[column])
    pq.write_table(pa.table(t), path)
    man_path = final / f"{first}.json"
    m = json.loads(man_path.read_text(encoding="utf-8"))
    m["docs_sha256"] = ps.sha256_file(path)
    man_path.write_text(json.dumps(m, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    edit_cut(man, entry_change=lambda e: e.update(manifest_sha256=ps.sha256_file(final / f"{e['shard_id']}.json")) if e["shard_id"] == first else None)
    code, again = _run(tmp_path, conv, monkeypatch, set_descriptions=table(tmp_path), split="train")
    assert code == 1 and "nothing was deleted" in again["result"], again["result"]


# ---- Data A's re-review of #2330 at a726431a: the reuse scan is the cutter's reading, split, vocabulary and markers included; documents are bound to their rows ----

def _edit_rows(tmp_path, man, frm, change):
    def transform(lines):
        out = []
        for line in lines:
            rec = json.loads(line)
            change(rec)
            out.append(json.dumps(rec))
        return out
    _rewrite_a_sets_part_files(tmp_path, man, frm, transform)


@pytest.mark.parametrize("label", ["validation", "eval", "test", "dev"])
def test_a_split_label_that_disagrees_with_the_described_split_is_not_reused_as_a_fresh_cut_refuses_it(tmp_path, conv, monkeypatch, label):
    code, man = _run(tmp_path, conv, monkeypatch, set_descriptions=table(tmp_path), split="train")
    assert code == 0
    _edit_rows(tmp_path, man, "set-a", lambda rec: rec.update(split=label))
    code, again = _run(tmp_path, conv, monkeypatch, set_descriptions=table(tmp_path), split="train")
    assert code == 1 and "not what these inputs give" in again["result"] and "split" in again["result"], again["result"]
    code, fresh = _run(tmp_path, conv, monkeypatch, set_descriptions=table(tmp_path), split="train", name="fresh")
    assert code == 1 and "split" in fresh["result"], fresh["result"]                       # a fresh cut of the same inputs refuses too


def test_a_record_of_a_matching_split_label_is_still_reused(tmp_path, conv, monkeypatch):
    code, man = _run(tmp_path, conv, monkeypatch, set_descriptions=table(tmp_path), split="train")
    _edit_rows(tmp_path, man, "set-a", lambda rec: rec.update(split="train"))
    code, again = _run(tmp_path, conv, monkeypatch, set_descriptions=table(tmp_path), split="train", name="fresh")
    assert code == 0, again["result"]                                                      # the control: the same edit with the cut's own split


def test_records_that_disagree_on_the_vocabulary_size_or_the_markers_are_not_reused_as_a_fresh_cut_refuses_them(tmp_path, conv, monkeypatch):
    code, man = _run(tmp_path, conv, monkeypatch, set_descriptions=table(tmp_path), split="train")
    def vocab(rec):
        rec["provenance"]["codec"]["vocab_size"] += 1
    _edit_rows(tmp_path, man, "set-b", vocab)
    code, again = _run(tmp_path, conv, monkeypatch, set_descriptions=table(tmp_path), split="train")
    assert code == 1 and "not what these inputs give" in again["result"] and "vocabulary size or the markers" in again["result"], again["result"]


def test_markers_that_are_not_the_dictionarys_are_not_reused(tmp_path, conv, monkeypatch):
    code, man = _run(tmp_path, conv, monkeypatch, set_descriptions=table(tmp_path), split="train")
    def swap(rec):
        m = rec["provenance"]["codec"]["markers"]
        names = sorted(m)[:2]
        m[names[0]], m[names[1]] = m[names[1]], m[names[0]]
    for s_ in ("set-a", "set-b"):
        _edit_rows(tmp_path, man, s_, swap)                                                # consistent across records: only the dictionary's tokenizer disagrees
    code, again = _run(tmp_path, conv, monkeypatch, set_descriptions=table(tmp_path), split="train")
    assert code == 1 and "not what these inputs give" in again["result"], again["result"]


def _change_docs_column(tmp_path, man, column, value):
    import pyarrow as pa
    import pyarrow.parquet as pq
    final = Path(man["release"]["folder"])
    first = json.loads((final / "release.manifest").read_text(encoding="utf-8"))["shards"][0]["shard_id"]
    path = final / f"{first}.docs.parquet"
    t = pq.read_table(path).to_pydict()
    t[column][0] = value
    pq.write_table(pa.table(t), path)
    m = json.loads((final / f"{first}.json").read_text(encoding="utf-8"))
    m["docs_sha256"] = ps.sha256_file(path)
    (final / f"{first}.json").write_text(json.dumps(m, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    edit_cut(man, entry_change=lambda e: e.update(manifest_sha256=ps.sha256_file(final / f"{e['shard_id']}.json")) if e["shard_id"] == first else None)


def test_a_content_hash_changed_in_a_sidecar_with_every_dependent_hash_rewritten_is_not_reused(tmp_path, conv, monkeypatch):
    code, man = _run(tmp_path, conv, monkeypatch, set_descriptions=table(tmp_path), split="train")
    _change_docs_column(tmp_path, man, "content_sha256", "0" * 64)
    code, again = _run(tmp_path, conv, monkeypatch, set_descriptions=table(tmp_path), split="train")
    assert code == 1 and "content_sha256" in again["result"], again["result"]


def test_a_shard_kept_after_its_source_row_changed_its_content_is_not_reused(tmp_path, conv, monkeypatch):
    code, man = _run(tmp_path, conv, monkeypatch, set_descriptions=table(tmp_path), split="train")
    import native_codec as nc
    def new_content(rec):
        rec["input_ids"] = list(rec["input_ids"])[:-1] + [rec["input_ids"][-1] + 1 if rec["input_ids"][-1] + 1 < rec["provenance"]["codec"]["vocab_size"] else rec["input_ids"][-1] - 1]
        rec["content_sha256"] = nc.content_hash(rec)                                       # a valid record again: the row is accepted, only the stored shard is the old one
    _edit_rows(tmp_path, man, "set-a", new_content)
    code, again = _run(tmp_path, conv, monkeypatch, set_descriptions=table(tmp_path), split="train")
    assert code == 1 and "not what these inputs give" in again["result"], again["result"]


def test_the_order_the_sets_are_named_in_does_not_change_the_cut(tmp_path, conv, monkeypatch):
    """Data A's re-review of #2333: one canonical input order (set id, file name) for a cut, its reuse and the reconciliation, whatever the order of --sets."""
    _the_dropped_row_of_one_set_shares_an_id_with_a_valid_row_of_another(monkeypatch)
    (tmp_path / "f").mkdir()
    (tmp_path / "r").mkdir()
    code, one = _run(tmp_path / "f", conv, monkeypatch, set_descriptions=table(tmp_path / "f"), split="train")
    code2, two = _run(tmp_path / "r", conv, monkeypatch, set_descriptions=table(tmp_path / "r"), split="train", sets="set-b,set-a")
    assert code == code2 == 0
    rel = [json.loads((Path(m["release"]["folder"]) / "release.manifest").read_text(encoding="utf-8")) for m in (one, two)]
    assert [i["file"] for i in rel[0]["inputs"]] == [i["file"] for i in rel[1]["inputs"]]
    assert rel[0]["inputs"] == sorted(rel[0]["inputs"], key=lambda i: (i["set"], i["file"]))
    assert rel[0]["left_out"] == rel[1]["left_out"] and rel[0]["documents"] == rel[1]["documents"]


# ---- Data A's re-review of #2330 at e65923ac: the reuse compares the cut with the cut the rows give, in both directions ----

def _empty_native_record_first_in_set_a(monkeypatch):
    """set-a's first record is empty but valid for the native record check (no turns, no ids, a content hash that matches): the writer leaves it out as `bad_record`."""
    original = tpp.nat.records

    def records(codec, n, set_id, *args, **kwargs):
        rows = [dict(r) for r in original(codec, n, set_id, *args, **kwargs)]
        if set_id == "set-a":
            rows[0].update(input_ids=[], loss_mask=[], turns=[], train_turns=[])
            rows[0]["content_sha256"] = tpp.nat.g10._native().content_hash(rows[0])
        return rows
    monkeypatch.setattr(tpp.nat, "records", records)


def test_an_honest_cut_that_dropped_an_empty_record_is_reused(tmp_path, conv, monkeypatch):
    _empty_native_record_first_in_set_a(monkeypatch)
    code, made = _run(tmp_path, conv, monkeypatch, set_descriptions=table(tmp_path), split="train")
    assert code == 0 and made["release"]["left_out_by_reason"] == {"bad_record": 1}, made.get("result")
    code, again = _run(tmp_path, conv, monkeypatch, set_descriptions=table(tmp_path), split="train")
    assert code == 0 and again["release"]["reused"] is True, again["result"]               # the scan used to raise IndexError on the empty record


def test_a_dropped_duplicate_replaced_by_a_new_valid_record_is_not_reused(tmp_path, conv, monkeypatch):
    original = tpp.nat.records

    def records(codec, n, set_id, *args, **kwargs):
        rows = [dict(r) for r in original(codec, n, set_id, *args, **kwargs)]
        if set_id == "set-a":
            rows[1]["id"] = rows[0]["id"]                                                     # the second row repeats the first id: left out as duplicate_id
        return rows
    monkeypatch.setattr(tpp.nat, "records", records)
    code, man = _run(tmp_path, conv, monkeypatch, set_descriptions=table(tmp_path), split="train")
    assert code == 0 and man["release"]["left_out_by_reason"] == {"duplicate_id": 1}
    code, ok = _run(tmp_path, conv, monkeypatch, set_descriptions=table(tmp_path), split="train")
    assert code == 0 and ok["release"]["reused"] is True                                       # the control

    def renamed(lines):
        rows = [json.loads(line) for line in lines]
        rows[1]["id"] = "set-a/brand-new"
        rows[1]["content_sha256"] = tpp.nat.g10._native().content_hash(rows[1])
        return [json.dumps(r) for r in rows]
    _rewrite_a_sets_part_files(tmp_path, man, "set-a", renamed)
    code, again = _run(tmp_path, conv, monkeypatch, set_descriptions=table(tmp_path), split="train")
    assert code == 1 and "not what these inputs give" in again["result"], again["result"]      # a fresh cut writes one more document than this one holds


def _both_sets(tmp_path, man, transform):
    for s in ("set-a", "set-b"):
        _rewrite_a_sets_part_files(tmp_path, man, s, transform)


@pytest.mark.parametrize("which", ["vocabulary", "markers_swapped"])
def test_the_codec_of_every_record_changed_consistently_is_not_reused(tmp_path, conv, monkeypatch, which):
    code, man = _run(tmp_path, conv, monkeypatch, set_descriptions=table(tmp_path), split="train")
    assert code == 0

    def change(lines):
        out = []
        for line in lines:
            r = json.loads(line)
            c = r["provenance"]["codec"]
            if which == "vocabulary":
                c["vocab_size"] += 1
            else:
                c["markers"]["<|im_start|>"], c["markers"]["<|im_end|>"] = c["markers"]["<|im_end|>"], c["markers"]["<|im_start|>"]
            out.append(json.dumps(r))
        return out
    _both_sets(tmp_path, man, change)
    code, again = _run(tmp_path, conv, monkeypatch, set_descriptions=table(tmp_path), split="train")
    assert code == 1 and "not what these inputs give" in again["result"], again["result"]


def test_a_record_split_changed_to_validation_when_no_split_was_asked_for_is_not_reused(tmp_path, conv, monkeypatch):
    code, man = _run(tmp_path, conv, monkeypatch)                                              # no split asked for: the records' own labels decide
    assert code == 0
    code, ok = _run(tmp_path, conv, monkeypatch)
    assert code == 0 and ok["release"]["reused"] is True                                       # the control

    def to_validation(lines):
        rows = [json.loads(line) for line in lines]
        rows[0]["split"] = "validation"
        return [json.dumps(r) for r in rows]
    _rewrite_a_sets_part_files(tmp_path, man, "set-a", to_validation)
    code, again = _run(tmp_path, conv, monkeypatch)
    assert code == 1 and "not what these inputs give" in again["result"], again["result"]
