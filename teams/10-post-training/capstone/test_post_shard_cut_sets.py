"""One source set and one split per shard (Data A's review of #2101 and #2330, option A): `post_shard_cut.cut_records(one_set_per_shard=True)`, `--mixed-sets`.

A production cut must say which source set each shard holds: the shard's `pack_id` is that set, and the release lists each shard's set, split and pack_id.
A record's own `split` label must agree with the described split, and one shard never holds two splits. These tests pin that a shard ends where the
set or the split changes, that the counts still reconcile, that a stated `pack_id` is refused in a by-set cut, that a conflicting label stops the run
before any file is made, and that `--mixed-sets` keeps the old behaviour for a run that does not publish the cut.

    python -m pytest capstone/test_post_shard_cut_sets.py -q

Needs Team 5's stand-in harness (as test_post_shard_cut.py does) and pyarrow.
"""
from __future__ import annotations

import copy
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
    import test_post_shard_cut as base
    from test_post_shard_cut import native_standin, recs  # noqa: F401  (fixtures)
    from test_sft_g5_resume import deterministic, standin  # noqa: F401  (fixtures)
except ImportError as exc:       # Team 5's harness is not in this checkout
    pytest.skip(f"Team 5 harness not available: {exc}", allow_module_level=True)
import post_shard_cut as cut  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402


def of_set(rows, set_id, split=None, tag=""):
    """Copies of the stand-in records as records of another source set (their ids stay unique across sets); `split` labels them when given."""
    out = []
    for i, r in enumerate(rows):
        r = copy.deepcopy(r)
        r["set"], r["id"] = set_id, f"{set_id}{tag}/{i}"
        r.pop("split", None)
        if split is not None:
            r["split"] = split
        out.append(r)
    return out


def manifests(folder, rel):
    return [json.loads((Path(folder) / f"{s['shard_id']}.json").read_text(encoding="utf-8")) for s in rel["shards"]]


def cut_rows(tmp_path, rows, **over):
    return base._cut([base._write(tmp_path / "in.jsonl", rows)], tmp_path / "out", **over)


def test_a_shard_never_holds_two_sets_and_its_pack_id_is_its_set(tmp_path, recs):
    d, rows = recs
    mixed = of_set(rows[:4], "set-a") + of_set(rows[:4], "set-b")
    rel = cut_rows(tmp_path, mixed)
    assert [(s["set"], s["pack_id"]) for s in rel["shards"]] == [("set-a", "set-a"), ("set-b", "set-b")]
    for m in manifests(tmp_path / "out", rel):
        docs = pq.read_table(tmp_path / "out" / f"{m['shard_id']}.docs.parquet")["set_id"].to_pylist()
        assert set(docs) == {m["pack_id"]}
    assert rel["sets"] == ["set-a", "set-b"] and rel["one_set_per_shard"] is True
    assert rel["documents"] + len(rel["left_out"]) == rel["records_in"] == 8


def test_interleaved_sets_end_a_shard_at_each_change_and_the_counts_still_reconcile(tmp_path, recs):
    d, rows = recs
    a, b = of_set(rows[:4], "set-a"), of_set(rows[:4], "set-b")
    rel = cut_rows(tmp_path, [a[0], a[1], b[0], b[1], a[2], a[3], b[2], b[3]])
    assert [s["set"] for s in rel["shards"]] == ["set-a", "set-b", "set-a", "set-b"]
    assert [s["documents"] for s in rel["shards"]] == [2, 2, 2, 2]
    assert rel["documents"] == 8 and rel["left_out"] == []


def test_a_long_set_still_splits_by_size_and_every_part_keeps_its_set(tmp_path, recs):
    d, rows = recs
    rel = cut_rows(tmp_path, of_set(rows, "set-a") + of_set(rows[:3], "set-b"), max_tokens=250)
    sets = [s["set"] for s in rel["shards"]]
    assert sets.count("set-a") >= 2 and sets[-1] == "set-b" and set(sets) == {"set-a", "set-b"}
    assert all(s["pack_id"] == s["set"] for s in rel["shards"])
    assert sum(s["documents"] for s in rel["shards"] if s["set"] == "set-a") == len(rows)


def test_a_pack_id_that_is_stated_is_refused_and_nothing_is_written(tmp_path, recs):
    d, rows = recs
    with pytest.raises(cut.CutError, match="pack_id 'post-sft'.*source set"):
        cut_rows(tmp_path, of_set(rows, "set-a"), description={"pack_id": "post-sft"})
    assert not (tmp_path / "out").exists() and not list(tmp_path.glob("out*"))


def test_mixed_sets_keeps_the_old_cut_and_allows_a_pack_id(tmp_path, recs):
    d, rows = recs
    rel = cut_rows(tmp_path, of_set(rows[:4], "set-a") + of_set(rows[:4], "set-b"), one_set_per_shard=False, description={"pack_id": "post-sft"})
    assert len(rel["shards"]) == 1 and rel["shards"][0]["set"] is None and rel["shards"][0]["pack_id"] == "post-sft"
    assert rel["sets"] == [] and rel["one_set_per_shard"] is False


def test_a_record_without_a_set_is_left_out_with_its_reason_and_the_counts_reconcile(tmp_path, recs):
    d, rows = recs
    rs = of_set(rows[:3], "set-a")
    rs[1]["set"] = ""
    del rs[2]["set"]
    rel = cut_rows(tmp_path, rs)
    assert rel["documents"] == 1 and rel["left_out_by_reason"] == {"bad_set": 2}
    assert rel["documents"] + len(rel["left_out"]) == rel["records_in"] == 3


# ---- the split

@pytest.mark.parametrize("label, described", [("validation", "train"), ("train", "validation"), ("eval", "train")])
def test_a_record_labelled_with_another_split_than_the_description_stops_the_run_before_any_file(tmp_path, recs, label, described):
    d, rows = recs
    with pytest.raises(cut.CutError, match=f"labelled split .*described as split {described!r}.*one split"):
        cut_rows(tmp_path, of_set(rows[:3], "set-a", label), description={"split": described})
    assert not list(tmp_path.glob("out*"))


def test_the_eval_label_of_the_sft_route_is_the_validation_split(tmp_path, recs):
    d, rows = recs
    rel = cut_rows(tmp_path, of_set(rows[:3], "set-a", "eval"), description={"split": "validation"})
    assert [(s["split"]) for s in rel["shards"]] == ["validation"]
    assert {m["split"] for m in manifests(tmp_path / "out", rel)} == {"validation"}


def test_an_unknown_label_is_refused(tmp_path, recs):
    d, rows = recs
    with pytest.raises(cut.CutError, match="the record's split is 'val'"):
        cut_rows(tmp_path, of_set(rows[:3], "set-a", "val"))


def test_with_no_described_split_each_shard_takes_the_records_own_label_and_never_two(tmp_path, recs):
    d, rows = recs
    rel = cut_rows(tmp_path, of_set(rows[:3], "set-a", "train", "t1") + of_set(rows[:3], "set-a", "validation", "v") + of_set(rows[:2], "set-a", "train", "t2"))
    assert [s["split"] for s in rel["shards"]] == ["train", "validation", "train"]
    assert [s["documents"] for s in rel["shards"]] == [3, 3, 2]
    assert {s["pack_id"] for s in rel["shards"]} == {"set-a"}


def test_unlabelled_records_with_no_described_split_leave_the_split_null(tmp_path, recs):
    d, rows = recs
    rel = cut_rows(tmp_path, of_set(rows[:3], "set-a"))
    assert [s["split"] for s in rel["shards"]] == [None]


def test_a_split_is_one_per_shard_with_mixed_sets_too(tmp_path, recs):
    d, rows = recs
    rel = cut_rows(tmp_path, of_set(rows[:2], "set-a", "train") + of_set(rows[:2], "set-b", "validation"), one_set_per_shard=False)
    assert [s["split"] for s in rel["shards"]] == ["train", "validation"]


# ---- the command line

def argv(tmp_path, rows, *extra):
    f = base._write(tmp_path / "in.jsonl", rows)
    return ["--records", str(f), "--out", str(tmp_path / "out"), "--dictionary-sha256", base.D, "--encoder-sha256", base.E, "--tokenizer-sha256", base.TOK, *extra]


def test_the_command_line_cuts_by_set_and_mixed_sets_is_a_flag(tmp_path, recs, capsys):
    d, rows = recs
    both = of_set(rows[:3], "set-a") + of_set(rows[:3], "set-b")
    assert cut.main(argv(tmp_path, both)) == 0
    capsys.readouterr()
    rel = json.loads((tmp_path / "out" / "release.manifest").read_text(encoding="utf-8"))
    assert [s["set"] for s in rel["shards"]] == ["set-a", "set-b"]
    again = tmp_path / "second"
    again.mkdir()
    assert cut.main(argv(again, both, "--mixed-sets", "--pack-id", "post-sft")) == 0
    capsys.readouterr()
    assert len(json.loads((again / "out" / "release.manifest").read_text(encoding="utf-8"))["shards"]) == 1


def test_the_command_line_refuses_a_pack_id_without_mixed_sets(tmp_path, recs):
    d, rows = recs
    with pytest.raises(cut.CutError, match="source set"):
        cut.main(argv(tmp_path, of_set(rows[:3], "set-a"), "--pack-id", "post-sft"))
    assert not (tmp_path / "out").exists()


# ---- per-set descriptions

def test_set_descriptions_reach_the_shards_of_their_set_and_the_release(tmp_path, recs):
    d, rows = recs
    rel = cut_rows(tmp_path, of_set(rows[:3], "set-a") + of_set(rows[:3], "set-b"),
                   set_descriptions={"set-a": {"language": "en", "domain": "chat"}, "set-b": {"language": "hi"}}, description={"dataset_version": "v1"})
    by_set = {m["pack_id"]: m for m in manifests(tmp_path / "out", rel)}
    assert (by_set["set-a"]["language"], by_set["set-a"]["domain"], by_set["set-b"]["language"], by_set["set-b"]["domain"]) == ("en", "chat", "hi", None)
    assert by_set["set-a"]["dataset_version"] == by_set["set-b"]["dataset_version"] == "v1"
    assert rel["set_descriptions"]["set-b"]["language"] == "hi"


def test_a_set_description_needs_one_set_per_shard(tmp_path, recs):
    d, rows = recs
    with pytest.raises(cut.CutError, match="needs one set per shard"):
        cut_rows(tmp_path, of_set(rows[:3], "set-a"), set_descriptions={"set-a": {"language": "en"}}, one_set_per_shard=False)


def test_a_label_that_conflicts_with_the_sets_own_split_is_refused(tmp_path, recs):
    d, rows = recs
    with pytest.raises(cut.CutError, match="labelled split 'validation' but the cut is described as split 'train'"):
        cut_rows(tmp_path, of_set(rows[:3], "set-a", "validation"), set_descriptions={"set-a": {"split": "train"}})
    assert not list(tmp_path.glob("out*"))


def test_the_command_line_takes_a_set_descriptions_file_and_the_require_flag(tmp_path, recs, capsys):
    d, rows = recs
    f = tmp_path / "descriptions.json"
    f.write_text(json.dumps({"set-a": {"language": "en"}}), encoding="utf-8")
    both = of_set(rows[:3], "set-a") + of_set(rows[:3], "set-b")
    with pytest.raises(cut.CutError, match="does not state"):
        cut.main(argv(tmp_path, both, "--set-descriptions", str(f), "--require-set-descriptions"))
    assert not (tmp_path / "out").exists()
    assert cut.main(argv(tmp_path, both, "--set-descriptions", str(f))) == 0
    capsys.readouterr()
    rel = json.loads((tmp_path / "out" / "release.manifest").read_text(encoding="utf-8"))
    assert {s["pack_id"]: s["description"]["language"] for s in rel["shards"]} == {"set-a": "en", "set-b": None}


# ---- a null split in a set row (Data A's re-review of #2330 at ed4abc6f): it must not clear the split the cut was asked for

@pytest.mark.parametrize("asked, row, refused", [
    ("train", {"split": None}, True), ("validation", {"split": None}, True),
    (None, {"split": None}, False),                    # the cut asks for no split: null is what it already is
    ("train", {}, False), ("train", {"split": "validation"}, False), ("train", {"split": "train"}, False),
])
def test_set_description_table_refuses_a_null_split_only_where_it_would_clear_a_requested_one(asked, row, refused):
    described = cut.ps.shard_description({"split": asked} if asked else None)
    if refused:
        with pytest.raises(cut.CutError, match=rf"set_descriptions\['s'\]: split is null but the cut is described as split '{asked}'"):
            cut.set_description_table(described, {"s": row})
    else:
        table = cut.set_description_table(described, {"s": row})
        assert table["s"]["split"] == (row["split"] if "split" in row else asked)
