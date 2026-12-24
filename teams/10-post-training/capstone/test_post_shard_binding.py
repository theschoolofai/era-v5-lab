"""`post_shard_cut.release_binding_problem`: an existing cut IS the cut its input rows give, in both directions.

Data A's re-reviews of #2330 (e65923ac) and #2333 (d6dad457): the check of a cut against its rows (the resumption of a cut and the release's shard stage) looked at the documents that were
in the shards, so a cut made from other rows was still reused; and it kept its own idea of which rows the writer writes, so an honest cut that dropped an empty record could not be reused.
Here the honest cuts of many kinds of inputs (rows the writer refuses, repeated ids, rows with no set, a row too long for a shard, split labels, mixed sets) are all accepted, and
every way of changing the rows, or the metadata that names the codec and the split, while the cut stays as it was is refused.

    python -m pytest capstone/test_post_shard_binding.py -q

Uses the tiny stand-in codec of test_sft_g5_native.py; needs Team 5's harness and pyarrow."""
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
    from test_post_shard_cut import native_standin  # noqa: F401  (fixture)
    from test_sft_g5_resume import deterministic, standin  # noqa: F401  (fixtures)
except ImportError as exc:       # Team 5's harness is not in this checkout
    pytest.skip(f"Team 5 harness not available: {exc}", allow_module_level=True)
import post_shard_cut as cut  # noqa: E402

nat = base.nat
PINS = {"dictionary_sha256": base.D, "encoder_sha256": base.E}


def _rehash(rec):
    rec["content_sha256"] = nat.g10._native().content_hash(rec)
    return rec


def _made(tmp_path, files, **over):
    """Cut `files` ({file name: rows}) as set `t` and return (paths, folder, file_sets)."""
    paths = [base._write(tmp_path / "in" / name, rows) if (tmp_path / "in").mkdir(exist_ok=True) is None else None for name, rows in files.items()]
    out = tmp_path / "out"
    base._cut(paths, out, **over)
    return paths, out, {p.name: "t" for p in paths}


def _problem(paths, out, file_sets, edit=None, expected_markers=None):
    rel = json.loads((out / "release.manifest").read_text(encoding="utf-8"))
    if edit:
        edit(rel)
    return cut.release_binding_problem(rel, out, paths, PINS, file_sets, expected_markers=expected_markers)


@pytest.fixture
def rows(native_standin):
    d, codec = native_standin
    return nat.records(codec, 8, "train")


def _quiet(row, name):
    q = copy.deepcopy(row)
    q["id"] = name
    for t in q["turns"]:
        t["train"] = False
    q.update(loss_mask=[0] * len(q["loss_mask"]), train_turns=[])
    return _rehash(q)


# ---- the honest cut is accepted, whatever the writer left out ----

def test_an_honest_plain_cut_is_accepted(tmp_path, rows):
    paths, out, fs = _made(tmp_path, {"a.jsonl": rows})
    assert _problem(paths, out, fs) is None


def test_an_honest_cut_that_dropped_an_empty_record_is_accepted(tmp_path, rows):
    """Data A's #2330 finding 1: an empty record with a valid content hash passes the native record check and is left out by the writer; the reuse scan raised IndexError on it."""
    empty = copy.deepcopy(rows[1])
    empty["id"] = "train/empty"
    empty.update(input_ids=[], loss_mask=[], turns=[], train_turns=[])
    nat.g10._native().validate_record(_rehash(empty), expect_codec=nat.PINS)                    # it passes the record check, so only the writer can refuse it
    paths, out, fs = _made(tmp_path, {"a.jsonl": [rows[0], empty, rows[2]]})
    rel = json.loads((out / "release.manifest").read_text(encoding="utf-8"))
    assert [e["reason"] for e in rel["left_out"] if e["id"] == "train/empty"] == ["bad_record"], rel["left_out"]
    assert _problem(paths, out, fs) is None


@pytest.mark.parametrize("what", ["quiet", "duplicate", "bad_set", "invalid", "too_long"])
def test_an_honest_cut_that_left_a_row_out_is_accepted_and_listing_it_is_required(tmp_path, rows, what):
    extra = {"quiet": lambda: _quiet(rows[3], "train/quiet"), "duplicate": lambda: copy.deepcopy(rows[0]),
             "bad_set": lambda: _rehash({**copy.deepcopy(rows[4]), "id": "train/noset", "set": ""}),
             "invalid": lambda: {**copy.deepcopy(rows[5]), "loss_mask": [1] * len(rows[5]["loss_mask"])}, "too_long": lambda: copy.deepcopy(rows[6])}[what]()
    over = {"max_tokens": len(rows[6]["input_ids"])} if what == "too_long" else {}
    if what == "too_long":
        extra["id"] = "train/long"
        extra["input_ids"] = list(extra["input_ids"]) * 3
        extra["loss_mask"] = list(extra["loss_mask"]) * 3
    paths, out, fs = _made(tmp_path, {"a.jsonl": [rows[0], rows[1], extra, rows[2]]}, **over)
    rel = json.loads((out / "release.manifest").read_text(encoding="utf-8"))
    assert rel["left_out"], "the row was not left out"
    assert _problem(paths, out, fs) is None
    assert _problem(paths, out, fs, lambda r: r.update(left_out=[])) is not None                # a release that does not list what was left out is not this cut
    assert _problem(paths, out, fs, lambda r: r["left_out"].append({"id": "train/other", "reason": "duplicate_id"})) is not None


def test_an_honest_cut_with_split_labels_and_no_described_split_is_accepted(tmp_path, rows):
    labelled = [copy.deepcopy(r) for r in rows]
    for r in labelled[::2]:
        r["split"] = "validation"
    paths, out, fs = _made(tmp_path, {"a.jsonl": labelled})
    rel = json.loads((out / "release.manifest").read_text(encoding="utf-8"))
    assert {s["split"] for s in rel["shards"]} == {"train", "validation"}
    assert _problem(paths, out, fs) is None


def test_an_honest_mixed_sets_cut_is_accepted(tmp_path, rows):
    paths, out, fs = _made(tmp_path, {"a.jsonl": rows[:4], "b.jsonl": rows[4:]}, one_set_per_shard=False)
    assert _problem(paths, out, fs) is None


def test_an_honest_cut_whose_every_row_of_a_buffer_was_refused_is_accepted(tmp_path, native_standin):
    d, codec = native_standin
    rows = nat.records(codec, 6, "train")
    quiet = [_quiet(rows[i], f"train/quiet{i}") for i in range(3)]
    room = max(len(r["input_ids"]) + 1 for r in rows[3:]) + 1
    paths, out, fs = _made(tmp_path, {"a.jsonl": quiet + rows[3:]}, max_tokens=room)
    assert _problem(paths, out, fs) is None


# ---- the other direction: the rows changed and the cut stayed ----

def _rewrite(paths, fn):
    for p in paths:
        rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        p.write_text("".join(json.dumps(r) + "\n" for r in fn(rows)), encoding="utf-8")


def test_a_dropped_duplicate_replaced_by_a_new_valid_record_is_not_the_cut(tmp_path, rows):
    """Data A's #2330 finding 2 and #2333 finding 1: the cut wrote three documents and listed the duplicate; the rows now give four."""
    paths, out, fs = _made(tmp_path, {"a.jsonl": [rows[0], rows[1], copy.deepcopy(rows[0]), rows[2]]})
    assert _problem(paths, out, fs) is None                                                     # the control: the honest inputs
    def renamed(rs):
        rs[2]["id"] = "train/brand-new"
        _rehash(rs[2])
        return rs
    _rewrite(paths, renamed)
    got = _problem(paths, out, fs)
    assert got is not None and ("left_out" in got or "no shard" in got), got


def test_a_row_added_to_the_inputs_that_the_cut_does_not_hold_is_not_the_cut(tmp_path, rows):
    paths, out, fs = _made(tmp_path, {"a.jsonl": rows[:5]})
    _rewrite(paths, lambda rs: rs + [_rehash({**copy.deepcopy(rows[6]), "id": "train/extra"})])
    got = _problem(paths, out, fs)
    assert got is not None and ("no shard" in got or "counts" in got), got


def test_a_row_removed_from_the_inputs_whose_document_is_in_the_cut_is_not_the_cut(tmp_path, rows):
    paths, out, fs = _made(tmp_path, {"a.jsonl": rows[:5]})
    _rewrite(paths, lambda rs: rs[:-1])
    got = _problem(paths, out, fs)
    assert got is not None and ("not a row the inputs give" in got or "counts" in got), got


def test_a_document_in_two_shards_is_refused(tmp_path, rows):
    paths, out, fs = _made(tmp_path, {"a.jsonl": rows}, max_tokens=len(rows[0]["input_ids"]) * 2)
    rel = json.loads((out / "release.manifest").read_text(encoding="utf-8"))
    assert len(rel["shards"]) > 1
    import shutil
    first, second = rel["shards"][0]["shard_id"], rel["shards"][1]["shard_id"]
    for ext in (".bin", ".mask", ".idx.npy", ".docs.parquet", ".json"):                        # the second shard becomes a copy of the first
        shutil.copy(out / f"{first}{ext}", out / f"{second}{ext}")
    got = _problem(paths, out, fs)
    assert got is not None


def test_every_vocabulary_size_changed_consistently_is_not_the_cut(tmp_path, rows):
    """Data A's #2330 finding 3 and #2333: all records say another vocabulary size; the release and the shards keep the old one."""
    paths, out, fs = _made(tmp_path, {"a.jsonl": rows})
    assert _problem(paths, out, fs) is None
    def bigger(rs):
        for r in rs:
            r["provenance"]["codec"]["vocab_size"] += 1
        return rs
    _rewrite(paths, bigger)
    got = _problem(paths, out, fs)
    assert got is not None and "vocabulary size" in got, got


def test_a_record_split_changed_to_validation_when_no_split_was_described_is_not_the_cut(tmp_path, rows):
    paths, out, fs = _made(tmp_path, {"a.jsonl": rows})
    assert _problem(paths, out, fs) is None
    def moved(rs):
        rs[0]["split"] = "validation"
        return rs
    _rewrite(paths, moved)
    got = _problem(paths, out, fs)
    assert got is not None and "split" in got, got


def test_a_described_split_of_null_is_the_records_label_for_every_document(tmp_path, rows):
    """Data A's #2333 finding 2: with the description split null, the published record that says validation has to be a validation document."""
    paths, out, fs = _made(tmp_path, {"a.jsonl": rows})
    assert _problem(paths, out, fs, lambda r: r["description"].update(split=None)) is None
    def moved(rs):
        for r in rs:
            r["split"] = "validation"
        return rs
    _rewrite(paths, moved)
    got = _problem(paths, out, fs, lambda r: r["description"].update(split=None))
    assert got is not None and "split" in got, got


def _swap_two_markers(rs):
    for r in rs:
        m = r["provenance"]["codec"]["markers"]
        m["<|im_start|>"], m["<|im_end|>"] = m["<|im_end|>"], m["<|im_start|>"]
    return rs


def test_two_marker_ids_swapped_in_every_record_are_not_the_cut(tmp_path, rows):
    """Data A's #2333 finding 3: the sorted allowed ids are the same after a swap; the names are not."""
    paths, out, fs = _made(tmp_path, {"a.jsonl": rows})
    assert _problem(paths, out, fs) is None
    _rewrite(paths, _swap_two_markers)
    assert _problem(paths, out, fs) is not None


def test_a_marker_id_changed_in_every_record_and_in_the_release_but_not_in_the_shards_is_not_the_cut(tmp_path, rows):
    paths, out, fs = _made(tmp_path, {"a.jsonl": rows})
    rel = json.loads((out / "release.manifest").read_text(encoding="utf-8"))
    names = list(rel["markers"])
    def shifted(rs):
        for r in rs:
            r["provenance"]["codec"]["markers"][names[0]] = rel["markers"][names[0]] + 1000
        return rs
    _rewrite(paths, shifted)
    def release_follows(r):
        r["markers"][names[0]] += 1000
        r["allowed_special_ids"] = sorted(r["markers"].values())
    got = _problem(paths, out, fs, release_follows)
    assert got is not None, got                                                                  # the shard manifests still hold the original ids


def test_a_release_without_the_named_markers_or_with_other_names_is_not_the_cut(tmp_path, rows):
    paths, out, fs = _made(tmp_path, {"a.jsonl": rows})
    assert _problem(paths, out, fs) is None
    assert "cut it again" in _problem(paths, out, fs, lambda r: r.pop("markers"))
    def swapped(r):
        m = r["markers"]
        m["<|im_start|>"], m["<|im_end|>"] = m["<|im_end|>"], m["<|im_start|>"]
    assert "name the marker ids" in _problem(paths, out, fs, swapped)


def test_the_marker_ids_must_be_the_dictionarys_own_when_the_dictionary_is_given(tmp_path, rows):
    paths, out, fs = _made(tmp_path, {"a.jsonl": rows})
    rel = json.loads((out / "release.manifest").read_text(encoding="utf-8"))
    good = base._dictionary(tmp_path / "dict", rel["markers"])
    assert _problem(paths, out, fs, expected_markers=cut._dictionary_marker_ids(good)) is None
    other = base._dictionary(tmp_path / "dict2", rel["markers"], shift="<|im_end|>")
    got = _problem(paths, out, fs, expected_markers=cut._dictionary_marker_ids(other))
    assert got is not None and "dictionary" in got, got


def test_a_shard_manifest_that_names_another_codec_than_the_records_is_not_the_cut(tmp_path, rows):
    paths, out, fs = _made(tmp_path, {"a.jsonl": rows})
    rel = json.loads((out / "release.manifest").read_text(encoding="utf-8"))
    mf = out / f"{rel['shards'][0]['shard_id']}.json"
    original = mf.read_text(encoding="utf-8")
    m = json.loads(original)
    for key, bad in (("vocab_size", m["vocab_size"] + 1), ("eos_id", m["eos_id"] + 1), ("allowed_special_ids", m["allowed_special_ids"][:-1])):
        mf.write_text(json.dumps({**m, key: bad}), encoding="utf-8")
        got = _problem(paths, out, fs)
        assert got is not None and "manifest" in got, (key, got)
    mf.write_text(original, encoding="utf-8")                                               # the bytes the writer wrote: the entry's manifest_sha256 is the file's
    assert _problem(paths, out, fs) is None


def test_records_in_and_documents_of_the_release_must_be_what_the_rows_give(tmp_path, rows):
    paths, out, fs = _made(tmp_path, {"a.jsonl": rows})
    assert _problem(paths, out, fs, lambda r: r.update(records_in=r["records_in"] + 1)) is not None
    assert _problem(paths, out, fs, lambda r: r.update(documents=r["documents"] - 1)) is not None


# ---- Data A's re-review of #2330 at 1fccb9c8 ----

@pytest.mark.parametrize("bad_id", [5, 2.5, True, ["x"], {"a": 1}, ""], ids=["int", "float", "bool", "list", "object", "empty"])
def test_a_record_whose_id_is_not_text_is_left_out_with_a_null_id_and_the_honest_cut_is_reused(tmp_path, rows, bad_id):
    """Finding 1: the writer records a null id for a record whose id is not text, while the reuse scan kept the number (an honest cut was refused on resume), and a list-valued id raised
    TypeError in a fresh cut (an unhashable id in a set)."""
    odd = _rehash({**copy.deepcopy(rows[1]), "id": bad_id})
    nat.g10._native().validate_record(odd, expect_codec=nat.PINS)                               # the record check does not refuse it: only the writer's rule does
    paths, out, fs = _made(tmp_path, {"a.jsonl": [rows[0], odd, rows[2]]})
    rel = json.loads((out / "release.manifest").read_text(encoding="utf-8"))
    recorded = bad_id if isinstance(bad_id, str) else None                                    # the writer records text as it is (the empty text too) and anything else as null
    assert [(e["id"], e["reason"]) for e in rel["left_out"]] == [(recorded, "bad_record")], rel["left_out"]
    assert rel["documents"] == 2 and rel["records_in"] == 3
    assert _problem(paths, out, fs) is None
    pop = cut.cut_population(paths, PINS, fs)
    assert pop["left_out"] == [(recorded, "bad_record")] and set(pop["rows"]) == {rows[0]["id"], rows[2]["id"]}


def test_two_records_with_the_same_unusable_id_are_both_left_out_not_a_duplicate(tmp_path, rows):
    a, b = (_rehash({**copy.deepcopy(rows[i]), "id": [1, 2]}) for i in (1, 3))
    paths, out, fs = _made(tmp_path, {"a.jsonl": [rows[0], a, b]})
    rel = json.loads((out / "release.manifest").read_text(encoding="utf-8"))
    assert sorted(e["reason"] for e in rel["left_out"]) == ["bad_record", "bad_record"]
    assert _problem(paths, out, fs) is None


@pytest.mark.parametrize("entry", [{"id": None, "reason": None}, {"id": 5, "reason": "bad_record"}, {"reason": "bad_record", "id": ["x"]}, "text", 7, {"id": "x"}, {"id": None, "reason": 3}],
                         ids=["null-reason", "numeric-id", "list-id", "string", "number", "no-reason", "numeric-reason"])
def test_a_malformed_left_out_entry_is_a_refusal_never_an_exception(tmp_path, rows, entry):
    """Finding 2: an entry with the same id and a null reason raised TypeError when the two lists were sorted for comparison."""
    empty = copy.deepcopy(rows[1])
    empty["id"] = "train/empty"
    empty.update(input_ids=[], loss_mask=[], turns=[], train_turns=[])
    paths, out, fs = _made(tmp_path, {"a.jsonl": [rows[0], _rehash(empty)]})
    got = _problem(paths, out, fs, lambda r: r["left_out"].append(entry))
    assert isinstance(got, str) and got, got
    assert isinstance(_problem(paths, out, fs, lambda r: r.update(left_out=None)), str)


def _rewrite_manifest(out, sid, edit):
    """Change a shard manifest on disk the way a forger would: the release entry's manifest_sha256 is made to match the new file, so only the content can give it away."""
    mf = out / f"{sid}.json"
    m = json.loads(mf.read_text(encoding="utf-8"))
    edit(m)
    mf.write_text(json.dumps(m, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return lambda r: [e.update(manifest_sha256=cut.ps.sha256_file(mf)) for e in r["shards"] if e["shard_id"] == sid]


def _rewrite_sidecar(out, sid, column, values):
    import pyarrow as pa
    import pyarrow.parquet as pq
    path = out / f"{sid}.docs.parquet"
    table = pq.read_table(path)
    table = table.set_column(table.schema.get_field_index(column), column, pa.array(values))
    pq.write_table(table, path)
    return _rewrite_manifest(out, sid, lambda m: m.update(docs_sha256=cut.ps.sha256_file(path)))


@pytest.mark.parametrize("key,bad", [("tokens", lambda v: v + 1), ("trained_tokens", lambda v: v - 1), ("trained_tokens", float), ("documents", lambda v: v + 1), ("records_in", lambda v: v + 1)])
def test_release_totals_must_be_what_its_shards_and_rows_give(tmp_path, rows, key, bad):
    paths, out, fs = _made(tmp_path, {"a.jsonl": rows})
    got = _problem(paths, out, fs, lambda r: r.update({key: bad(r[key])}))
    assert isinstance(got, str), (key, got)


def test_the_release_left_out_by_reason_must_count_its_left_out_entries(tmp_path, rows):
    paths, out, fs = _made(tmp_path, {"a.jsonl": [rows[0], copy.deepcopy(rows[0]), *rows[1:3]]})
    assert "left_out_by_reason" in _problem(paths, out, fs, lambda r: r.update(left_out_by_reason={"duplicate_id": 2}))
    assert "left_out_by_reason" in _problem(paths, out, fs, lambda r: r.update(left_out_by_reason={}))


@pytest.mark.parametrize("key", ["documents", "token_count", "trained_tokens"])
@pytest.mark.parametrize("how", ["entry", "manifest", "float-entry", "float-manifest"])
def test_a_shard_entry_and_a_shard_manifest_must_hold_the_counts_of_the_shard_itself(tmp_path, rows, key, how):
    """Finding 3: counts in the release entry or the manifest that are not the shard's own (one is also a float equal to the real count) were reused."""
    paths, out, fs = _made(tmp_path, {"a.jsonl": rows})
    rel = json.loads((out / "release.manifest").read_text(encoding="utf-8"))
    sid = rel["shards"][0]["shard_id"]
    real = rel["shards"][0][key]
    if how == "entry":
        got = _problem(paths, out, fs, lambda r: r["shards"][0].update({key: real + 1}))
    elif how == "float-entry":
        got = _problem(paths, out, fs, lambda r: r["shards"][0].update({key: float(real)}))
    else:
        fix = _rewrite_manifest(out, sid, lambda m: m.update({key: real + 1 if how == "manifest" else float(real)}))
        got = _problem(paths, out, fs, fix)
    assert isinstance(got, str) and got, (key, how, got)


def test_a_manifest_hash_in_the_release_entry_must_be_the_manifest_files(tmp_path, rows):
    paths, out, fs = _made(tmp_path, {"a.jsonl": rows})
    assert "manifest_sha256" in _problem(paths, out, fs, lambda r: r["shards"][0].update(manifest_sha256="0" * 64))


@pytest.mark.parametrize("where", ["release", "manifest-encoder", "manifest-dictionary", "manifest-tokenizer"])
def test_the_encoder_dictionary_and_tokenizer_pins_of_the_release_and_the_manifests_are_the_cuts(tmp_path, rows, where):
    paths, out, fs = _made(tmp_path, {"a.jsonl": rows})
    sid = json.loads((out / "release.manifest").read_text(encoding="utf-8"))["shards"][0]["shard_id"]
    other = "f" * 64
    if where == "release":
        got = _problem(paths, out, fs, lambda r: r["pins"].update(encoder_sha256=other))
    else:
        key = where.split("-")[1] + "_sha256"
        got = _problem(paths, out, fs, _rewrite_manifest(out, sid, lambda m: m.update({key: other})))
    assert isinstance(got, str) and got, (where, got)


@pytest.mark.parametrize("column,make", [("role", lambda n: ["dpo_chosen"] * n), ("n_trained", lambda n: [1] * n), ("n_tokens", lambda n: [1] * n)])
def test_the_sidecar_columns_role_n_trained_and_n_tokens_must_be_the_documents_own(tmp_path, rows, column, make):
    """Finding 3: a sidecar whose role or trained-token counts were rewritten, with the manifest's docs_sha256 and the entry's hash rewritten to match, was reused."""
    paths, out, fs = _made(tmp_path, {"a.jsonl": rows})
    sid = json.loads((out / "release.manifest").read_text(encoding="utf-8"))["shards"][0]["shard_id"]
    n = json.loads((out / f"{sid}.json").read_text(encoding="utf-8"))["documents"]
    fix = _rewrite_sidecar(out, sid, column, make(n))
    got = _problem(paths, out, fs, fix)
    assert isinstance(got, str) and got, (column, got)


def test_an_extra_valid_shard_in_the_folder_that_the_release_does_not_list_is_not_the_cut(tmp_path, rows):
    """Finding 3: the folder reader (`list_shards`) returned four documents while the accepted release reported three."""
    paths, out, fs = _made(tmp_path, {"a.jsonl": rows[:4]})
    side = tmp_path / "side"
    base._cut([paths[0]], side, name="zz")
    for f in side.glob("zz-*"):
        (out / f.name).write_bytes(f.read_bytes())
    got = _problem(paths, out, fs)
    assert "does not list" in got, got
    for f in out.glob("zz-*"):
        f.unlink()
    assert _problem(paths, out, fs) is None                                                     # control: the folder as the cutter left it


def test_a_release_that_lists_a_shard_that_is_not_in_the_folder_is_not_the_cut(tmp_path, rows):
    paths, out, fs = _made(tmp_path, {"a.jsonl": rows})
    sid = json.loads((out / "release.manifest").read_text(encoding="utf-8"))["shards"][0]["shard_id"]
    (out / f"{sid}.json").rename(out / "moved.txt")
    assert isinstance(_problem(paths, out, fs), str)


def test_the_shard_manifest_is_read_once_per_shard_not_once_per_document(tmp_path, native_standin, monkeypatch):
    """The Data A note: `shard_documents_problem` re-read and parsed the manifest inside the per-document loop."""
    d, codec = native_standin
    seen = []
    real = Path.read_text

    def counting(self, *a, **kw):
        if self.name.endswith(".json") and self.name.startswith("post-"):
            seen.append(self.name)
        return real(self, *a, **kw)

    reads = []
    for n, sub in ((3, "x"), (9, "y")):
        (tmp_path / sub).mkdir()
        paths, out, fs = _made(tmp_path / sub, {"a.jsonl": nat.records(codec, n, "train")})
        seen.clear()
        monkeypatch.setattr(Path, "read_text", counting)
        assert _problem(paths, out, fs) is None
        monkeypatch.setattr(Path, "read_text", real)
        reads.append(len(seen))
    assert reads[0] == reads[1], reads                                                          # the number of reads does not grow with the number of documents


# ---- Data A's re-review of #2330 at 7f58abde ----

def test_a_buffer_of_which_the_writer_refuses_every_document_gives_the_writers_own_reason_and_names_no_shard(tmp_path, rows):
    """Finding 1: a buffer holding only a record with an id that is not text was reported as `too_long_for_a_shard` (the id was not looked at), so the honest cut was refused on reuse; and
    the entry named a shard that is never written (the next shard written takes its number, and a last buffer has none)."""
    odd = _rehash({**copy.deepcopy(rows[1]), "id": 5})
    paths, out, fs = _made(tmp_path, {"a.jsonl": [rows[0], odd]}, max_tokens=len(rows[0]["input_ids"]) + 1)
    rel = json.loads((out / "release.manifest").read_text(encoding="utf-8"))
    assert [(e["id"], e["reason"]) for e in rel["left_out"]] == [(None, "bad_record")], rel["left_out"]
    assert all("shard" not in e for e in rel["left_out"]), rel["left_out"]
    assert [s["documents"] for s in rel["shards"]] == [1]
    assert _problem(paths, out, fs) is None


def test_a_refused_buffer_in_the_middle_does_not_name_the_shard_that_takes_its_number(tmp_path, rows):
    longest = max(rows, key=lambda r: len(r["input_ids"]))
    odd = _rehash({**copy.deepcopy(longest), "id": ["x"]})
    others = [r for r in rows if r is not longest][:2]
    paths, out, fs = _made(tmp_path, {"a.jsonl": [odd, *others]}, max_tokens=len(odd["input_ids"]) + 1)      # the long row fills a buffer of its own: it is flushed alone, and refused
    rel = json.loads((out / "release.manifest").read_text(encoding="utf-8"))
    assert [(e["id"], e["reason"]) for e in rel["left_out"]] == [(None, "bad_record")], rel["left_out"]
    assert "shard" not in rel["left_out"][0]
    assert _problem(paths, out, fs) is None


@pytest.mark.parametrize("key,bad", [("records_in", float), ("documents", float), ("records_in", lambda v: True if v == 1 else float(v)), ("tokens", float)],
                         ids=["records_in-float", "documents-float", "records_in-float-again", "tokens-float"])
def test_a_float_count_in_the_release_is_not_the_count(tmp_path, rows, key, bad):
    """Finding 2: `3.0 == 3` in Python, so a float count equal to the true one passed."""
    paths, out, fs = _made(tmp_path, {"a.jsonl": rows})
    got = _problem(paths, out, fs, lambda r: r.update({key: bad(r[key])}))
    assert isinstance(got, str) and got, (key, got)


@pytest.mark.parametrize("how", ["bool", "float"])
def test_the_counts_by_reason_must_be_whole_numbers(tmp_path, rows, how):
    paths, out, fs = _made(tmp_path, {"a.jsonl": [rows[0], _quiet(rows[3], "train/quiet"), *rows[1:3]]})
    rel = json.loads((out / "release.manifest").read_text(encoding="utf-8"))
    assert rel["left_out_by_reason"] == {"zero_targets": 1}
    got = _problem(paths, out, fs, lambda r: r.update(left_out_by_reason={"zero_targets": True if how == "bool" else 1.0}))
    assert isinstance(got, str) and "left_out_by_reason" in got, got


def test_a_left_out_entry_without_an_id_is_not_an_explicit_null(tmp_path, rows):
    empty = copy.deepcopy(rows[1])
    empty["id"] = ""
    empty.update(input_ids=[], loss_mask=[], turns=[], train_turns=[])
    odd = _rehash({**copy.deepcopy(rows[3]), "id": 7})
    paths, out, fs = _made(tmp_path, {"a.jsonl": [rows[0], odd, rows[2]]})
    assert _problem(paths, out, fs) is None
    got = _problem(paths, out, fs, lambda r: r["left_out"][0].pop("id"))
    assert isinstance(got, str) and "id" in got, got


@pytest.mark.parametrize("how", ["reason", "dropped", "extra", "garbled"])
def test_the_manifest_and_the_release_must_list_the_same_left_out_documents_of_a_shard(tmp_path, rows, how):
    """Finding 3: a shard manifest's own left-out list was counted but never compared with the release's entries for that shard."""
    odd = _rehash({**copy.deepcopy(rows[3]), "id": 7})
    paths, out, fs = _made(tmp_path, {"a.jsonl": [rows[0], odd, rows[2]]})
    rel = json.loads((out / "release.manifest").read_text(encoding="utf-8"))
    sid = rel["shards"][0]["shard_id"]
    assert [e.get("shard") for e in rel["left_out"]] == [sid]

    def edit(m):
        if how == "reason":
            m["left_out"][0]["reason"] = "zero_targets"
        elif how == "dropped":
            m["left_out"].clear()
            m["records_in"] = m["documents"]
        elif how == "extra":
            m["left_out"].append({"id": "train/ghost", "index": 9, "reason": "duplicate_id"})
            m["records_in"] += 1
        else:
            m["left_out"][0]["index"] = "zero"
    got = _problem(paths, out, fs, _rewrite_manifest(out, sid, edit))
    assert isinstance(got, str) and got, (how, got)


@pytest.mark.parametrize("how", ["moved", "unknown", "stripped"])
def test_a_release_entry_must_name_the_shard_whose_manifest_left_it_out(tmp_path, rows, how):
    odd = _rehash({**copy.deepcopy(rows[3]), "id": 7})
    paths, out, fs = _made(tmp_path, {"a.jsonl": [rows[0], odd, rows[2]]})

    def edit(r):
        if how == "unknown":
            r["left_out"][0]["shard"] = "post-000099"
        elif how == "stripped":
            r["left_out"][0].pop("shard")
        else:
            r["left_out"][0]["shard"] = 3
    got = _problem(paths, out, fs, edit)
    assert isinstance(got, str) and got, (how, got)


@pytest.mark.parametrize("column,make", [("doc_id", lambda ids: [i + "-x" for i in ids]), ("effort", lambda ids: ["zzz"] * len(ids)),
                                         ("pair_id", lambda ids: ["p"] * len(ids))])
def test_the_sidecar_doc_id_effort_and_pair_id_must_be_the_input_rows(tmp_path, rows, column, make):
    """Finding 3: only record_id, set_id, content_sha256, role and the counts were bound to the source records; `doc_id`, `effort` and `pair_id` could be rewritten."""
    import pyarrow.parquet as pq
    paths, out, fs = _made(tmp_path, {"a.jsonl": rows})
    sid = json.loads((out / "release.manifest").read_text(encoding="utf-8"))["shards"][0]["shard_id"]
    ids = pq.read_table(out / f"{sid}.docs.parquet").column("record_id").to_pylist()
    assert _problem(paths, out, fs) is None
    fix = _rewrite_sidecar(out, sid, column, make(ids))
    got = _problem(paths, out, fs, fix)
    assert isinstance(got, str) and column in got, (column, got)


# ---- Data A's re-review of #2330 at 320890e8: a malformed manifest is a refusal, never an exception ----

@pytest.mark.parametrize("manifest", [[], "text", 7, None, [1, 2]], ids=["list", "string", "number", "null", "list-of-numbers"])
def test_a_shard_manifest_that_is_not_an_object_is_a_refusal_not_an_attribute_error(tmp_path, rows, manifest):
    paths, out, fs = _made(tmp_path, {"a.jsonl": rows})
    sid = json.loads((out / "release.manifest").read_text(encoding="utf-8"))["shards"][0]["shard_id"]
    (out / f"{sid}.json").write_text(json.dumps(manifest), encoding="utf-8")
    got = _problem(paths, out, fs)
    assert isinstance(got, str) and "manifest" in got, got


@pytest.mark.parametrize("entry", [{"index": 1, "reason": "bad_record"}, {"id": 5, "index": 1, "reason": "bad_record"}, "text", 7, {"id": None, "reason": "bad_record"},
                                   {"id": None, "index": 1}], ids=["no-id-key", "numeric-id", "string", "number", "no-index", "no-reason"])
def test_a_manifest_left_out_entry_without_its_mandatory_fields_is_a_refusal_not_a_key_error(tmp_path, rows, entry):
    odd = _rehash({**copy.deepcopy(rows[3]), "id": 7})
    paths, out, fs = _made(tmp_path, {"a.jsonl": [rows[0], odd, rows[2]]})
    sid = json.loads((out / "release.manifest").read_text(encoding="utf-8"))["shards"][0]["shard_id"]
    got = _problem(paths, out, fs, _rewrite_manifest(out, sid, lambda m: m["left_out"].append(entry)))
    assert isinstance(got, str) and got, got


def test_the_manifest_left_out_entry_that_lost_its_id_key_names_the_id(tmp_path, rows):
    odd = _rehash({**copy.deepcopy(rows[3]), "id": 7})
    paths, out, fs = _made(tmp_path, {"a.jsonl": [rows[0], odd, rows[2]]})
    sid = json.loads((out / "release.manifest").read_text(encoding="utf-8"))["shards"][0]["shard_id"]
    got = _problem(paths, out, fs, _rewrite_manifest(out, sid, lambda m: m["left_out"][0].pop("id")))
    assert isinstance(got, str) and "`id`" in got, got
