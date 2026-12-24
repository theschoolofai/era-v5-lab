"""`sft/post_shard_cut.py`: sft-record-v1 records in, a checked shard folder and a release manifest out.

Uses the tiny stand-in codec of test_sft_g5_native.py for real sft-record-v1 records (they carry the codec provenance and the content hash that
`validate_record` checks). Skipped without Team 5's harness and pyarrow, like the other native tests."""
from __future__ import annotations

import copy
import gzip
import hashlib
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
    import test_sft_g5_native as nat
    import test_sft_g5_shards as sh
    from test_sft_g5_native import native_standin  # noqa: F401  (fixture)
    from test_sft_g5_resume import deterministic, standin  # noqa: F401  (fixtures)
except ImportError as exc:       # Team 5's harness is not in this checkout
    pytest.skip(f"Team 5 harness not available: {exc}", allow_module_level=True)
import post_shard as ps  # noqa: E402
import post_shard_cut as cut  # noqa: E402

D, E = nat.PINS["dictionary_sha256"], nat.PINS["encoder_sha256"]


def _cut(records, out, **over):
    kw = dict(tokenizer_sha256=TOK, dictionary_sha256=D, encoder_sha256=E)
    kw.update(over)
    return cut.cut_records(records, out, **kw)


def _write(path, rows, gz=False):
    text = "".join(json.dumps(r) + "\n" for r in rows)
    if gz:
        with open(path, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as h:      # no time and no name in the header: the same rows are the same bytes
            h.write(text.encode("utf-8"))
    else:
        Path(path).write_text(text, encoding="utf-8")
    return path


NINE = ("<|im_start|>", "<|im_end|>", "<|think|>", "<|/think|>", "<|tool_call|>", "<|/tool_call|>", "<|tool_result|>", "<|/tool_result|>", "<|endoftext|>")


def _tokenizer_text(markers, drop=(), shift=None) -> str:
    added = [{"id": i + (1 if m == shift else 0), "content": m, "special": True} for m, i in sorted(markers.items()) if m in NINE and m not in drop]
    return json.dumps({"added_tokens": added})


def _dictionary(folder, markers, drop=(), shift=None):
    """A dictionary folder whose tokenizer_p1536.json carries the nine markers as added tokens (like the final dictionary's)."""
    folder.mkdir(exist_ok=True)
    (folder / "tokenizer_p1536.json").write_text(_tokenizer_text(markers, drop, shift), encoding="utf-8")
    return folder


def tokenizer_pin(folder) -> str:
    """The plan's `tokenizer_sha256` for a dictionary folder: the sha256 of its tokenizer_p1536.json."""
    return hashlib.sha256((Path(folder) / "tokenizer_p1536.json").read_bytes()).hexdigest()


TOK = hashlib.sha256(_tokenizer_text(nat.MK).encode()).hexdigest()        # the pin of a dictionary folder that carries the stand-in codec's markers (what `_dictionary` writes for them)


@pytest.fixture
def recs(native_standin):
    d, codec = native_standin
    return d, nat.records(codec, 8, "train")


def test_records_become_shards_that_read_back_as_the_records_and_the_release_reconciles(tmp_path, recs):
    d, rows = recs
    a = _write(tmp_path / "a.jsonl", rows[:5])
    b = _write(tmp_path / "b.jsonl.gz", rows[5:], gz=True)                           # a gzipped second file, read in order
    rel = _cut([a, b], tmp_path / "out", max_tokens=300)
    assert rel["records_in"] == 8 and rel["documents"] == 8 and rel["left_out"] == [] and len(rel["shards"]) > 1      # several shards: documents moved on
    got = list(ps.read_rows(tmp_path / "out", expect_dictionary_sha256=D, expect_encoder_sha256=E, expect_vocab_size=nat.VALID))
    assert [r["id"] for r in got] == [r["id"] for r in rows]                          # every document, in input order across shards
    for r, src in zip(got, rows):
        eos = rel["eos_id"]
        assert r["input_ids"] == src["input_ids"] + ([] if src["input_ids"][-1] == eos else [eos])
        assert r["loss_mask"][1:len(src["loss_mask"])] == src["loss_mask"][1:]         # the record's mask, bit 0 cleared
        assert r["role"] == "sft" and r["content_sha256"] == src["content_sha256"]
    assert rel["tokens"] == sum(s["token_count"] for s in rel["shards"]) and rel["trained_tokens"] == sum(s["trained_tokens"] for s in rel["shards"])
    assert rel["pins"] == {"dictionary_sha256": D, "encoder_sha256": E, "tokenizer_sha256": TOK} and rel["role"] == "sft"
    assert [i["file"] for i in rel["inputs"]] == ["a.jsonl", "b.jsonl.gz"] and all(len(i["sha256"]) == 64 for i in rel["inputs"])
    on_disk = json.loads((tmp_path / "out" / "release.manifest").read_text(encoding="utf-8"))
    assert on_disk == rel
    assert ps.list_shards(tmp_path / "out") == [s["shard_id"] for s in rel["shards"]]    # the release file is not read as a shard
    for s in rel["shards"]:
        assert s["manifest_sha256"] == ps.sha256_file(tmp_path / "out" / f"{s['shard_id']}.json")


def test_the_release_holds_ids_and_hashes_and_no_text(tmp_path, recs):
    d, rows = recs
    _cut([_write(tmp_path / "a.jsonl", rows)], tmp_path / "out")
    text = (tmp_path / "out" / "release.manifest").read_text(encoding="utf-8")
    assert "add 1 and 2" not in text and "weather" not in text and "input_ids" not in text


def test_the_command_line_does_the_same_and_takes_the_tokenizer_from_the_dictionary_folder(tmp_path, recs, capsys):
    d, rows = recs
    a = _write(tmp_path / "a.jsonl", rows)
    dic = _dictionary(tmp_path / "dic", rows[0]["provenance"]["codec"]["markers"])
    assert cut.main(["--records", str(a), "--out", str(tmp_path / "out"), "--dictionary-sha256", D, "--encoder-sha256", E, "--dictionary", str(dic)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["documents"] == 8 and summary["records_in"] == 8 and summary["shards"] == 1 and summary["left_out_by_reason"] == {}
    rel = json.loads((tmp_path / "out" / "release.manifest").read_text(encoding="utf-8"))
    assert rel["pins"]["tokenizer_sha256"] == ps.sha256_file(dic / "tokenizer_p1536.json")
    with pytest.raises(SystemExit):                                                    # exactly one of the two ways to name the tokenizer
        cut.main(["--records", str(a), "--out", str(tmp_path / "o2"), "--dictionary-sha256", D, "--encoder-sha256", E])
    with pytest.raises(SystemExit, match="tokenizer_p1536.json"):
        cut.main(["--records", str(a), "--out", str(tmp_path / "o3"), "--dictionary-sha256", D, "--encoder-sha256", E, "--dictionary", str(tmp_path)])


def test_a_bad_record_and_a_repeated_id_are_left_out_with_their_reasons_and_the_counts_reconcile(tmp_path, recs):
    d, rows = recs
    broken = copy.deepcopy(rows[1])
    broken["loss_mask"][-3] ^= 1                                                        # the mask no longer equals the turn bodies: validate_record refuses it
    twin = copy.deepcopy(rows[0])                                                       # the same id again, in the second file
    a = _write(tmp_path / "a.jsonl", [rows[0], broken, rows[2]])
    b = _write(tmp_path / "b.jsonl", [twin, rows[3]])
    rel = _cut([a, b], tmp_path / "out")
    assert rel["records_in"] == 5 and rel["documents"] == 3
    assert [(x["id"], x["reason"]) for x in rel["left_out"]] == [(rows[1]["id"], "invalid_record"), (rows[0]["id"], "duplicate_id")]
    assert rel["left_out_by_reason"] == {"duplicate_id": 1, "invalid_record": 1} and "detail" in rel["left_out"][0]
    assert [r["id"] for r in ps.read_rows(tmp_path / "out")] == [rows[0]["id"], rows[2]["id"], rows[3]["id"]]


def test_ids_are_unique_across_the_whole_release_not_only_inside_one_shard(tmp_path, recs):
    d, rows = recs
    twin = copy.deepcopy(rows[0])                                                       # the first document again, after the first shard is already written
    rel = _cut([_write(tmp_path / "a.jsonl", rows + [twin])], tmp_path / "out", max_tokens=300)
    assert len(rel["shards"]) > 1 and rel["documents"] == 8 and rel["records_in"] == 9
    assert rel["left_out"] == [{"id": rows[0]["id"], "reason": "duplicate_id"}]         # caught by the cutter (no shard key): the writer only sees one shard at a time
    ids = [r["id"] for r in ps.read_rows(tmp_path / "out")]
    assert len(ids) == len(set(ids)) == 8


def test_a_writer_that_loses_a_document_fails_the_count_check(tmp_path, recs, monkeypatch):
    d, rows = recs
    real = ps.write_shard

    def lossy(*a, **k):
        m = real(*a, **k)
        return dict(m, documents=m["documents"] - 1)                                     # reports one document fewer than it wrote
    monkeypatch.setattr(ps, "write_shard", lossy)
    with pytest.raises(SystemExit, match="counts do not reconcile"):
        _cut([_write(tmp_path / "a.jsonl", rows)], tmp_path / "out")


def test_a_valid_record_with_no_target_is_left_out_by_the_writer_and_listed_with_its_shard(tmp_path, native_standin):
    d, codec = native_standin
    rows = nat.records(codec, 4, "train")
    quiet = copy.deepcopy(rows[2])                                                      # a valid record whose turns are all untrained: the mask is all zero
    quiet["id"] = "train/quiet"
    for t in quiet["turns"]:
        t["train"] = False
    quiet.update(loss_mask=[0] * len(quiet["loss_mask"]), train_turns=[])
    quiet["content_sha256"] = nat.g10._native().content_hash(quiet)
    nat.g10._native().validate_record(quiet, expect_codec=nat.PINS)                       # it passes the record check, so only the writer can refuse it
    rel = _cut([_write(tmp_path / "a.jsonl", [rows[0], quiet, rows[1]])], tmp_path / "out")
    assert rel["documents"] == 2 and rel["records_in"] == 3
    assert rel["left_out"] == [{"id": "train/quiet", "reason": "zero_targets", "shard": "post-000000"}]          # the writer's reason, with the shard it saw it in


def test_records_from_another_dictionary_or_encoder_or_vocabulary_stop_the_run(tmp_path, recs):
    d, rows = recs
    a = _write(tmp_path / "a.jsonl", rows)
    with pytest.raises(SystemExit, match="another dictionary or encoder"):
        _cut([a], tmp_path / "o1", dictionary_sha256="1" * 64)
    with pytest.raises(SystemExit, match="another dictionary or encoder"):
        _cut([a], tmp_path / "o2", encoder_sha256="2" * 64)
    other = copy.deepcopy(rows[1])
    other["provenance"]["codec"]["vocab_size"] += 1
    with pytest.raises(SystemExit, match="vocabulary size or the markers differ"):
        _cut([_write(tmp_path / "b.jsonl", [rows[0], other])], tmp_path / "o3")
    nomarker = copy.deepcopy(rows)
    del nomarker[0]["provenance"]["codec"]["markers"]["<|think|>"]
    with pytest.raises(SystemExit, match=r"no id for \['<\|think\|>'\]"):
        _cut([_write(tmp_path / "c.jsonl", nomarker)], tmp_path / "o4")


def test_input_and_argument_refusals(tmp_path, recs):
    d, rows = recs
    a = _write(tmp_path / "a.jsonl", rows)
    out = tmp_path / "out"
    _cut([a], out)
    with pytest.raises(SystemExit, match="nothing is overwritten"):
        _cut([a], out)                                                                   # a second run into the same folder
    cases = [({"role": "dpo_chosen"}, "only the `sft` role"), ({"max_tokens": 0}, "positive integer"), ({"name": "a/b"}, "plain file name"),
             ({"tokenizer_sha256": "xyz"}, "tokenizer_sha256 must be"), ({"dictionary_sha256": "D" * 64}, "dictionary_sha256 must be")]
    for i, (over, msg) in enumerate(cases):
        with pytest.raises(SystemExit, match=msg):
            _cut([a], tmp_path / f"x{i}", **over)
    with pytest.raises(SystemExit, match="no such file"):
        _cut([tmp_path / "missing.jsonl"], tmp_path / "y1")
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps(rows[0]) + "\nnot json\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="bad.jsonl line 2: not JSON"):
        _cut([bad], tmp_path / "y2")
    arr = tmp_path / "arr.jsonl"
    arr.write_text("[1, 2]\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="must be a JSON object"):
        _cut([arr], tmp_path / "y3")
    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="held no records"):
        _cut([empty], tmp_path / "y4")
    with pytest.raises(SystemExit, match="no --records"):
        _cut([], tmp_path / "y5")


def test_the_cut_folder_trains_through_the_shard_route_of_sft_g5(tmp_path, native_standin, monkeypatch):
    d, codec = native_standin
    nat.write(d / "eval.jsonl", sh.eval_records(codec, 3))
    cut_rows = nat.records(codec, 8, "train")
    _cut([_write(tmp_path / "t.jsonl", cut_rows)], d / "train_shards", max_tokens=400)
    sh.cut(d / "eval_shards", sh.eval_records(codec, 3))
    report = sh._run_shards(d, "from-cli", "full", steps=2)
    assert report["route"] == "native-shards" and report["train_rows"] == 8


def test_a_run_that_stops_leaves_no_partial_release_and_a_rerun_works(tmp_path, recs):
    d, rows = recs
    other = copy.deepcopy(rows[6])
    other["provenance"]["codec"]["vocab_size"] += 1                                      # the second shard's records come from another vocabulary
    a = _write(tmp_path / "a.jsonl", rows[:6] + [other])
    out = tmp_path / "out"
    with pytest.raises(SystemExit, match="vocabulary size or the markers differ"):
        _cut([a], out, max_tokens=150)                                                    # small shards: the first is complete before the stop
    assert not out.exists() and not (tmp_path / "out.tmp").exists()                       # nothing the shard route could pick up, and no debris
    good = _write(tmp_path / "good.jsonl", rows)
    rel = _cut([good], out, max_tokens=150)
    assert len(rel["shards"]) > 1 and (out / "release.manifest").is_file() and not (tmp_path / "out.tmp").exists()
    assert len(ps.list_shards(out)) == len(rel["shards"])


def test_the_out_folder_may_be_absent_or_empty_and_anything_else_is_refused_untouched(tmp_path, recs):
    d, rows = recs
    a = _write(tmp_path / "a.jsonl", rows)
    empty = tmp_path / "empty"
    empty.mkdir()
    _cut([a], empty)                                                                     # an empty folder that was asked for is filled
    assert (empty / "release.manifest").is_file() and not (tmp_path / "empty.tmp").exists()
    held = tmp_path / "held"
    held.mkdir()
    (held / "notes.txt").write_text("mine", encoding="utf-8")
    with pytest.raises(SystemExit, match="not an empty folder"):
        _cut([a], held)
    assert [f.name for f in held.iterdir()] == ["notes.txt"] and not (tmp_path / "held.tmp").exists()
    afile = tmp_path / "afile"
    afile.write_text("x", encoding="utf-8")
    with pytest.raises(SystemExit, match="not an empty folder"):
        _cut([a], afile)
    assert afile.read_text(encoding="utf-8") == "x"


def test_a_stopped_runs_own_staging_files_are_cleared_but_other_files_are_never_deleted(tmp_path, recs):
    d, rows = recs
    a = _write(tmp_path / "a.jsonl", rows)
    stale = tmp_path / "out.tmp"
    stale.mkdir()
    (stale / "post-000000.bin").write_bytes(b"half")
    (stale / "release.manifest.tmp").write_text("{", encoding="utf-8")
    rel = _cut([a], tmp_path / "out")                                                    # what an earlier kill left is our own: cleared
    assert rel["documents"] == 8 and not stale.exists()
    foreign = tmp_path / "o2.tmp"
    foreign.mkdir()
    (foreign / "thesis.docx").write_text("keep", encoding="utf-8")
    with pytest.raises(SystemExit, match="more than a stopped cut"):
        _cut([a], tmp_path / "o2")
    assert (foreign / "thesis.docx").read_text(encoding="utf-8") == "keep" and not (tmp_path / "o2").exists()
    sub = tmp_path / "o3.tmp"
    (sub / "post-000000").mkdir(parents=True)                                            # a folder, even one with our prefix, is not our file
    with pytest.raises(SystemExit, match="more than a stopped cut"):
        _cut([a], tmp_path / "o3")
    assert (sub / "post-000000").is_dir()


def test_marker_ids_must_be_nine_different_ids_inside_the_vocabulary(tmp_path, recs):
    d, rows = recs
    same = copy.deepcopy(rows)
    for r in same:
        m = r["provenance"]["codec"]["markers"]
        m["<|think|>"] = m["<|im_start|>"]                                               # consistent in every record, but one id for two markers
    with pytest.raises(SystemExit, match="one id to more than one of the nine markers"):
        _cut([_write(tmp_path / "a.jsonl", same)], tmp_path / "o1")
    wide = copy.deepcopy(rows)
    for r in wide:
        r["provenance"]["codec"]["markers"]["<|think|>"] = r["provenance"]["codec"]["vocab_size"]
    with pytest.raises(SystemExit, match="outside the vocabulary"):
        _cut([_write(tmp_path / "b.jsonl", wide)], tmp_path / "o2")
    assert not (tmp_path / "o1").exists() and not (tmp_path / "o2").exists()


def test_the_dictionarys_own_marker_ids_are_compared_with_the_records(tmp_path, recs):
    d, rows = recs
    a = _write(tmp_path / "a.jsonl", rows)
    markers = rows[0]["provenance"]["codec"]["markers"]
    rel = _cut([a], tmp_path / "ok", dictionary_dir=_dictionary(tmp_path / "d_ok", markers))
    assert rel["documents"] == 8
    with pytest.raises(SystemExit, match=r"differ from the dictionary's tokenizer_p1536.json"):
        _cut([a], tmp_path / "o1", dictionary_dir=(d1 := _dictionary(tmp_path / "d1", markers, shift="<|think|>")), tokenizer_sha256=tokenizer_pin(d1))
    with pytest.raises(SystemExit, match=r"no id for \['<\|/think\|>'\]"):
        _cut([a], tmp_path / "o2", dictionary_dir=(d2 := _dictionary(tmp_path / "d2", markers, drop=("<|/think|>",))), tokenizer_sha256=tokenizer_pin(d2))
    with pytest.raises(SystemExit, match="no such file"):
        _cut([a], tmp_path / "o3", dictionary_dir=tmp_path / "nowhere")
    (tmp_path / "d4").mkdir()
    (tmp_path / "d4" / "tokenizer_p1536.json").write_text("[1]", encoding="utf-8")
    with pytest.raises(SystemExit, match="cannot read its added tokens"):
        _cut([a], tmp_path / "o4", dictionary_dir=tmp_path / "d4", tokenizer_sha256=tokenizer_pin(tmp_path / "d4"))
    assert not any((tmp_path / f"o{i}").exists() for i in (1, 2, 3, 4))


def test_a_dictionary_folder_that_is_not_the_pinned_tokenizer_gives_no_marker_ids(tmp_path, recs):
    """Data A's re-review of #2333 (caa5af9d), finding 1: the folder's tokenizer was trusted without hashing it, so a substituted tokenizer with swapped marker ids passed under the
    original pin. The plan's tokenizer_sha256 is the sha256 of the folder's tokenizer_p1536.json."""
    d, rows = recs
    a = _write(tmp_path / "a.jsonl", rows)
    markers = rows[0]["provenance"]["codec"]["markers"]
    swapped = dict(markers)
    swapped["<|im_start|>"], swapped["<|im_end|>"] = markers["<|im_end|>"], markers["<|im_start|>"]
    for name, folder in (("swapped", _dictionary(tmp_path / "d_swapped", swapped)), ("same ids, other bytes", tmp_path / "d_bytes")):
        if not folder.exists():
            folder.mkdir()
            (folder / "tokenizer_p1536.json").write_text(json.dumps(json.loads(_tokenizer_text(markers)), indent=1), encoding="utf-8")
        with pytest.raises(SystemExit, match="not the pinned tokenizer_sha256"):
            _cut([a], tmp_path / f"o-{name[:4]}", dictionary_dir=folder)                # the default pin (TOK) is the sha256 of the stand-in's own tokenizer file
        assert not (tmp_path / f"o-{name[:4]}").exists()
    good = _dictionary(tmp_path / "d_good", markers)
    assert tokenizer_pin(good) == TOK
    assert _cut([a], tmp_path / "ok", dictionary_dir=good)["documents"] == 8                # control: the pinned file


@pytest.mark.parametrize("bad", ["Infinity", "-Infinity", "NaN", "1e999", "true", "1.5", '"7"', "null", "-1"])
def test_a_marker_id_that_is_not_a_whole_number_is_a_refusal_never_an_overflow(tmp_path, bad):
    folder = tmp_path / "d"
    folder.mkdir()
    (folder / "tokenizer_p1536.json").write_text('{"added_tokens": [{"id": %s, "content": "<|im_end|>"}]}' % bad, encoding="utf-8")
    with pytest.raises(cut.CutError, match="cannot read its added tokens"):
        cut._dictionary_marker_ids(folder, tokenizer_sha256=tokenizer_pin(folder))


def test_a_dictionary_folder_with_its_manifest_must_verify_as_the_pinned_dictionary(tmp_path, recs, monkeypatch):
    """With a MANIFEST.json the folder is checked as the pinned dictionary (manifest digest, expect_sha, every payload file); without one the tokenizer file's hash is the pin."""
    import native_codec
    d, rows = recs
    markers = rows[0]["provenance"]["codec"]["markers"]
    folder = _dictionary(tmp_path / "d", markers)
    calls = []
    monkeypatch.setattr(native_codec, "verify_dictionary", lambda dd, expect_sha=None: calls.append((str(dd), expect_sha)))
    assert cut._dictionary_marker_ids(folder, tokenizer_sha256=TOK, dictionary_sha256="d" * 64)
    assert calls == []                                                                          # no MANIFEST.json: only the tokenizer file is bound
    (folder / "MANIFEST.json").write_text("{}", encoding="utf-8")
    assert cut._dictionary_marker_ids(folder, tokenizer_sha256=TOK, dictionary_sha256="d" * 64)
    assert calls == [(str(folder), "d" * 64)]

    def refuse(dd, expect_sha=None):
        raise RuntimeError("payload file differs from MANIFEST.json")
    monkeypatch.setattr(native_codec, "verify_dictionary", refuse)
    with pytest.raises(cut.CutError, match="does not verify as the pinned dictionary"):
        cut._dictionary_marker_ids(folder, tokenizer_sha256=TOK, dictionary_sha256="d" * 64)


def test_a_buffer_in_which_every_document_is_refused_is_listed_and_the_run_goes_on(tmp_path, native_standin):
    d, codec = native_standin
    rows = nat.records(codec, 6, "train")
    quiet = []
    for i in range(3):
        q = copy.deepcopy(rows[i])
        q["id"] = f"train/quiet{i}"
        for t in q["turns"]:
            t["train"] = False
        q.update(loss_mask=[0] * len(q["loss_mask"]), train_turns=[])
        q["content_sha256"] = nat.g10._native().content_hash(q)
        quiet.append(q)
    room = max(len(r["input_ids"]) + 1 for r in rows[3:]) + 1                            # every real document fits a shard; the quiet ones fill a buffer first
    assert sum(len(q["input_ids"]) + 1 for q in quiet) >= room
    rel = _cut([_write(tmp_path / "a.jsonl", quiet + rows[3:])], tmp_path / "out", max_tokens=room)
    refused = [e for e in rel["left_out"] if e["reason"] == "zero_targets"]
    assert sorted(e["id"] for e in refused) == ["train/quiet0", "train/quiet1", "train/quiet2"]          # all three listed, none silently dropped
    assert rel["documents"] == 3 and rel["records_in"] == 6 and rel["documents"] + len(rel["left_out"]) == rel["records_in"]
    assert len(ps.list_shards(tmp_path / "out")) == len(rel["shards"])


def test_the_command_line_passes_the_dictionary_folder_to_the_marker_check(tmp_path, recs):
    d, rows = recs
    a = _write(tmp_path / "a.jsonl", rows)
    dic = _dictionary(tmp_path / "dic", rows[0]["provenance"]["codec"]["markers"], shift="<|im_end|>")
    with pytest.raises(SystemExit, match=r"differ from the dictionary's tokenizer_p1536.json"):
        cut.main(["--records", str(a), "--out", str(tmp_path / "out"), "--dictionary-sha256", D, "--encoder-sha256", E, "--dictionary", str(dic)])
    assert not (tmp_path / "out").exists() and not (tmp_path / "out.tmp").exists()
