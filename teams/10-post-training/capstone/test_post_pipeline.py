"""`sft/post_pipeline.py`: the post-training data chain (convert and tokenise per set, then cut shards) as one resumable command.

The converter stage is replaced by a fake runner that writes what `sft_v1_records.py full` writes (a full record and gzipped parts) from the
tiny stand-in codec of test_sft_g5_native.py; everything else (record checks, reuse, the cut, the manifest) is the real code. Skipped without
Team 5's harness and pyarrow, like the other native tests."""
from __future__ import annotations

import gzip
import hashlib
import json
import subprocess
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
    from test_sft_g5_native import native_standin  # noqa: F401  (fixture)
    from test_sft_g5_resume import deterministic, standin  # noqa: F401  (fixtures)
except ImportError as exc:       # Team 5's harness is not in this checkout
    pytest.skip(f"Team 5 harness not available: {exc}", allow_module_level=True)
import post_pipeline as pp  # noqa: E402
import post_shard as ps  # noqa: E402

D, E = nat.PINS["dictionary_sha256"], nat.PINS["encoder_sha256"]
NINE = ("<|im_start|>", "<|im_end|>", "<|think|>", "<|/think|>", "<|tool_call|>", "<|/tool_call|>", "<|tool_result|>", "<|/tool_result|>", "<|endoftext|>")


def _tokenizer_text(markers) -> str:
    return json.dumps({"added_tokens": [{"id": markers[m], "content": m, "special": True} for m in NINE]})


TOK = hashlib.sha256(_tokenizer_text(nat.MK).encode()).hexdigest()           # the plan's tokenizer_sha256: the sha256 of the dictionary folder's tokenizer_p1536.json (what `_dictionary` writes)
LICENCE = {"set": "any", "decision": "TSAI reserves", "generator_model": "human", "licence": "CC-BY-4.0", "source": "hub/org-data"}


@pytest.fixture(autouse=True)
def _licence_table(monkeypatch):
    """The licence table the pipeline reads on a reuse: every fake set is `TSAI reserves` with the fields the fake converter writes."""
    monkeypatch.setattr(pp, "current_licence", lambda set_id: dict(LICENCE, set=set_id))


def _dictionary(folder, codec):
    """A dictionary folder whose tokenizer_p1536.json carries the stand-in codec's markers as added tokens, as the final dictionary's does."""
    folder.mkdir(exist_ok=True)
    (folder / "tokenizer_p1536.json").write_text(_tokenizer_text(codec.provenance["markers"]), encoding="utf-8")
    return folder


class FakeConverter:
    """Stands in for `sft_v1_records.py full`: writes the record and the gzipped parts for the set named in the command."""

    def __init__(self, codec, rows_per_set=6, parts=2):
        self.codec, self.n, self.parts, self.calls, self.fail = codec, rows_per_set, parts, [], set()
        self.record_over = {}

    def __call__(self, cmd, **kwargs):
        arg = lambda flag: cmd[cmd.index(flag) + 1]            # noqa: E731
        set_id, out_dir, rec_dir = arg("--set"), Path(arg("--out-dir")) / arg("--set"), Path(arg("--record-dir"))
        self.calls.append(set_id)
        if set_id in self.fail:
            return subprocess.CompletedProcess(cmd, 2, "", "convert.py failed (2): the Hub said no")
        rows = nat.records(self.codec, self.n, set_id)           # ids "<set>/<i>": unique across sets
        for r in rows:
            r.pop("split", None)                                    # the helper labels a row with its argument; a converter's native record has no split of its own
            r["set"] = set_id                                        # the real converter writes the set id of the run into every record
        out_dir.mkdir(parents=True, exist_ok=True)
        rec_dir.mkdir(parents=True, exist_ok=True)
        parts, per = [], -(-len(rows) // self.parts)
        for k in range(self.parts):
            chunk = rows[k * per:(k + 1) * per]
            gz = out_dir / f"{set_id}.part{k:03d}.jsonl.gz"
            with open(gz, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as h:          # mtime 0: the same rows give the same bytes
                h.write("".join(json.dumps(r) + "\n" for r in chunk).encode("utf-8"))
            parts.append({"name": gz.name, "gz_bytes": gz.stat().st_size, "gz_sha256": ps.sha256_file(gz)})
        rec = {"set": set_id, "route": "native", "dictionary_sha256": arg("--expect-dictionary-sha"), "encoder_sha256": arg("--expect-encoder-sha"),
               "tokenizer_sha256": TOK, "checks": {"checks_ok": True}, "deterministic_rerun": True, "rows_out": len(rows), "parts": parts,
               **{k: LICENCE[k] for k in pp.LICENCE_KEYS}}
        rec.update(self.record_over.get(set_id, {}))
        (rec_dir / f"{set_id}.full.record.json").write_text(json.dumps(rec), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, "{}", "")


@pytest.fixture
def conv(native_standin):
    d, codec = native_standin
    return FakeConverter(codec)


def _args(tmp_path, sets="set-a,set-b", **over):
    dic = tmp_path / "dic"
    dic.mkdir(exist_ok=True)
    kw = dict(sets=sets, work=str(tmp_path / "w"), dictionary_dir=str(dic), encoder=str(tmp_path / "enc"), expect_dictionary_sha=D, expect_encoder_sha=E,
              revisions_json=None, local_root=None, max_rows=None, budget_gb=None, global_budget_gb=None, max_tokens=400, name="post", adopt_records=False)
    kw.update(over)
    return type("A", (), kw)()


def _run(tmp_path, conv, monkeypatch, **over):
    monkeypatch.setattr(pp.subprocess, "run", conv)
    a = _args(tmp_path, **over)
    _dictionary(Path(a.dictionary_dir), conv.codec)
    code = pp.run(a)
    return code, json.loads((Path(a.work) / pp.MANIFEST_FILE).read_text(encoding="utf-8"))


def test_the_chain_converts_every_set_and_cuts_one_release_that_reads_back_and_reconciles(tmp_path, conv, monkeypatch):
    code, man = _run(tmp_path, conv, monkeypatch)
    assert code == 0 and man["result"] == "cut" and conv.calls == ["set-a", "set-b"]
    assert [e["status"] for e in man["sets"]] == ["converted", "converted"] and all(e["converted_because"] == ["no record"] for e in man["sets"])
    rel = man["release"]
    assert rel["records_in"] == 12 == rel["documents"] and rel["left_out_by_reason"] == {} and rel["shards"] > 1 and not rel["reused"]
    folder = Path(rel["folder"])
    assert rel["release_manifest_sha256"] == ps.sha256_file(folder / "release.manifest")
    ids = [r["id"] for r in ps.read_rows(folder, expect_dictionary_sha256=D, expect_encoder_sha256=E, expect_vocab_size=nat.VALID)]
    assert ids == [f"{s}/{i}" for s in ("set-a", "set-b") for i in range(6)]            # the canonical order: by set id, each set in source order
    assert not (folder.parent / "post.tmp").exists()


def test_a_rerun_converts_nothing_and_keeps_the_shards(tmp_path, conv, monkeypatch):
    _run(tmp_path, conv, monkeypatch)
    before = ps.sha256_file(tmp_path / "w" / "shards" / "post" / "release.manifest")
    conv.calls.clear()
    code, man = _run(tmp_path, conv, monkeypatch)
    assert code == 0 and conv.calls == [] and [e["status"] for e in man["sets"]] == ["reused", "reused"] and man["release"]["reused"] is True
    assert man["release"]["release_manifest_sha256"] == before


@pytest.mark.parametrize("over, why", [
    ({"dictionary_sha256": "9" * 64}, "another dictionary"),
    ({"encoder_sha256": "9" * 64}, "another encoder"),
    ({"checks": {"checks_ok": False}}, "the row checks did not pass"),
    ({"deterministic_rerun": False}, "the rerun was not deterministic"),
    ({"route": "legacy"}, "route is 'legacy', not native"),
    ({"rows_out": 0}, "no rows_out"),
    ({"set": "other"}, "the record is for 'other'"),
])
def test_a_record_that_is_not_for_these_pins_or_did_not_pass_fails_its_check_and_nothing_is_cut(tmp_path, conv, monkeypatch, over, why):
    conv.record_over["set-a"] = over                       # the converter writes this bad record, so the check after it must refuse it
    code, man = _run(tmp_path, conv, monkeypatch, sets="set-a")
    assert conv.calls == ["set-a"] and code == 1
    entry = man["sets"][0]
    assert entry["status"] == "failed" and entry["failed_at"] == "record_check" and why in entry["detail"]
    assert man["release"] is None and man["result"] == "not cut: 1 set(s) failed: set-a"


def test_a_part_that_changed_after_the_record_was_written_is_not_trusted(tmp_path, conv, monkeypatch):
    _run(tmp_path, conv, monkeypatch)
    part = tmp_path / "w" / "converted" / "set-b" / "set-b.part001.jsonl.gz"
    part.write_bytes(part.read_bytes() + b"x")
    conv.calls.clear()
    code, man = _run(tmp_path, conv, monkeypatch, name="post2")
    assert conv.calls == ["set-b"]                                                    # only the set with the changed part is converted again
    assert [e["status"] for e in man["sets"]] == ["reused", "converted"] and "set-b.part001.jsonl.gz differs from the record" in man["sets"][1]["converted_because"]
    assert code == 0


def test_a_failed_set_is_named_nothing_is_cut_and_the_other_set_is_kept(tmp_path, conv, monkeypatch):
    conv.fail = {"set-b"}
    code, man = _run(tmp_path, conv, monkeypatch)
    assert code == 1 and man["result"] == "not cut: 1 set(s) failed: set-b" and man["release"] is None
    assert man["sets"][1]["status"] == "failed" and man["sets"][1]["failed_at"] == "convert" and "the Hub said no" in man["sets"][1]["detail"]
    assert man["sets"][0]["status"] == "converted" and not (tmp_path / "w" / "shards").exists()
    conv.fail, conv.calls = set(), []
    code, man = _run(tmp_path, conv, monkeypatch)                                      # fixed: only the failed set runs again
    assert code == 0 and conv.calls == ["set-b"] and [e["status"] for e in man["sets"]] == ["reused", "converted"]


def test_a_record_whose_rows_out_disagrees_with_its_parts_stops_the_cut(tmp_path, conv, monkeypatch):
    conv.record_over["set-a"] = {"rows_out": 7}
    code, man = _run(tmp_path, conv, monkeypatch)
    assert code == 1 and man["release"] is None and "the cut read 12 records but the sets' records say 13" in man["result"]


def test_a_shard_folder_with_other_contents_stops_the_run_and_is_not_touched(tmp_path, conv, monkeypatch):
    _run(tmp_path, conv, monkeypatch)
    folder = tmp_path / "w" / "shards" / "post"
    before = sorted((p.name, ps.sha256_file(p)) for p in folder.iterdir())
    code, man = _run(tmp_path, conv, monkeypatch, max_tokens=500)                     # the same name, another cut size
    assert code == 1 and "does not hold exactly these inputs under these pins" in man["result"] and "nothing was deleted" in man["result"]
    assert sorted((p.name, ps.sha256_file(p)) for p in folder.iterdir()) == before


def test_sets_with_different_tokenizers_are_refused(tmp_path, conv, monkeypatch):
    conv.record_over["set-b"] = {"tokenizer_sha256": "cd" * 32}
    code, man = _run(tmp_path, conv, monkeypatch)
    assert code == 1 and "2 different tokenizer_sha256 values" in man["result"]


@pytest.mark.parametrize("sets", ["", ",", "a,a", "../x", "a b"])
def test_bad_set_lists_are_refused(sets):
    with pytest.raises(SystemExit):
        pp.parse_sets(sets)


def test_bad_pins_and_names_are_refused_before_any_work(tmp_path, conv, monkeypatch):
    monkeypatch.setattr(pp.subprocess, "run", conv)
    for over in ({"expect_dictionary_sha": "xyz"}, {"expect_encoder_sha": "A" * 64}, {"max_tokens": 0}, {"name": "../p"}):
        with pytest.raises(SystemExit):
            pp.run(_args(tmp_path, **over))
    assert conv.calls == [] and not (tmp_path / "w" / "converted").exists()


def test_the_command_passes_the_pins_and_options_to_the_converter(tmp_path):
    a = _args(tmp_path, revisions_json="hf.json", local_root="/stage", max_rows=50, budget_gb=3.0, global_budget_gb=9.0)
    cmd = pp.convert_command("set-a", a, Path(a.work))
    assert cmd[2] == "full"
    pairs = dict(zip(cmd[3::2], cmd[4::2]))
    assert pairs["--set"] == "set-a"
    assert pairs["--expect-dictionary-sha"] == D and pairs["--expect-encoder-sha"] == E and pairs["--revisions-json"] == "hf.json"
    assert pairs["--local-root"] == "/stage" and pairs["--max-rows"] == "50" and pairs["--budget-gb"] == "3.0" and pairs["--global-budget-gb"] == "9.0"
    assert pairs["--out-dir"] == str(Path(a.work) / "converted") and pairs["--record-dir"] == str(Path(a.work) / "records")


def test_the_manifest_holds_ids_counts_and_hashes_and_no_text(tmp_path, conv, monkeypatch):
    _run(tmp_path, conv, monkeypatch)
    text = (tmp_path / "w" / pp.MANIFEST_FILE).read_text(encoding="utf-8")
    assert "add 1 and 2" not in text and "weather" not in text and "input_ids" not in text


def test_every_flag_the_pipeline_passes_is_one_the_real_converter_accepts(tmp_path):
    help_text = subprocess.run([sys.executable, str(HERE.parent / "sft" / "sft_v1_records.py"), "full", "--help"], capture_output=True, text=True).stdout
    a = _args(tmp_path, revisions_json="hf.json", local_root="/stage", max_rows=50, budget_gb=3.0, global_budget_gb=9.0)
    flags = [x for x in pp.convert_command("set-a", a, Path("/w")) if x.startswith("--")]
    assert len(flags) == 12 and [f for f in flags if f not in help_text] == []


def test_an_interrupted_cut_leaves_no_final_folder_and_the_next_run_cuts_cleanly(tmp_path, conv, monkeypatch):
    real = pp.cut.cut_records

    def dies_halfway(files, out, **kw):
        stage = Path(str(out) + ".tmp")
        stage.mkdir(parents=True)
        (stage / "post-000000.json").write_text("{}", encoding="utf-8")              # a half-written shard in the staging folder, as a kill leaves it
        raise pp.cut.CutError("the disk is full")

    monkeypatch.setattr(pp.cut, "cut_records", dies_halfway)
    code, man = _run(tmp_path, conv, monkeypatch)
    assert code == 1 and man["result"] == "not cut: the disk is full" and not (tmp_path / "w" / "shards" / "post").exists()
    assert (tmp_path / "w" / "shards" / "post.tmp" / "post-000000.json").is_file()
    monkeypatch.setattr(pp.cut, "cut_records", real)
    conv.calls.clear()
    code, man = _run(tmp_path, conv, monkeypatch)                                     # the stale staging folder is ours: it is cleared and the cut succeeds
    assert code == 0 and conv.calls == [] and man["release"]["documents"] == 12 and (tmp_path / "w" / "shards" / "post" / "release.manifest").is_file()
    assert not (tmp_path / "w" / "shards" / "post.tmp").exists()


def test_a_shard_folder_cut_from_other_inputs_or_under_other_pins_is_not_reused(tmp_path, conv, monkeypatch):
    _run(tmp_path, conv, monkeypatch)
    folder = tmp_path / "w" / "shards" / "post"
    before = sorted((p.name, ps.sha256_file(p)) for p in folder.iterdir())
    # other inputs: a part changed, the set is converted again with 7 rows, and the old folder no longer matches
    (tmp_path / "w" / "converted" / "set-b" / "set-b.part000.jsonl.gz").write_bytes(b"x")
    conv.n = 7
    code, man = _run(tmp_path, conv, monkeypatch)
    assert code == 1 and "does not hold exactly these inputs under these pins" in man["result"]
    # other pins: the same inputs again, but another dictionary digest is expected; the old folder was cut under D
    conv.n = 6
    other = "9" * 64
    code, man = _run(tmp_path, conv, monkeypatch, expect_dictionary_sha=other)
    assert code == 1 and "does not hold exactly these inputs under these pins" in man["result"]
    assert sorted((p.name, ps.sha256_file(p)) for p in folder.iterdir()) == before


def test_a_test_run_record_made_with_max_rows_is_never_reused_by_a_full_run(tmp_path, conv, monkeypatch):
    code, man = _run(tmp_path, conv, monkeypatch, max_rows=3)
    assert code == 0 and man["max_rows"] == 3
    conv.calls.clear()
    code, man = _run(tmp_path, conv, monkeypatch)                                     # no --max-rows now: both sets must be converted again
    assert conv.calls == ["set-a", "set-b"] and man["max_rows"] is None
    assert all(e["converted_because"] == ["made with max_rows=3, now None"] for e in man["sets"])
    conv.calls.clear()
    _run(tmp_path, conv, monkeypatch, max_rows=3)                                     # and the other way round
    assert conv.calls == ["set-a", "set-b"]


def test_a_record_made_by_hand_has_no_note_so_its_limit_is_unknown_and_it_is_reused_only_when_adopted(tmp_path, conv, monkeypatch):
    _run(tmp_path, conv, monkeypatch)
    for note in (tmp_path / "w" / "records").glob("*.pipeline.json"):
        note.unlink()
    conv.calls.clear()
    code, man = _run(tmp_path, conv, monkeypatch, adopt_records=True)                 # the user says these were full conversions
    assert code == 0 and conv.calls == [] and [e["status"] for e in man["sets"]] == ["reused", "reused"]
    for note in (tmp_path / "w" / "records").glob("*.pipeline.json"):
        note.unlink()
    code, man = _run(tmp_path, conv, monkeypatch)                                     # by default a record with no note is converted again
    assert conv.calls == ["set-a", "set-b"] and all("no pipeline note" in e["converted_because"][0] for e in man["sets"])


def test_adopting_records_does_not_adopt_a_test_run_that_has_a_note(tmp_path, conv, monkeypatch):
    _run(tmp_path, conv, monkeypatch, max_rows=3)
    conv.calls.clear()
    _run(tmp_path, conv, monkeypatch, adopt_records=True)                             # the note says max_rows=3: --adopt-records is for records without a note
    assert conv.calls == ["set-a", "set-b"]


def test_a_stored_record_is_not_reused_when_the_licence_table_no_longer_agrees(tmp_path, conv, monkeypatch):
    _run(tmp_path, conv, monkeypatch)
    cases = [(lambda sid: dict(LICENCE, set=sid, decision="excluded"), "the licence table now says decision 'excluded'"),
             (lambda sid: dict(LICENCE, set=sid, generator_model="gpt-x"), "the record's generator_model differs from the licence table now"),
             (lambda sid: dict(LICENCE, set=sid, licence="GPL-3.0"), "the record's licence differs from the licence table now"),
             (lambda sid: dict(LICENCE, set=sid, source="hub/other"), "the record's source differs from the licence table now")]
    for row, why in cases:
        monkeypatch.setattr(pp, "current_licence", row)
        conv.calls.clear()
        code, man = _run(tmp_path, conv, monkeypatch)                                 # the fake converter writes the old fields again, so the set fails
        assert code == 1 and conv.calls == ["set-a", "set-b"] and why in man["sets"][0]["converted_because"], (why, man["sets"][0])
        assert man["sets"][0]["status"] == "failed" and man["result"].startswith("not cut")
    def gone(set_id):
        raise KeyError(set_id)
    monkeypatch.setattr(pp, "current_licence", gone)
    code, man = _run(tmp_path, conv, monkeypatch)
    assert code == 1 and man["sets"][0]["converted_because"] == ["the set is not in the Stage 1 licence table now"]
    assert str(tmp_path) not in json.dumps(man)                                       # the reason names no folder of this machine


def test_the_real_licence_reader_is_used_when_it_is_not_replaced(monkeypatch):
    monkeypatch.undo()                                                                 # the autouse stand-in is removed: this reads licences/licence_table.md
    ok = pp.current_licence("sft-dolly-15k")                                           # `allowed` in the Stage 1 table of this repo
    assert pp.licence_problems({k: ok[k] for k in pp.LICENCE_KEYS}, "sft-dolly-15k") == []
    changed = {k: ok[k] for k in pp.LICENCE_KEYS} | {"licence": "something else"}
    assert pp.licence_problems(changed, "sft-dolly-15k") == ["the record's licence differs from the licence table now"]
    out = pp.current_licence("sft-code-nemotron-cp-v2")                                # `excluded`: the converter refuses it, so a reuse must too
    assert pp.licence_problems({k: out[k] for k in pp.LICENCE_KEYS}, "sft-code-nemotron-cp-v2") == ["the licence table now says decision 'excluded'"]
    assert pp.licence_problems({}, "sft-not-in-the-table") == ["the set is not in the Stage 1 licence table now"]
    with pytest.raises(KeyError):
        pp.current_licence("sft-not-in-the-table")


def test_a_record_changed_after_the_pipeline_wrote_it_is_not_trusted(tmp_path, conv, monkeypatch):
    _run(tmp_path, conv, monkeypatch)
    rec = tmp_path / "w" / "records" / "set-a.full.record.json"
    rec.write_text(rec.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    conv.calls.clear()
    code, man = _run(tmp_path, conv, monkeypatch)
    assert conv.calls == ["set-a"] and man["sets"][0]["converted_because"] == ["the record changed after this pipeline wrote it"]


def test_the_cut_checks_the_markers_against_the_dictionary_folder_and_leaves_no_folder(tmp_path, conv, monkeypatch):
    monkeypatch.setattr(pp.subprocess, "run", conv)
    a = _args(tmp_path)
    tok = _dictionary(Path(a.dictionary_dir), conv.codec) / "tokenizer_p1536.json"
    doc = json.loads(tok.read_text(encoding="utf-8"))
    for t in doc["added_tokens"]:
        if t["content"] == "<|think|>":
            t["id"] += 1                                                               # the dictionary says another id than the records carry
    tok.write_text(json.dumps(doc), encoding="utf-8")
    for set_id in ("set-a", "set-b"):                                                  # the plan pins this changed file, so only the markers differ from the records'
        conv.record_over.setdefault(set_id, {})["tokenizer_sha256"] = hashlib.sha256(tok.read_bytes()).hexdigest()
    assert pp.run(a) == 1
    man = json.loads((Path(a.work) / pp.MANIFEST_FILE).read_text(encoding="utf-8"))
    assert "differ from the dictionary's tokenizer_p1536.json" in man["result"] and man["result"].startswith("not cut")
    assert not (tmp_path / "w" / "shards" / "post").exists() and not (tmp_path / "w" / "shards" / "post.tmp").exists()
