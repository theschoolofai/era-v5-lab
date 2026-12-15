"""heldout_leak_check.py on dictionary shards (#2009): a held-out document in one must be found, or the shard refused.

The train shards are written by Data A's shard writer in dictionary mode, with the stand-in dictionary, encoder and plain
byte table of its own tests (the real ones are not in the repo). The trainer's guard is mixture_source.check_leak_summary.

  python -m pytest teams/05-architecture/lab5/heldout_guard/test_heldout_leak_check_dictionary.py
"""
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

import pytest

pytest.importorskip("pyarrow")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "01-data-a" / "shards" / "tests"))
sys.path.insert(0, str(HERE))
import test_leak_check as T  # noqa: E402  (Data A's write_shard and texts)
import test_writer_byte_table as W  # noqa: E402  (Data A's dictionary mode: a part, the writer and its words)
from test_writer_byte_table import cfg, dic, run  # noqa: E402,F401  (its fixtures: the cleaner config, the stand-in dictionary)
import heldout_leak_check as H  # noqa: E402
sys.path.insert(0, str(HERE.parents[1] / "harness"))
from week2 import mixture_source  # noqa: E402

pytestmark = pytest.mark.skipif(os.name == "nt", reason="Data A's stand-in encoder is a shell script")
HELD = [" w1 w2 the tide", "cafe\u0301 w4 w3"]                         # the second in NFD: the writer normalizes it to NFC
CLEAN = [W.doc("c0", " w5 w6 another text"), W.doc("c1", "w9 w9")]


def dictionary_run(tmp_path, cfg, dic, docs, monkeypatch, byte_table=True, pins=None):
    """The gate on one train shard that Data A's writer made of docs in dictionary mode: (exit code, summary, rows, manifest)."""
    (m,) = W.sw.main(W.argv(dic, W.part(tmp_path, cfg, docs), cfg, tmp_path / "tr"))
    known = tmp_path / "pins.json"
    known.write_text(json.dumps(pins if pins is not None else {
        dic.dictionary_sha256: {"byte_table_sha256": dic.pin, "rows": len(dic.rows)}}), encoding="utf-8")
    monkeypatch.setattr(H, "PINS", known)
    held, out = tmp_path / "h.jsonl", tmp_path / "leak"
    held.write_text("".join(json.dumps({"text": t}) + "\n" for t in HELD), encoding="utf-8")
    code = H.main(["--train", str(tmp_path / "tr"), "--heldout", str(held),
                   "--tokenizer", str(dic.package / "tokenizer_p1536.json"), "--out", str(out),
                   *(["--byte-table", str(dic.byte_table)] if byte_table else [])])
    if not (out / "leak_summary.json").is_file():
        return code, None, None, m
    with (out / "leaks.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))[1:]
    return code, json.loads((out / "leak_summary.json").read_text(encoding="utf-8")), rows, m


def guard(tmp_path, s, m, dictionary):
    sha = hashlib.sha256((tmp_path / "h.jsonl").read_bytes()).hexdigest()
    shards = {m["shard_id"]: m["payload_sha256"]}
    return mixture_source.check_leak_summary(s, shards, None, heldout_sha256=sha, dictionary_sha256=dictionary)


def test_a_leak_in_a_dictionary_shard_is_found_and_the_trainer_refuses_it(tmp_path, cfg, dic, monkeypatch):
    planted = [CLEAN[0], W.doc("p0", HELD[0]), W.doc("p1", HELD[1]), W.doc("p2", " W1  w2 THE tide")]
    code, s, rows, m = dictionary_run(tmp_path, cfg, dic, planted, monkeypatch)
    assert m["dictionary_sha256"] == dic.dictionary_sha256 and m["doc_count"] == 4
    assert code == 1 and not s["passed"] and s["leaks"]["by_level"] == {"h1": {"pairs": 3}}
    assert rows == [["h1", "1", m["shard_id"], "1"], ["h1", "1", m["shard_id"], "3"], ["h1", "2", m["shard_id"], "2"]]
    assert any("did not pass" in p for p in guard(tmp_path, s, m, dic.dictionary_sha256))


def test_a_clean_dictionary_shard_passes_and_the_trainer_needs_its_dictionary(tmp_path, cfg, dic, monkeypatch):
    code, s, rows, m = dictionary_run(tmp_path, cfg, dic, CLEAN, monkeypatch)
    assert code == 0 and s["passed"] and rows == []
    assert (s["settings"]["dictionary_sha256"], s["settings"]["byte_table_sha256"]) == (dic.dictionary_sha256, dic.pin)
    assert guard(tmp_path, s, m, dic.dictionary_sha256) == []
    assert any("did not read the shards with their dictionary" in p for p in guard(tmp_path, s, m, "d" * 64))
    del s["settings"]["dictionary_sha256"]                               # a summary from before #2009: it cannot say
    assert any("did not read the shards with their dictionary" in p for p in guard(tmp_path, s, m, dic.dictionary_sha256))


@pytest.mark.parametrize("case, words", [("no table", "give its plain byte table"), ("no pin", "has no byte table pin"),
                                         ("another table", "is not the pin")])
def test_a_dictionary_shard_without_its_own_byte_table_is_refused(tmp_path, cfg, dic, monkeypatch, capsys, case, words):
    pins = {"no pin": {}, "another table": {dic.dictionary_sha256: {"byte_table_sha256": "a" * 64, "rows": len(dic.rows)}}}
    code, s, _, _ = dictionary_run(tmp_path, cfg, dic, CLEAN, monkeypatch, byte_table=case != "no table", pins=pins.get(case))
    assert (code, s) == (2, None) and words in capsys.readouterr().out


def test_dictionary_and_tokenizer_shards_are_not_checked_together(tmp_path, cfg, dic, monkeypatch, capsys):
    T.write_shard(tmp_path / "tr", "pk-b-train-000000", [("b0", T.WATER)],
                  tokenizer_sha=T.sha(dic.package / "tokenizer_p1536.json"))
    code, s, _, _ = dictionary_run(tmp_path, cfg, dic, CLEAN, monkeypatch)
    assert (code, s) == (2, None) and "of 2 dictionaries" in capsys.readouterr().out


def test_a_held_out_document_with_no_h1_key_is_refused_for_dictionary_shards(tmp_path, cfg, dic, monkeypatch, capsys):
    monkeypatch.setitem(globals(), "HELD", [" w1 w2", " \n "])
    code, s, _, _ = dictionary_run(tmp_path, cfg, dic, CLEAN, monkeypatch)
    assert (code, s) == (2, None) and "have no key to compare (first: document 2)" in capsys.readouterr().out
