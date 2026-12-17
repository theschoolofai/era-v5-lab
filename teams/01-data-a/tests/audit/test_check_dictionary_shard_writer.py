"""audit/check_dictionary_shard.py on a dictionary shard that the real shard_writer.py --dictionary writes (#1540), with
the stand-in dictionary, byte table and encoder of shards/tests/dictionary_stand_in.py, run as
shards/tests/test_writer_byte_table.py runs the writer. The auditor imports nothing from shards/; only this test does.

    python -m pytest teams/01-data-a/tests/audit -q
"""
import importlib.util
import os
import sys
from pathlib import Path

import pytest

pytest.importorskip("tokenizers")
pytest.importorskip("torch")  # shard_writer.py reads the .bin back with G6's loader
TEAM = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TEAM / "shards" / "tests"))
import test_writer_byte_table as wbt  # noqa: E402
from test_streaming_provenance import cfg, run  # noqa: E402,F401  (fixtures: the streamed part's run folder)
from test_writer_byte_table import clean_env, dic  # noqa: E402,F401  (fixtures: no FAKE_ENC; the stand-in dictionary)

spec = importlib.util.spec_from_file_location("check_dictionary_shard", TEAM / "audit" / "check_dictionary_shard.py")
cds = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cds)
pytestmark = pytest.mark.skipif(os.name == "nt", reason="the fake encoder is a shell script here")
DICT_ROWS = (cds.PIN_GIVEN, cds.PIN_ROW, cds.TOKENIZER_ROW, cds.EOS_ROW, cds.ID_ROW, "every document ends with EOS", cds.SPECIAL_ROW)


def test_the_writers_dictionary_shard_passes_the_dictionary_checks(tmp_path, cfg, dic):
    out = tmp_path / "out"
    (m,) = wbt.sw.main(wbt.argv(dic, wbt.part(tmp_path, cfg), cfg, out))
    assert m["dictionary_sha256"] == dic.dictionary_sha256 and m["eos_token_id"] == dic.eos_id
    rows = {r["check"]: r for r in cds.run_checks(out, m["shard_id"], dictionary=cds.dictionary_from(dic.package))}
    assert {k: rows[k]["status"] for k in DICT_ROWS} == dict.fromkeys(DICT_ROWS, cds.PASS)
    assert rows[cds.ID_ROW]["expected"] == f"< {len(dic.rows)}"
    rows = {r["check"]: r["status"] for r in cds.run_checks(out, m["shard_id"])}  # not a frozen dictionary, and none given
    assert rows[cds.PIN_FROZEN] == cds.FAIL and rows[cds.PIN_ROW] == rows["every document ends with EOS"] == cds.PASS
    assert rows[cds.ID_ROW] == rows[cds.SPECIAL_ROW] == cds.NOT_CHECKED
