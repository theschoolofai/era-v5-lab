"""Tests for gguf_vocab_rows.py on a small stand-in of the final dictionary (CPU; the llama.cpp tests need gguf and
llama-cpp-python and skip without them).

Run from teams/12-quantization:  python -m pytest -q tokenizer/test_gguf_vocab_rows.py
"""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gguf_vocab_rows as gv  # noqa: E402

ROWS, PADDED, DUPS = gv.BASE_ROWS + 3000, gv.BASE_ROWS + 3064, 60
FORCED_START = gv.BASE_ROWS + 2000          # as indic3: units, then the 12 forced rows, then extra rows
HAVE_LLAMA = all(importlib.util.find_spec(m) for m in ("gguf", "llama_cpp", "numpy"))
needs_llama = pytest.mark.skipif(not HAVE_LLAMA, reason="needs gguf, llama-cpp-python and numpy")


@pytest.fixture(scope="module")
def stand():
    forced = json.loads(gv.MANIFEST_1510.read_text(encoding="utf-8"))["forced_placeholders"]
    rows, duplicates = gv.stand_in_rows(ROWS, DUPS, forced, FORCED_START)
    return rows, duplicates, forced


def test_stand_in_has_the_final_dictionarys_shape(stand, tmp_path):
    rows, duplicates, forced = stand
    assert len(rows) == ROWS and rows[gv.EOS] == b"<|endoftext|>"
    assert [r.decode() for r in rows[FORCED_START:FORCED_START + 12]] == forced    # the 12 placeholders, mid-table
    forced_dups = sorted(i - FORCED_START for i in duplicates if FORCED_START <= i < FORCED_START + 12)
    assert len(duplicates) == DUPS and forced_dups == [0, 3, 6, 9]      # <EMAIL>, <NAME>, " <EMAIL>", " <NAME>"
    assert ROWS - (FORCED_START + 12) == 988                              # extra rows follow the forced rows
    first = {}
    for i, r in enumerate(rows):
        if i in duplicates:
            assert r in first, i                                          # a duplicate repeats an earlier row's bytes
        first.setdefault(r, i)
    assert all(1 <= len(r) <= 32 for r in rows[gv.BASE_ROWS:])
    pin = gv.write_table(tmp_path / "bt", rows, duplicates)
    assert gv.read_table(tmp_path / "bt") == rows and len(pin) == 64
    assert gv.first_ids(tmp_path / "bt") == {i: first[rows[i]] for i in duplicates}


def test_converter_rule_leaves_duplicates_as_unique_unused_placeholders(stand):
    rows, duplicates, _ = stand
    tokens, types = gv.converter_tokens(rows, PADDED)
    assert len(tokens) == PADDED and len(set(tokens)) == PADDED          # every text unique, as llama.cpp requires
    assert {i for i, t in enumerate(types) if t == gv.UNUSED} == duplicates | set(range(ROWS, PADDED))
    assert all(tokens[i] == f"[PAD{i}]" for i in duplicates)


def test_remap_and_decode_give_every_rows_bytes(stand, tmp_path):
    rows, duplicates, _ = stand
    gv.write_table(tmp_path / "bt", rows, duplicates)
    first = gv.first_ids(tmp_path / "bt")
    ids = sorted(duplicates)[:10] + [gv.EOS, gv.BASE_ROWS + 5, ROWS - 1]
    assert gv.decode_ids(ids, rows) == b"".join(rows[i] for i in ids)
    mapped = gv.remap_ids(ids, first)
    assert all(rows[m] == rows[i] for m, i in zip(mapped, ids)) and not set(mapped) & duplicates


@needs_llama
def test_llama_cpp_drops_duplicate_rows_and_the_remap_restores_them(stand, tmp_path):
    rows, duplicates, _ = stand
    gv.write_table(tmp_path / "bt", rows, duplicates)
    tokens, types = gv.converter_tokens(rows, PADDED)
    gv.write_tiny_gguf(tmp_path / "converted.gguf", tokens, types)
    r = gv.check(tmp_path / "converted.gguf", tmp_path / "bt", FORCED_START, 12)
    assert r["n_vocab"] == PADDED and r["ids"]["padding"] == PADDED - ROWS and r["ids"]["forced"] == 12
    assert r["forced_rows"] == [FORCED_START, FORCED_START + 11] and r["ids"]["extra"] > 0
    assert r["wrong"] == {"base": 0, "unit": 0, "forced": 4, "extra": 0, "duplicate": DUPS - 4, "padding": 0}
    assert r["empty"]["duplicate"] == DUPS - 4 and r["empty"]["forced"] == 4    # the pieces vanish from the text
    assert not r["exact"] and r["exact_after_remap"]


@needs_llama
def test_llama_cpp_refuses_repeated_token_texts(tmp_path):
    r = gv.duplicate_texts(tmp_path)
    assert not r["loaded"] and r["returncode"] != 0
    assert r["assertion"] and "id_to_token.size() == token_to_id.size()" in r["assertion"]


def test_forced_rows_are_classed_where_they_are():
    """Team 3's review of #1859: in indic3 the forced rows are ids 1,131,072 to 1,131,083, with 156,883 extra rows after
    them, not the last 12 ids."""
    n_rows, start = 1287967, 1131072
    assert gv.classify(start, n_rows, set(), start, 12) == "forced"
    assert gv.classify(start + 11, n_rows, set(), start, 12) == "forced"
    assert gv.classify(start + 12, n_rows, set(), start, 12) == "extra"
    assert gv.classify(n_rows - 1, n_rows, set(), start, 12) == "extra"
    assert gv.classify(start - 1, n_rows, set(), start, 12) == "unit"
    assert gv.classify(n_rows, n_rows, set(), start, 12) == "padding"

