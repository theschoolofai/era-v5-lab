"""Tests for convert.json_array_rows: one JSON array streamed from the Hub in chunks."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("g10_convert_json_array", HERE / "convert.py")
convert = importlib.util.module_from_spec(spec)
spec.loader.exec_module(convert)

ROWS = [{"i": i, "t": "café 中文 \U0001F600 \"quoted\" \\ back", "n": {"a": [1, 2, {"b": None}]}} for i in range(7)]
RAW = json.dumps(ROWS, ensure_ascii=False, indent=2).encode("utf-8")


def chunked(raw: bytes, size: int):
    return (raw[i:i + size] for i in range(0, len(raw), size))


@pytest.mark.parametrize("size", [1, 2, 3, 7, 64, 10**6])
def test_every_chunk_size_gives_the_same_rows(size):
    assert list(convert.json_array_rows(chunked(RAW, size), 0, 100)) == ROWS


def test_offset_and_count():
    assert [r["i"] for r in convert.json_array_rows(chunked(RAW, 5), 2, 3)] == [2, 3, 4]
    assert list(convert.json_array_rows(chunked(RAW, 5), 7, 3)) == []


def test_it_stops_reading_after_the_last_needed_row():
    pulled = []

    def source():
        for piece in chunked(RAW, 16):
            pulled.append(piece)
            yield piece

    assert [r["i"] for r in convert.json_array_rows(source(), 0, 1)] == [0]
    assert sum(map(len, pulled)) < len(RAW)


def test_compact_json_without_spaces():
    raw = json.dumps(ROWS, separators=(",", ":")).encode()
    assert list(convert.json_array_rows(chunked(raw, 4), 0, 100)) == ROWS


def test_an_empty_array():
    assert list(convert.json_array_rows(iter([b" [ ] "]), 0, 5)) == []


def test_a_download_cut_before_the_closing_bracket_raises_oserror():
    with pytest.raises(OSError, match="truncated JSON array"):
        list(convert.json_array_rows(chunked(RAW[:-5], 8), 0, 100))
    with pytest.raises(OSError, match="truncated JSON array"):
        list(convert.json_array_rows(chunked(RAW[:30], 8), 0, 100))


def test_a_file_that_is_not_an_array_of_objects():
    with pytest.raises(ValueError, match="not a JSON array"):
        list(convert.json_array_rows(iter([b'{"a": 1}']), 0, 5))
    with pytest.raises(ValueError, match="not an object"):
        list(convert.json_array_rows(iter([b"[1, 2]"]), 0, 5))


def test_a_multibyte_character_split_between_chunks():
    raw = '[{"t": "é中"}]'.encode("utf-8")
    assert list(convert.json_array_rows((raw[i:i + 1] for i in range(len(raw))), 0, 5)) == [{"t": "é中"}]


def test_the_hub_path_streams_instead_of_refusing(monkeypatch):
    import io

    class Fake(io.BytesIO):
        def __enter__(self): return self
        def __exit__(self, *a): return False

    monkeypatch.setitem(convert.REVISIONS, "org/arr", "a" * 40)
    monkeypatch.setattr(convert.urllib.request, "urlopen", lambda url, timeout=0: Fake(RAW))
    monkeypatch.delenv("G10_LOCAL_ROOT", raising=False)
    assert [r["i"] for r in convert._one_file_rows("org/arr", "data.json", 1, 2)] == [1, 2]
