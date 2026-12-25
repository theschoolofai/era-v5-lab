"""A resume of a Parquet source starts at its cursor: the files and row groups before it are counted from the Parquet footers, neither fetched nor decoded, and the
rows after it are exactly the rows an uninterrupted read gives there (`hf_file_rows`, `_one_file_rows`, `_local_file_rows`)."""
import hashlib
import io

import pytest

import convert

pq = pytest.importorskip("pyarrow.parquet")
import pyarrow as pa  # noqa: E402


def write(path, start, count, group):
    """Rows {"i": start..start+count-1} with a 64-hex text each (so a row group has real bytes), `group` rows a row group."""
    ids = list(range(start, start + count))
    pq.write_table(pa.table({"i": ids, "t": [hashlib.sha256(str(i).encode()).hexdigest() for i in ids]}), path, row_group_size=group)
    return [{"i": i, "t": hashlib.sha256(str(i).encode()).hexdigest()} for i in ids]


def test_a_local_parquet_file_is_read_from_the_row_group_of_the_cursor(tmp_path, monkeypatch):
    f = tmp_path / "x.parquet"
    rows = write(f, 0, 1000, 100)           # 10 row groups of 100 rows; batches of 64 inside each
    seen = []
    real = pq.ParquetFile.iter_batches

    def spy(self, *a, **k):
        seen.append(k.get("row_groups"))
        return real(self, *a, **k)

    monkeypatch.setattr(pq.ParquetFile, "iter_batches", spy)
    for off in (0, 1, 63, 64, 99, 100, 101, 555, 999, 1000, 1500):
        for n in (1, 7, 100, 5000):
            assert list(convert._local_file_rows(f, off, n)) == rows[off:off + n], (off, n)
    seen.clear()
    list(convert._local_file_rows(f, 555, 3))
    assert seen == [[5, 6, 7, 8, 9]]         # groups 0-4 (rows 0-499) are not read


class FakeRange(io.RawIOBase):
    """`_RangeFile` over bytes in memory: counts the bytes a reader fetches."""
    data = b""
    fetched = 0

    def __init__(self, url):
        self.pos, self.size = 0, len(FakeRange.data)

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = (offset, self.pos + offset, self.size + offset)[whence]
        return self.pos

    def readinto(self, buffer):
        chunk = FakeRange.data[self.pos:self.pos + len(buffer)]
        buffer[:len(chunk)] = chunk
        self.pos += len(chunk)
        FakeRange.fetched += len(chunk)
        return len(chunk)


def test_a_hub_parquet_file_fetches_no_row_group_before_the_cursor(tmp_path, monkeypatch):
    monkeypatch.delenv("G10_LOCAL_ROOT", raising=False)
    monkeypatch.setitem(convert.REVISIONS, "org/repo", "1" * 40)
    rows = write(tmp_path / "x.parquet", 0, 20000, 1000)
    FakeRange.data = (tmp_path / "x.parquet").read_bytes()
    monkeypatch.setattr(convert, "_RangeFile", FakeRange)

    def fetched(off, n):
        FakeRange.fetched = 0
        got = list(convert._one_file_rows("org/repo", "x.parquet", off, n))
        assert got == rows[off:off + n], (off, n)
        return FakeRange.fetched

    whole = fetched(0, 10 ** 9)
    assert fetched(18500, 10 ** 9) < whole / 5    # the last 2 of 20 row groups, plus the footer
    for off in (0, 999, 1000, 1001, 19999, 20000):
        fetched(off, 3)


def test_hf_file_rows_skips_the_files_before_the_cursor_by_their_footers(tmp_path, monkeypatch):
    monkeypatch.setitem(convert.REVISIONS, "org/repo", "1" * 40)
    data = tmp_path / "org" / "repo" / "data"
    data.mkdir(parents=True)
    rows = write(data / "x-0.parquet", 0, 7, 3) + write(data / "x-1.parquet", 7, 0, 5) + write(data / "x-2.parquet", 7, 12, 5) + write(data / "x-3.parquet", 19, 6, 4)
    import acquisition
    monkeypatch.setenv("G10_LOCAL_ROOT", str(tmp_path))
    monkeypatch.setenv("G10_ACQ_RECEIPT", str(acquisition.make_for_tree(tmp_path, {"org/repo": "1" * 40}, tmp_path / "acq.json")))
    monkeypatch.setattr(convert.urllib.request, "urlopen", lambda *a, **k: pytest.fail("no network in local mode"))
    opened = []
    real = convert._local_file_rows

    def spy(file, offset, n):
        opened.append((file.name, offset))
        return real(file, offset, n)

    monkeypatch.setattr(convert, "_local_file_rows", spy)
    for off in range(len(rows) + 2):
        for n in (1, 4, 100):
            assert list(convert.hf_file_rows("org/repo", "glob:data/x-", off, n)) == rows[off:off + n], (off, n)
    opened.clear()
    assert [r["i"] for r in convert.hf_file_rows("org/repo", "glob:data/x-", 21, 2)] == [21, 22]
    assert opened == [("x-3.parquet", 2)]      # x-0 to x-2 (19 rows) are counted from their footers, never read


def test_a_jsonl_file_after_parquet_files_is_still_skipped_row_by_row(tmp_path, monkeypatch):
    monkeypatch.setitem(convert.REVISIONS, "org/repo", "1" * 40)
    data = tmp_path / "org" / "repo" / "data"
    data.mkdir(parents=True)
    rows = write(data / "x-0.parquet", 0, 5, 2)
    (data / "x-1.jsonl").write_text("".join(f'{{"i": {i}}}\n' for i in range(5, 9)), encoding="utf-8")
    rows += [{"i": i} for i in range(5, 9)]
    import acquisition
    monkeypatch.setenv("G10_LOCAL_ROOT", str(tmp_path))
    monkeypatch.setenv("G10_ACQ_RECEIPT", str(acquisition.make_for_tree(tmp_path, {"org/repo": "1" * 40}, tmp_path / "acq.json")))
    for off in range(len(rows) + 1):
        assert list(convert.hf_file_rows("org/repo", "glob:data/x-", off, 100)) == rows[off:], off
