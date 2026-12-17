import hashlib, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import fill_sha_from_url as f

DATA = b"hello hplt"
SHA = hashlib.sha256(DATA).hexdigest()


def row(**kw):
    r = {"pack_id": "p", "path": "a.zst", "bytes": str(len(DATA)), "sha256": "", "url": "https://data.hplt-project.org/x/a.zst"}
    r.update(kw)
    return r


def test_fills_a_blank_off_hub_row_from_the_hasher():
    rows = [row()]
    assert f.fill(rows, None, lambda url: (SHA, len(DATA))) == (1, []) and rows[0]["sha256"] == SHA


def test_fills_from_a_results_table():
    rows = [row()]
    assert f.fill(rows, {"a.zst": (SHA, str(len(DATA)))})[0] == 1 and rows[0]["sha256"] == SHA


def test_a_size_mismatch_leaves_the_row_blank():
    rows = [row()]
    changed, notes = f.fill(rows, {"a.zst": (SHA, "999")})
    assert changed == 0 and rows[0]["sha256"] == "" and "left blank" in notes[0]


def test_hub_rows_and_filled_rows_are_never_touched():
    hub, done = row(url="https://huggingface.co/datasets/x/resolve/r/a"), row(sha256="b" * 64)
    assert f.fill([hub, done], None, lambda u: (SHA, len(DATA)))[0] == 0 and hub["sha256"] == "" and done["sha256"] == "b" * 64


class FakeResp:
    def __init__(self, data, cut=None):
        self.data, self.cut, self.i = data, cut, 0
    def read(self, n):
        if self.cut is not None and self.i >= self.cut:
            raise ConnectionResetError("reset")
        end = min(self.i + n, len(self.data), self.cut if self.cut is not None else len(self.data))
        out = self.data[self.i:end]; self.i = end
        return out
    def __enter__(self): return self
    def __exit__(self, *a): return False


def test_stream_hash_resumes_after_a_connection_reset():
    data = bytes(range(256)) * 4000
    calls = []
    def opener(url, start, end):
        calls.append((start, end))
        resp = FakeResp(data[start:end + 1], cut=300_000 if len(calls) == 1 else None)   # the first connection drops after 300 kB
        return resp
    sha, n = f.stream_hash("https://x/y", size=len(data), chunk=len(data), opener=opener)
    assert (sha, n) == (hashlib.sha256(data).hexdigest(), len(data)) and len(calls) == 2 and calls[1][0] == 300_000


def test_stream_hash_gives_up_after_too_many_resets():
    def opener(url, start, end):
        return FakeResp(b"x" * 1000, cut=0)
    import pytest
    with pytest.raises(OSError):
        f.stream_hash("https://x/y", size=1000, chunk=1000, retries=2, opener=opener)


def test_main_changes_only_the_filled_line(tmp_path):
    p = tmp_path / "files.csv"
    p.write_text("lane,pack_id,hub_id,revision,path,bytes,sha256,url\n"
                 "x,p,h," + "a" * 64 + ",a.zst,10,,https://data.hplt-project.org/a.zst\n"
                 "x,p,h,r,keep.parquet,5,,https://huggingface.co/d/resolve/r/keep.parquet\n")
    res = tmp_path / "r.txt"
    res.write_text("a.zst " + "b" * 64 + " 10\n")
    assert f.main([str(p), "--results", str(res)]) == 0
    out = p.read_text().split("\n")
    assert out[1].split(",")[6] == "b" * 64 and out[2].endswith(",5,,https://huggingface.co/d/resolve/r/keep.parquet") and len(out) == 4
