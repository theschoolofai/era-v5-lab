"""PT-P01: a text piece body is one resumable Range transfer, the line-alignment probes stay small, and pieces still tile the file exactly."""
import http.server
import json
import pytest
import re
import sys
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stream_v1 as sv  # noqa: E402


class Server:
    def __init__(self, data, cut_first_body_at=None):
        self.data, self.requests, self.cut = data, [], cut_first_body_at
        outer = self

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                m = re.match(r"bytes=(\d+)-(\d+)?", self.headers.get("Range", ""))
                a = int(m[1]) if m else 0
                b = int(m[2]) if m and m[2] else len(outer.data) - 1
                outer.requests.append((a, b))
                body = outer.data[a:b + 1]
                self.send_response(206 if m else 200)
                self.send_header("Content-Length", str(len(body)))
                if m:
                    self.send_header("Content-Range", f"bytes {a}-{b}/{len(outer.data)}")
                self.end_headers()
                if outer.cut and len(body) > (1 << 20) + 100_000 and not getattr(outer, "cut_done", False):
                    outer.cut_done = True
                    self.wfile.write(body[:outer.cut])          # the connection dies mid-body
                    self.wfile.flush()
                    self.connection.close()
                    return
                self.wfile.write(body)

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/f.txt"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()


def source(n_lines=120_000):
    return "".join(f"line {i:06d} " + "x" * 30 + "\n" for i in range(n_lines)).encode()


def part(url, size, idx, mx):
    return {"url": url, "bytes": size, "piece_max_bytes": mx, "piece_index": idx, "source_path": "f.txt", "sha256": ""}


def test_the_body_is_one_range_request_and_the_probes_are_small(tmp_path):
    data = source()
    srv = Server(data)
    try:
        mx = 1_500_000
        sv.extract_piece(part(srv.url, len(data), 1, mx), tmp_path / "p1" / "x.txt", attempts=2, backoff=0.01)
        big = [r for r in srv.requests if r[1] - r[0] + 1 > (1 << 20) + 1]
        assert len(big) == 1                                                 # the body: ONE transfer, not one request per MiB
        assert all(r[1] - r[0] + 1 <= (1 << 20) + 1 for r in srv.requests if r not in big)       # everything else is a probe of at most one block
        meta = json.loads((tmp_path / "p1" / "piece.json").read_text())
        assert (tmp_path / "p1" / "x.txt").read_bytes() == data[meta["start"]:meta["end"]]
    finally:
        srv.close()


def test_the_pieces_tile_the_file_exactly_and_own_whole_lines(tmp_path):
    data = source(50_000)
    srv = Server(data)
    try:
        mx = 700_000
        n = sv.piece_count(len(data), mx)
        out = b""
        for i in range(n):
            sv.extract_piece(part(srv.url, len(data), i, mx), tmp_path / f"p{i}" / "x.txt", attempts=2, backoff=0.01)
            piece = (tmp_path / f"p{i}" / "x.txt").read_bytes()
            assert piece.endswith(b"\n") and (i == 0 or piece.startswith(b"line "))
            out += piece
        assert out == data
    finally:
        srv.close()


def test_a_connection_lost_mid_body_resumes_at_the_right_offset_without_loss_or_repeat(tmp_path):
    data = source()
    srv = Server(data, cut_first_body_at=300_000)
    try:
        mx = 1_500_000
        sv.extract_piece(part(srv.url, len(data), 1, mx), tmp_path / "p" / "x.txt", attempts=3, backoff=0.01, sleep=lambda s: None)
        meta = json.loads((tmp_path / "p" / "piece.json").read_text())
        assert (tmp_path / "p" / "x.txt").read_bytes() == data[meta["start"]:meta["end"]]
        resumed = [r for r in srv.requests if r[0] > meta["start"] and r[1] == meta["end"] - 1]
        assert resumed and resumed[0][0] >= meta["start"] + 250_000          # the retry asked for the rest, not the whole piece again
    finally:
        srv.close()


def test_a_row_group_is_never_decoded_whole(tmp_path, monkeypatch):
    """Review a91c74fc FL-003: read_row_group(i) decoded the upstream's whole row group. The piece is now cut from record batches."""
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    src = tmp_path / "s.parquet"
    pq.write_table(pa.table({"text": [f"row {i} " * 20 for i in range(50_000)]}), src, row_group_size=50_000)      # ONE big row group
    calls = {"whole": 0, "batches": 0}
    real_read, real_iter = pq.ParquetFile.read_row_group, pq.ParquetFile.iter_batches
    monkeypatch.setattr(pq.ParquetFile, "read_row_group", lambda self, *a, **k: (calls.__setitem__("whole", calls["whole"] + 1), real_read(self, *a, **k))[1])
    def counting(self, *a, **k):
        for b in real_iter(self, *a, **k):
            calls["batches"] += 1
            assert b.num_rows <= sv.PIECE_BATCH_ROWS
            yield b
    monkeypatch.setattr(pq.ParquetFile, "iter_batches", counting)
    dest = tmp_path / "out.parquet"
    sv.extract_subpart({"url": str(src), "bytes": src.stat().st_size, "row_groups": [0, 0], "rows": 50_000}, dest)
    assert calls["whole"] == 0 and calls["batches"] >= 12 and pq.read_table(dest).num_rows == 50_000
