"""watch_jsonl.py --retry-for: sitting out a ClickHouse outage without storing a row twice. No server, no network.

    PYTHONPATH=teams/08-monitoring pytest teams/08-monitoring/clickhouse/tests/test_watch_retry.py -q
"""
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import sys
import threading
import urllib.error

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_watch_jsonl import FakeClickHouse, append, attempt_file, line  # noqa: E402

import watch_jsonl  # noqa: E402
from load_jsonl import ClickHouseHTTPError  # noqa: E402
from watch_jsonl import WatchError, Watcher, main  # noqa: E402


class Clock:
    """Time that only passes in sleep(). `at` maps a time to something that happens then."""

    def __init__(self, at=None):
        self.now, self.sleeps, self.at = 0.0, [], dict(at or {})

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds
        for when in sorted(t for t in self.at if t <= self.now):
            self.at.pop(when)()

    def __call__(self):
        return self.now


class Flaky(FakeClickHouse):
    """FakeClickHouse that fails. `down`: raised by every request. `once`: {start of the SQL: (error, stored)}, for one
    request; stored says whether the server kept the rows before the answer was lost."""

    def __init__(self, down=None, once=None):
        super().__init__()
        self.down, self.once, self.requests = down, dict(once or {}), 0

    def __call__(self, sql, data=None):
        self.requests += 1
        if self.down is not None:
            raise self.down
        for start in list(self.once):
            if sql.startswith(start):
                error, stored = self.once.pop(start)
                if stored:
                    super().__call__(sql, data)
                raise error
        return super().__call__(sql, data)


def run(watcher, clock, retry_for, idle_exit=4):
    watcher.run(poll=2, idle_exit=idle_exit, sleep=clock.sleep, monotonic=clock, retry_for=retry_for)


def test_lines_written_during_an_outage_are_loaded_when_it_ends(tmp_path, capsys):
    path = tmp_path / "metrics.jsonl"
    path.write_text(line(0))
    ch = Flaky()
    clock = Clock({2: lambda: (setattr(ch, "down", ConnectionError("connection refused")), append(path, line(1))),
                   20: lambda: append(path, line(2)), 60: lambda: setattr(ch, "down", None)})
    run(Watcher(path, run_id="r1", exec_fn=ch), clock, retry_for=900)
    assert sorted({r["step"] for r in ch.metrics}) == [0, 1, 2] and ch.duplicate_pairs("r1") == 0
    assert [(b["start_offset"], b["end_offset"]) for b in ch.batches] == [
        (0, len(line(0))), (len(line(0)), path.stat().st_size)]
    err = capsys.readouterr().err
    assert err.count("ClickHouse outage, nothing is loading: connection refused") == 4   # t = 2, 7, 17, 37
    assert "ClickHouse is back after 75 s" in err


@pytest.mark.parametrize("stored", [True, False])
@pytest.mark.parametrize("table", ["metrics_raw", "ingest_batches", "run_attempts"])
def test_a_request_that_timed_out_is_not_stored_twice(tmp_path, table, stored):
    """The answer to an INSERT is lost, whether the server kept its rows or not: every step is stored once."""
    path = attempt_file(tmp_path, "4101.0", range(3), 0)
    ch = Flaky(once={f"INSERT INTO {table}": (TimeoutError("timed out"), stored)})
    w = Watcher(path, exec_fn=ch)
    run(w, Clock(), retry_for=60)
    assert sorted(r["step"] for r in ch.metrics if r["name"] == "loss") == [0, 1, 2]
    assert ch.duplicate_pairs("v5main") == 0 and len(ch.attempts) == 1
    assert w.offset == path.stat().st_size == max(b["end_offset"] for b in ch.batches)


def test_it_stops_when_the_outage_outlasts_the_limit(tmp_path):
    path = tmp_path / "metrics.jsonl"
    path.write_text(line(0))
    clock, ch = Clock(), Flaky(down=urllib.error.URLError("refused"))
    with pytest.raises(urllib.error.URLError):
        run(Watcher(path, run_id="r1", exec_fn=ch), clock, retry_for=100)
    assert clock.sleeps == [5, 10, 20, 40, 25] and clock.now == 100   # the last wait is cut to the limit


def test_each_outage_gets_the_whole_limit(tmp_path):
    path = tmp_path / "metrics.jsonl"
    path.write_text(line(0))
    ch = Flaky(down=ConnectionError("refused"))
    up, down = (lambda: setattr(ch, "down", None)), (lambda: setattr(ch, "down", ConnectionError("refused")))
    clock = Clock({30: up, 37: lambda: (down(), append(path, line(1))), 60: up})
    run(Watcher(path, run_id="r1", exec_fn=ch), clock, retry_for=40)   # 35 s and more than 20 s out: over 40 together
    assert sorted({r["step"] for r in ch.metrics}) == [0, 1]


@pytest.mark.parametrize("error", [ClickHouseHTTPError(400, "Code: 62. Syntax error"),
                                   ClickHouseHTTPError(403, "Authentication failed"), RuntimeError("other")])
def test_a_refused_request_stops_it_at_once(tmp_path, error):
    path = tmp_path / "metrics.jsonl"
    path.write_text(line(0))
    clock, ch = Clock(), Flaky(down=error)
    with pytest.raises(type(error)):
        run(Watcher(path, run_id="r1", exec_fn=ch), clock, retry_for=900)
    assert clock.sleeps == [] and ch.requests == 1


def test_a_bad_file_stops_it_at_once(tmp_path):
    path = tmp_path / "metrics.jsonl"
    path.write_text(line(0) + "not json\n")
    clock = Clock()
    with pytest.raises(WatchError, match="line 2"):
        run(Watcher(path, run_id="r1", exec_fn=FakeClickHouse()), clock, retry_for=900)
    assert clock.sleeps == []


def test_without_the_option_the_first_error_stops_it(tmp_path):
    path = tmp_path / "metrics.jsonl"
    path.write_text(line(0))
    clock, ch = Clock(), Flaky(down=ClickHouseHTTPError(503, "busy"))
    with pytest.raises(ClickHouseHTTPError):
        Watcher(path, run_id="r1", exec_fn=ch).run(poll=2, sleep=clock.sleep, monotonic=clock)
    assert clock.sleeps == [] and ch.requests == 1


# ---- the command, over real HTTP ------------------------------------------------------------------------------------

@pytest.fixture
def server():
    """A FakeClickHouse behind HTTP. `server.answers`: the status of the next requests; then every one works."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            sql, _, data = self.rfile.read(int(self.headers["Content-Length"])).partition(b"\n")
            code, out = (httpd.answers.pop(0), "Code: 1. Broken") if httpd.answers else (200, "")
            text = sql.decode()
            if code == 200 and text.startswith(("INSERT", "SELECT")):
                out = httpd.ch(text, data or None)
            elif code == 200:
                httpd.setup += 1   # CREATE and ALTER, from the .sql files
            self.send_response(code)
            self.end_headers()
            self.wfile.write(out.encode())

        def log_message(self, *args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    httpd.ch, httpd.answers, httpd.setup = FakeClickHouse(), [], 0
    httpd.url = f"http://127.0.0.1:{httpd.server_port}"
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield httpd
    httpd.shutdown()
    httpd.server_close()
    thread.join()


def command(path, server, *extra):
    return main([str(path), "--run-id", "r1", "--url", server.url, "--poll", "0.01", "--idle-exit", "0.05", *extra])


def test_the_command_waits_for_a_server_that_is_still_starting(tmp_path, server, monkeypatch, capsys):
    monkeypatch.setattr(watch_jsonl, "RETRY_WAITS_S", (0.01,))
    path = tmp_path / "metrics.jsonl"
    path.write_text(line(0) + line(1))
    server.answers = [503, 500]
    assert command(path, server, "--retry-for", "30") == 0
    assert server.setup > 0 and {r["step"] for r in server.ch.metrics} == {0, 1}
    err = capsys.readouterr().err
    assert "ClickHouse HTTP 503" in err and "ClickHouse is back after" in err


@pytest.mark.parametrize("answers, extra", [([400], ["--retry-for", "30"]), ([503], [])])
def test_the_command_still_exits_1(tmp_path, server, capsys, answers, extra):
    path = tmp_path / "metrics.jsonl"
    path.write_text(line(0))
    server.answers = list(answers)
    assert command(path, server, *extra) == 1
    assert "watcher stopped: ClickHouse HTTP" in capsys.readouterr().err and server.ch.metrics == []


@pytest.mark.parametrize("value", ["-1", "nan", "inf"])
def test_a_bad_limit_is_refused(tmp_path, value):
    with pytest.raises(SystemExit) as e:
        main([str(tmp_path / "metrics.jsonl"), "--retry-for", value])
    assert e.value.code == 2
