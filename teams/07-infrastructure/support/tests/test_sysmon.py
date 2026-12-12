"""The dashboard feed (metrics/sysmon.py): what it writes, and that Team 08's own parser and watcher read it.

In simple words: the sampler must write every number TSAI asked for, leave out what it cannot read (never 0),
write no real machine name, give every checkpoint and restore row its own key, count only the events of its own
run, survive a restart without repeating a row, and write lines that Team 08's `load_jsonl.py` and
`watch_jsonl.py` turn into the rows the dashboard reads.
"""
import importlib.util
import json
import os
import re
import sys
import types

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SUB = os.path.join(HERE, "..", "..")
sys.path.insert(0, SUB)
from common.events import SCHEMA  # noqa: E402
from metrics import sysmon  # noqa: E402

CH_DIR = os.path.join(SUB, "..", "08-monitoring", "clickhouse")
LOADER = os.path.join(CH_DIR, "load_jsonl.py")


def team8_parse(lines, run_id="r-sys"):
    """Rows exactly as Team 08's loader would store them."""
    if not os.path.exists(LOADER):
        pytest.skip("Team 08's load_jsonl.py is not in this checkout")
    spec = importlib.util.spec_from_file_location("t8_load_jsonl", LOADER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    text = "".join(json.dumps(r) + "\n" for r in lines)
    return mod._parse_jsonl_content(text, run_id)["rows"]


class FakeNvml:
    """Two GPUs. `bad` names a counter that raises; `bad_handle` is a GPU index whose handle cannot be opened."""
    NVML_TEMPERATURE_GPU, NVML_CLOCK_SM, NVML_CLOCK_MEM = 0, 1, 2

    def __init__(self, n=2, bad=(), bad_handle=None):
        self.n, self.bad, self.bad_handle = n, set(bad), bad_handle

    def _chk(self, what):
        if what in self.bad:
            raise RuntimeError(what)

    def nvmlDeviceGetCount(self): return self.n

    def nvmlDeviceGetHandleByIndex(self, i):
        if i == self.bad_handle:
            raise RuntimeError("handle")
        return i

    def nvmlDeviceGetName(self, h): return b"Fake GPU Model"
    def nvmlDeviceGetUUID(self, h): return f"GPU-fake-uuid-{h}"

    def nvmlDeviceGetUtilizationRates(self, h):
        self._chk("util"); return types.SimpleNamespace(gpu=80 + h)

    def nvmlDeviceGetMemoryInfo(self, h):
        self._chk("mem"); return types.SimpleNamespace(used=3 * 2**30, total=16 * 2**30)

    def nvmlDeviceGetPowerUsage(self, h): self._chk("power"); return 150_000 + h * 1000
    def nvmlDeviceGetTemperature(self, h, kind): self._chk("temp"); return 60 + h
    def nvmlDeviceGetClockInfo(self, h, kind): return 1500 if kind == 1 else 5000


class FakePsutil:
    def __init__(self, freq=True):
        self.freq, self.rx, self.tx = freq, 0, 0

    def cpu_count(self, logical=True): return 8
    def cpu_percent(self, interval=None): return 12.5
    def cpu_freq(self): return types.SimpleNamespace(current=2500.0) if self.freq else None

    def disk_usage(self, path):
        return types.SimpleNamespace(free=100, used=900, total=1000)

    def net_io_counters(self, pernic=False):
        c = lambda r, t: types.SimpleNamespace(bytes_recv=r, bytes_sent=t)  # noqa: E731
        return {"lo": c(10**9, 10**9), "eth0": c(self.rx, self.tx)}


def one_sample(nvml=None, ps=None, base=0):
    gpus = sysmon.Gpus(nvml or FakeNvml())
    host = sysmon.Host("/", ps or FakePsutil())
    return sysmon.sample_lines("r-sys", "node-0", base, gpus, host, now=1_700_000_000.0)


# --- the 10 s samples ----------------------------------------------------------------------------------------------

def test_every_asked_for_metric_is_written_and_loadable():
    rows = team8_parse(one_sample())
    names = {r["name"] for r in rows}
    asked = {"gpu_utilization", "gpu_memory_used", "mem_total_mib", "power_w", "temp_c",       # per GPU
             "cpu_count", "cpu_freq_mhz", "cpu_percent",                                          # CPU
             "disk_free_bytes", "disk_used_bytes", "disk_total_bytes"}                            # disk
    assert asked <= names, asked - names
    used = [r["value"] for r in rows if r["name"] == "gpu_memory_used" and r["rank"] == 0]
    assert used == [3 * 2**30]                                  # MiB became bytes, by Team 08's loader
    assert {r["rank"] for r in rows if r["name"] == "power_w"} == {0, 1}
    assert all(r["run_id"] == "r-sys" for r in rows)


def test_node_rank_base_separates_nodes():
    rows = team8_parse(one_sample(base=8))
    assert {r["rank"] for r in rows if r["name"] == "power_w"} == {8, 9}
    assert {r["rank"] for r in rows if r["name"] == "cpu_percent"} == {8}


def test_network_rate_is_per_second_and_skips_loopback():
    ps = FakePsutil()
    host = sysmon.Host("/", ps)
    ps.rx, ps.tx = 1000, 500
    host._net_t -= 2.0                                           # pretend 2 s passed
    m = host.read()
    assert 400 < m["net_rx_bytes_per_s"] < 520 and 200 < m["net_tx_bytes_per_s"] < 260


def test_missing_is_left_out_not_zero():
    names = {r["name"] for r in team8_parse(one_sample(ps=FakePsutil(freq=False)))}
    assert "cpu_freq_mhz" not in names and "cpu_percent" in names
    lines = one_sample(nvml=FakeNvml(bad={"power"}))
    gpu = [x for x in lines if x["event"] == "gpu_sample"][0]["metrics"]
    assert "power_w" not in gpu and gpu["temp_c"] == 60 and gpu["mem_total_mib"] == 16384


def test_no_nvml_means_no_gpu_lines_and_no_crash(monkeypatch):
    monkeypatch.setitem(sys.modules, "pynvml", None)             # import fails, as on a CPU-only node
    gpus = sysmon.Gpus()
    assert gpus.read() == []
    lines = sysmon.sample_lines("r-sys", "n", 0, gpus, sysmon.Host("/", FakePsutil()), now=1.0)
    assert [x["event"] for x in lines] == ["node_sample"]


def test_one_gpu_that_fails_does_not_hide_the_others():
    lines = one_sample(nvml=FakeNvml(n=3, bad_handle=1))
    assert sorted(x["gpu"]["index"] for x in lines if x["event"] == "gpu_sample") == [0, 2]


def test_without_psutil_the_gpu_lines_still_come(monkeypatch):
    monkeypatch.setitem(sys.modules, "psutil", None)             # import fails, as on a node without it
    host = sysmon.Host("/")
    assert host.read() == {}
    lines = sysmon.sample_lines("r-sys", "n", 0, sysmon.Gpus(FakeNvml()), host, now=1.0)
    assert [x["event"] for x in lines] == ["gpu_sample", "gpu_sample"]


# --- no real machine name ------------------------------------------------------------------------------------------

def test_no_line_carries_the_host_name_the_gpu_uuid_or_the_gpu_model(tmp_path, monkeypatch):
    import socket
    monkeypatch.setattr(socket, "gethostname", lambda: "secret-host-42")
    monkeypatch.setenv("HOSTNAME", "secret-host-42")
    real_gpus, real_host = sysmon.Gpus, sysmon.Host
    monkeypatch.setattr(sysmon, "Gpus", lambda: real_gpus(FakeNvml()))
    monkeypatch.setattr(sysmon, "Host", lambda path: real_host(path, FakePsutil()))
    ev = tmp_path / "events"
    ev.mkdir()
    write(ev / "n-1.jsonl", event(1, "restore.done", step=5),
          event(2, "checkpoint.committed", step=8, commit_latency_s=1.0, stall_s=0.1, bytes=10))
    out = tmp_path / "sys.jsonl"
    assert sysmon.main(["--run-id", "r", "--out", str(out), "--events", str(ev), "--interval-s", "0.05",
                        "--count", "2"]) == 0
    text = out.read_text()
    assert text.strip() and "ckpt_step" in text and "restart_count" in text      # the event rows are in this check too
    for secret in ("secret-host-42", "GPU-fake-uuid", "Fake GPU Model", "uuid"):
        assert secret not in text, secret
    assert {json.loads(x)["node_id"] for x in text.splitlines()} == {"node-0"}


def test_node_index_defaults_to_slurm_nodeid(tmp_path, monkeypatch):
    monkeypatch.setenv("SLURM_NODEID", "3")
    real_gpus, real_host = sysmon.Gpus, sysmon.Host
    monkeypatch.setattr(sysmon, "Gpus", lambda: real_gpus(FakeNvml()))
    monkeypatch.setattr(sysmon, "Host", lambda path: real_host(path, FakePsutil()))
    out = tmp_path / "sys.jsonl"
    assert sysmon.main(["--run-id", "r", "--out", str(out), "--interval-s", "0.05", "--count", "1"]) == 0
    lines = [json.loads(x) for x in out.read_text().splitlines()]
    assert {x["node_id"] for x in lines} == {"node-3"}
    assert sorted(x["gpu"]["index"] for x in lines if x["event"] == "gpu_sample") == [24, 25]
    assert [x["rank"] for x in lines if x["event"] == "node_sample"] == [24]


# --- checkpoint and restore rows -----------------------------------------------------------------------------------

def event(t, name, run="r", **f):
    return {"schema": SCHEMA, "time": f"2026-11-29T10:00:{t:06.3f}Z", "host": "n", "run_id": run, "event": name, **f}


def write(path, *events, torn=""):
    with open(path, "a") as f:
        for e in events:
            f.write(json.dumps(e) + "\n")
        f.write(torn)


def test_checkpoint_row_has_duration_size_step_and_the_loss_at_that_step(tmp_path):
    p = tmp_path / "n-1.jsonl"
    write(p, event(1, "train.step", step=10, loss=2.5), event(2, "train.step", step=20, loss=2.0),
          event(3, "train.step", step=30, loss=1.5),
          event(4, "checkpoint.committed", step=25, commit_latency_s=3.2, stall_s=0.4, bytes=123456))
    rows = sysmon.EventFeed(str(tmp_path), "r").poll("r-sys", 0, "node-0")
    assert len(rows) == 1
    r = rows[0]
    assert (r["ckpt_step"], r["ckpt_duration_s"], r["ckpt_stall_s"], r["ckpt_bytes"]) == (25, 3.2, 0.4, 123456)
    assert (r["ckpt_loss"], r["ckpt_loss_step"]) == (2.0, 20)    # nearest logged step at or before 25, named
    assert r["step"] > 10**11 and r["step"] != 25                # the key is the event time in ms, not the training step
    assert r["timestamp"].endswith("Z")
    stored = {x["name"]: x["value"] for x in team8_parse(rows)}
    assert stored["ckpt_bytes"] == 123456 and stored["ckpt_duration_s"] == 3.2 and stored["ckpt_step"] == 25


def test_restart_count_counts_restores(tmp_path):
    p = tmp_path / "n-1.jsonl"
    write(p, event(1, "restore.done", step=50), event(2, "train.step", step=60, loss=1.0), event(3, "restore.done", step=90))
    rows = sysmon.EventFeed(str(tmp_path), "r").poll("r-sys", 0, "node-0")
    assert [(r["restart_count"], r["restore_step"]) for r in rows] == [(1, 50), (2, 90)]


def test_torn_and_half_lines_are_handled(tmp_path):
    p = tmp_path / "n-1.jsonl"
    write(p, event(1, "restore.done", step=5), torn='{"schema": "v5-event/1", "time": "2026-11-2')   # no newline
    feed = sysmon.EventFeed(str(tmp_path), "r")
    assert len(feed.poll("r-sys", 0, "node-0")) == 1
    assert feed.poll("r-sys", 0, "node-0") == []                 # the half line is waited for, not parsed
    with open(p, "a") as f:
        f.write('9T10:00:09.000Z", "run_id": "r", "event": "restore.done", "step": 7}\n')     # now it is whole
    assert [r["restore_step"] for r in feed.poll("r-sys", 0, "node-0")] == [7]


def test_only_events_of_the_training_run_count(tmp_path):
    """A shared events folder (mainrun.sbatch defaults to /var/log/v5/events) holds several runs."""
    write(tmp_path / "a-1.jsonl", event(1, "train.step", run="old", step=10, loss=9.0),
          event(2, "restore.done", run="old", step=3), event(3, "checkpoint.committed", run="old", step=10,
                                                             commit_latency_s=1.0, stall_s=0.1, bytes=1))
    write(tmp_path / "b-2.jsonl", event(4, "train.step", run="r", step=10, loss=2.0),
          event(5, "restore.done", run="r", step=7),
          event(6, "checkpoint.committed", run="r", step=12, commit_latency_s=2.0, stall_s=0.2, bytes=2),
          event(7, "restore.done", run="", step=1))                                     # no run id: not ours
    rows = sysmon.EventFeed(str(tmp_path), "r").poll("r-sys", 0, "node-0")
    assert [("ckpt_step" in r, r.get("restart_count"), r.get("ckpt_loss")) for r in rows] == \
        [(False, 1, None), (True, None, 2.0)]                    # one restore (count 1, not 2) and our own loss, 2.0 not 9.0
    other = sysmon.EventFeed(str(tmp_path), "old").poll("r-sys", 0, "node-0")
    assert len(other) == 2 and other[1]["ckpt_loss"] == 9.0


def test_every_event_row_has_its_own_key_even_for_the_same_step_or_the_same_millisecond(tmp_path):
    write(tmp_path / "n-1.jsonl",
          event(1, "checkpoint.committed", step=1809, commit_latency_s=1.0, stall_s=0.1, bytes=10),
          event(2, "restore.done", step=1809),                      # restores the step that was just committed
          event(3, "restore.done", step=1809),                      # and a second restore of the same step
          event(4, "restore.done", step=1809), event(4, "checkpoint.committed", step=1900, commit_latency_s=1.0,
                                                      stall_s=0.1, bytes=10))   # two events in the same millisecond
    rows = sysmon.EventFeed(str(tmp_path), "r").poll("r-sys", 0, "node-0")
    keys = [(r["step"], r["rank"]) for r in rows]
    assert len(rows) == 5 and len(set(keys)) == 5, keys
    sample_steps = {x["step"] for x in one_sample()}
    assert not {k[0] for k in keys} & sample_steps               # and none equals a 10 s sample's step
    assert min(k[0] for k in keys) > 10**11 > max(sample_steps)  # different ranges: ms (about 1.8e12) vs s (about 1.8e9)


def test_restart_of_the_sampler_repeats_no_row_and_keeps_the_count(tmp_path):
    ev_dir, out = tmp_path / "events", tmp_path / "sys.jsonl"
    ev_dir.mkdir()
    write(ev_dir / "n-1.jsonl", event(1, "restore.done", step=5), event(2, "restore.done", step=5),
          event(2, "checkpoint.committed", step=8, commit_latency_s=1.0, stall_s=0.1, bytes=10))   # two in one ms
    first = sysmon.EventFeed(str(ev_dir), "r").poll("r-sys", 0, "node-0")
    sysmon.append(str(out), first)
    assert len(first) == 3
    write(ev_dir / "n-1.jsonl", event(5, "restore.done", step=8))     # the sampler dies; the folder has one more event
    again = sysmon.EventFeed(str(ev_dir), "r", sysmon.written_keys(str(out)))
    rows = again.poll("r-sys", 0, "node-0")
    assert [(r["restart_count"], r["restore_step"]) for r in rows] == [(3, 8)]    # only the new one, count is right


def test_a_late_commit_event_is_not_skipped_after_a_newer_train_step(tmp_path):
    p = tmp_path / "n-1.jsonl"
    feed = sysmon.EventFeed(str(tmp_path), "r")
    write(p, event(5, "train.step", step=50, loss=1.0))
    assert feed.poll("r-sys", 0, "node-0") == []                 # a train.step writes no row
    write(p, event(3, "checkpoint.committed", step=40, commit_latency_s=1.0, stall_s=0.1, bytes=10))   # written late
    rows = feed.poll("r-sys", 0, "node-0")
    assert [r["ckpt_step"] for r in rows] == [40]


# --- Team 08's watcher ---------------------------------------------------------------------------------------------

class FakeClickHouse:
    """What watch_jsonl.py needs: INSERTs kept in lists, and its two SELECTs answered (as in Team 08's own tests)."""

    def __init__(self):
        self.metrics, self.batches = [], []

    def __call__(self, sql, data=None):
        if sql.startswith("INSERT INTO metrics_raw"):
            self.metrics.extend(json.loads(ln) for ln in data.decode().splitlines())
            return ""
        if sql.startswith("INSERT INTO ingest_batches"):
            self.batches.append(json.loads(data))
            return ""
        run_id = re.search(r"run_id = '([^']*)'", sql).group(1)
        if "FROM ingest_batches" in sql:
            source = re.search(r"source_file = '([^']*)'", sql).group(1)
            mine = [b for b in self.batches if b["run_id"] == run_id and b["source_file"] == source]
            return f"{max((b['end_offset'] for b in mine), default=0)}\t{sum(b['lines'] for b in mine)}\n"
        if "FROM metrics_raw" in sql:
            pairs = {(r["step"], r["rank"]) for r in self.metrics if r["run_id"] == run_id}
            return "".join(f"{s}\t{r}\n" for s, r in sorted(pairs))
        raise AssertionError(f"unexpected SQL: {sql}")


CH_URL = os.environ.get("CLICKHOUSE_URL", "http://127.0.0.1:8123")


def _live_clickhouse_is_up() -> bool:
    import urllib.request
    try:
        return urllib.request.urlopen(CH_URL + "/ping", timeout=2).read().strip() == b"Ok."
    except Exception:  # noqa: BLE001
        return False


class Backend:
    """Where Team 08's watcher writes: the fake above, or a real ClickHouse on CLICKHOUSE_URL."""

    def __init__(self, kind, run_id):
        self.kind, self.run_id = kind, run_id
        sys.path.insert(0, CH_DIR)
        try:
            import watch_jsonl
            import load_jsonl
        finally:
            sys.path.remove(CH_DIR)
        self.Watcher, self.ch_Exec = watch_jsonl.Watcher, load_jsonl.ch_Exec
        self.fake = FakeClickHouse() if kind == "fake" else None
        if kind == "live":
            watch_jsonl.prepare_schema(CH_URL)                   # metrics_raw and ingest_batches, as the watcher does

    def watcher(self, path):
        if self.fake is not None:
            return self.Watcher(path, run_id=self.run_id, exec_fn=self.fake)
        return self.Watcher(path, run_id=self.run_id, url=CH_URL)

    def rows(self):
        if self.fake is not None:
            return [(r["name"], r["value"]) for r in self.fake.metrics]
        out = self.ch_Exec(f"SELECT name, value FROM metrics_raw WHERE run_id = '{self.run_id}' FORMAT JSONEachRow", url=CH_URL)
        return [(r["name"], r["value"]) for r in map(json.loads, out.splitlines())]

    def cleanup(self):
        if self.kind == "live":
            for table in ("metrics_raw", "ingest_batches"):
                self.ch_Exec(f"ALTER TABLE {table} DELETE WHERE run_id = '{self.run_id}' SETTINGS mutations_sync = 2", url=CH_URL)


@pytest.fixture(params=["fake", "live"])
def backend(request):
    if not os.path.exists(os.path.join(CH_DIR, "watch_jsonl.py")):
        pytest.skip("Team 08's watch_jsonl.py is not in this checkout")
    if request.param == "live" and not _live_clickhouse_is_up():
        pytest.skip(f"no ClickHouse at {CH_URL} (set CLICKHOUSE_URL to run the live variant)")
    import uuid
    b = Backend(request.param, f"sysmon-test-{uuid.uuid4().hex[:8]}-sys")
    yield b
    b.cleanup()


def test_a_watcher_restart_between_a_checkpoint_and_its_restore_drops_nothing(tmp_path, backend):
    """The restore of step 1809 follows the checkpoint of step 1809. Their keys must differ, or a watcher
    that restarts between the two skips the restore row as 'already stored'. Runs on the fake and, when a
    ClickHouse answers on CLICKHOUSE_URL, on the real server."""
    ev_dir, out = tmp_path / "events", tmp_path / "dr-sys.jsonl"
    ev_dir.mkdir()
    rid = backend.run_id
    feed = sysmon.EventFeed(str(ev_dir), "r")
    gpus, host = sysmon.Gpus(FakeNvml(n=1)), sysmon.Host("/", FakePsutil())

    write(ev_dir / "n-1.jsonl", event(1, "checkpoint.committed", step=1809, commit_latency_s=1.0, stall_s=0.1, bytes=10))
    sysmon.append(str(out), sysmon.sample_lines(rid, "node-0", 0, gpus, host, now=1_795_920_100.0))
    sysmon.append(str(out), feed.poll(rid, 0, "node-0"))
    first = backend.watcher(out).poll_once()
    assert first.skipped_lines == 0 and "ckpt_step" in {n for n, _ in backend.rows()}

    # the watcher process restarts here; a new Watcher reads the stored (step, rank) pairs back from ClickHouse
    write(ev_dir / "n-1.jsonl", event(2, "restore.done", step=1809), event(3, "restore.done", step=1809))
    sysmon.append(str(out), sysmon.sample_lines(rid, "node-0", 0, gpus, host, now=1_795_920_110.0))
    sysmon.append(str(out), feed.poll(rid, 0, "node-0"))
    batch = backend.watcher(out).poll_once()
    assert batch.skipped_lines == 0
    got = backend.rows()
    assert sorted(v for n, v in got if n == "restart_count") == [1.0, 2.0]       # both restores of step 1809 arrived
    assert sorted(v for n, v in got if n == "restore_step") == [1809.0, 1809.0]
    assert sorted(v for n, v in got if n == "ckpt_step") == [1809.0]


def test_main_writes_a_run_that_team8_can_load(tmp_path, monkeypatch):
    real_gpus, real_host = sysmon.Gpus, sysmon.Host
    monkeypatch.setattr(sysmon, "Gpus", lambda: real_gpus(FakeNvml()))
    monkeypatch.setattr(sysmon, "Host", lambda path: real_host(path, FakePsutil()))
    out = tmp_path / "x" / "sys.jsonl"
    assert sysmon.main(["--run-id", "dr3", "--out", str(out), "--interval-s", "0.05", "--count", "3"]) == 0
    lines = [json.loads(x) for x in out.read_text().splitlines()]
    assert len(lines) == 3 * 3                                   # 2 GPUs + 1 node, three samples
    assert {x["run_id"] for x in lines} == {"dr3-sys"}
    assert all(isinstance(x["step"], int) and x["step"] > 1_700_000_000 for x in lines)   # the UTC second
    assert team8_parse(lines, "dr3-sys")


# --- the heartbeat (H-25) --------------------------------------------------------------------------------------------

def _patched_main(monkeypatch, nvml=None, psutil=None):
    real_gpus, real_host = sysmon.Gpus, sysmon.Host
    monkeypatch.setattr(sysmon, "Gpus", lambda: real_gpus(nvml if nvml is not None else FakeNvml()))
    monkeypatch.setattr(sysmon, "Host", lambda path: real_host(path, psutil if psutil is not None else FakePsutil()))


def test_the_sampler_leaves_a_heartbeat_next_to_the_events(tmp_path, monkeypatch):
    import socket
    from common import sampler_beat as heartbeat
    monkeypatch.setattr(socket, "gethostname", lambda: "secret-host-42")
    _patched_main(monkeypatch)
    ev_dir = tmp_path / "events"
    ev_dir.mkdir()
    assert sysmon.main(["--run-id", "r", "--out", str(tmp_path / "sys.jsonl"), "--events", str(ev_dir),
                        "--interval-s", "0.05", "--count", "2"]) == 0
    assert sorted(os.listdir(ev_dir)) == ["sysmon-r-node-0.alive"]          # one file, replaced each cycle, no .tmp left
    (b,) = heartbeat.read_beats(str(ev_dir))
    assert (b["run_id"], b["node_id"], b["gpus"], b["errors"]) == ("r", "node-0", 2, 0)
    assert b["interval_s"] == 0.05 and abs(b["t"] - __import__("time").time()) < 5
    assert "secret-host-42" not in (ev_dir / "sysmon-r-node-0.alive").read_text()


def test_the_heartbeat_follows_beat_dir_and_is_off_without_a_folder(tmp_path, monkeypatch):
    from common import sampler_beat as heartbeat
    _patched_main(monkeypatch)
    monkeypatch.delenv("V5_EVENTS_DIR", raising=False)
    beats = tmp_path / "beats"
    assert sysmon.main(["--run-id", "r", "--out", str(tmp_path / "a.jsonl"), "--beat-dir", str(beats),
                        "--interval-s", "0.05", "--count", "1"]) == 0
    assert len(heartbeat.read_beats(str(beats))) == 1
    assert sysmon.main(["--run-id", "r", "--out", str(tmp_path / "b.jsonl"), "--interval-s", "0.05", "--count", "1"]) == 0
    assert sorted(p.name for p in tmp_path.iterdir() if p.is_dir()) == ["beats"]   # nothing else was created


def test_a_cycle_without_a_sample_is_not_a_sign_of_life(tmp_path, monkeypatch):
    from common import sampler_beat as heartbeat
    _patched_main(monkeypatch, nvml=FakeNvml(n=0))                            # no GPUs
    ev_dir = tmp_path / "events"
    ev_dir.mkdir()

    class NoHost:                                                             # and no CPU, disk or network reads
        def read(self): return {}

    monkeypatch.setattr(sysmon, "Host", lambda path: NoHost())
    assert sysmon.main(["--run-id", "r", "--out", str(tmp_path / "sys.jsonl"), "--events", str(ev_dir),
                        "--interval-s", "0.05", "--count", "2"]) == 0
    assert heartbeat.read_beats(str(ev_dir)) == []                            # nothing was sampled, so nothing says "alive"


def test_a_failing_cycle_writes_no_heartbeat_and_is_counted(tmp_path, monkeypatch):
    from common import sampler_beat as heartbeat
    _patched_main(monkeypatch)
    real = sysmon.sample_lines
    calls = {"n": 0}

    def flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("nvml hiccup")
        return real(*a, **k)

    monkeypatch.setattr(sysmon, "sample_lines", flaky)
    ev_dir = tmp_path / "events"
    ev_dir.mkdir()
    assert sysmon.main(["--run-id", "r", "--out", str(tmp_path / "sys.jsonl"), "--events", str(ev_dir),
                        "--interval-s", "0.05", "--count", "3"]) == 0       # the loop kept going
    (b,) = heartbeat.read_beats(str(ev_dir))
    assert b["errors"] == 1                                                  # the failed cycle is on the next beat


def test_the_heartbeat_does_not_disturb_the_event_rows(tmp_path, monkeypatch):
    """The sampler reads its own events folder; the heartbeat in it must not be taken for an event."""
    _patched_main(monkeypatch)
    ev_dir = tmp_path / "events"
    ev_dir.mkdir()
    write(ev_dir / "n-1.jsonl", event(1, "restore.done", step=5))
    out = tmp_path / "sys.jsonl"
    assert sysmon.main(["--run-id", "r", "--out", str(out), "--events", str(ev_dir), "--interval-s", "0.05", "--count", "3"]) == 0
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert [r["restore_step"] for r in rows if "restart_count" in r] == [5]  # one restore row, however many cycles ran
