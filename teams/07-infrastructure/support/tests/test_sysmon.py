"""The dashboard feed (metrics/sysmon.py): what it writes, and that Team 08's own parser reads it.

In simple words: the sampler must write every number TSAI asked for, leave out what it cannot read (never 0),
survive a restart without writing the same checkpoint row twice, and write lines that Team 08's
`load_jsonl.py` turns into the rows the dashboard reads.
"""
import importlib.util
import json
import os
import sys
import types

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SUB = os.path.join(HERE, "..", "..")
sys.path.insert(0, SUB)
from common.events import SCHEMA  # noqa: E402
from metrics import sysmon  # noqa: E402

LOADER = os.path.join(SUB, "..", "08-monitoring", "clickhouse", "load_jsonl.py")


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
    """Two GPUs. `bad` names a counter that raises, as an unsupported one does."""
    NVML_TEMPERATURE_GPU, NVML_CLOCK_SM, NVML_CLOCK_MEM = 0, 1, 2

    def __init__(self, n=2, bad=()):
        self.n, self.bad = n, set(bad)

    def _chk(self, what):
        if what in self.bad:
            raise RuntimeError(what)

    def nvmlDeviceGetCount(self): return self.n
    def nvmlDeviceGetHandleByIndex(self, i): return i
    def nvmlDeviceGetName(self, h): return b"Fake GPU"
    def nvmlDeviceGetUUID(self, h): return f"GPU-{h}"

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
    return sysmon.sample_lines("r-sys", "node-a", base, gpus, host, now=1_700_000_000.0)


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


# --- checkpoint and restart rows -----------------------------------------------------------------------------------

def ev(t, event, **f):
    return {"schema": SCHEMA, "time": f"2026-11-29T10:00:{t:06.3f}Z", "host": "n", "run_id": "r", "event": event, **f}


def write(path, *events, torn=""):
    with open(path, "a") as f:
        for e in events:
            f.write(json.dumps(e) + "\n")
        f.write(torn)


def test_checkpoint_row_has_duration_size_step_and_the_loss_at_that_step(tmp_path):
    p = tmp_path / "n-1.jsonl"
    write(p, ev(1, "train.step", step=10, loss=2.5), ev(2, "train.step", step=20, loss=2.0),
          ev(3, "train.step", step=30, loss=1.5),
          ev(4, "checkpoint.committed", step=25, commit_latency_s=3.2, stall_s=0.4, bytes=123456))
    rows = sysmon.EventFeed(str(tmp_path)).poll("r-sys", 0, "n")
    assert len(rows) == 1
    r = rows[0]
    assert (r["ckpt_step"], r["ckpt_duration_s"], r["ckpt_stall_s"], r["ckpt_bytes"]) == (25, 3.2, 0.4, 123456)
    assert (r["ckpt_loss"], r["ckpt_loss_step"]) == (2.0, 20)    # nearest logged step at or before 25, named
    assert r["step"] == 25 and r["timestamp"].endswith("Z")
    stored = {x["name"]: x["value"] for x in team8_parse(rows)}
    assert stored["ckpt_bytes"] == 123456 and stored["ckpt_duration_s"] == 3.2


def test_restart_count_counts_restores(tmp_path):
    p = tmp_path / "n-1.jsonl"
    write(p, ev(1, "restore.done", step=50), ev(2, "train.step", step=60, loss=1.0), ev(3, "restore.done", step=90))
    rows = sysmon.EventFeed(str(tmp_path)).poll("r-sys", 0, "n")
    assert [(r["restart_count"], r["restore_step"]) for r in rows] == [(1, 50), (2, 90)]


def test_torn_and_half_lines_are_handled(tmp_path):
    p = tmp_path / "n-1.jsonl"
    write(p, ev(1, "restore.done", step=5), torn='{"schema": "v5-event/1", "time": "2026-11-2')   # no newline
    feed = sysmon.EventFeed(str(tmp_path))
    assert len(feed.poll("r-sys", 0, "n")) == 1
    assert feed.poll("r-sys", 0, "n") == []                      # the half line is waited for, not parsed
    with open(p, "a") as f:
        f.write('9T10:00:09.000Z", "event": "restore.done", "step": 7}\n')                      # now it is whole
    assert [r["restore_step"] for r in feed.poll("r-sys", 0, "n")] == [7]


def test_restart_of_the_sampler_does_not_repeat_rows_but_keeps_the_count(tmp_path):
    ev_dir, out = tmp_path / "events", tmp_path / "sys.jsonl"
    ev_dir.mkdir()
    write(ev_dir / "n-1.jsonl", ev(1, "restore.done", step=5),
          ev(2, "checkpoint.committed", step=8, commit_latency_s=1.0, stall_s=0.1, bytes=10))
    first = sysmon.EventFeed(str(ev_dir)).poll("r-sys", 0, "n")
    sysmon.append(str(out), first)
    # the sampler dies and starts again; the events folder has one more event
    write(ev_dir / "n-1.jsonl", ev(5, "restore.done", step=8))
    again = sysmon.EventFeed(str(ev_dir), sysmon.last_watermark(str(out)))
    rows = again.poll("r-sys", 0, "n")
    assert [(r["restart_count"], r["restore_step"]) for r in rows] == [(2, 8)]   # only the new one, count is right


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
