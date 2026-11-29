"""Dashboard feed: system metrics every 10 s, per node and per GPU, for Team 08's dashboard (TSAI task 3).

In simple words: this small process runs next to the trainer on each node. Every 10 seconds it writes what the
machine is doing (GPUs busy? how hot? disk filling? network moving?) to a JSONL file. Team 08's
`clickhouse/watch_jsonl.py` tails that file into ClickHouse, and Grafana draws it. It also copies the numbers
the checkpointer already reports (how long a save took, how big it was, the loss at that step) and counts the
restarts, so the dashboard has everything in one place.

Lines are in the shapes Team 08's `clickhouse/load_jsonl.py` already parses, so Team 08 needs no new parser:

    GPU, one line per GPU (the G6 `gpu_sample` shape; memory in MiB, Team 08 converts to bytes)
      {"event": "gpu_sample", "gpu": {"index": 0, ...},
       "metrics": {"gpu_util_pct", "mem_used_mib", "mem_total_mib", "power_w", "temp_c",
                   "sm_clock_mhz", "mem_clock_mhz"}}
    Node, one line per sample (a wide line: every number key becomes one metric)
      cpu_count, cpu_freq_mhz, cpu_percent, disk_free_bytes, disk_used_bytes, disk_total_bytes,
      net_rx_bytes_per_s, net_tx_bytes_per_s
    Checkpoint, one line per `checkpoint.committed` event (time = when the commit finished, step = its step)
      ckpt_step, ckpt_duration_s (commit latency), ckpt_stall_s (training paused), ckpt_bytes, ckpt_loss,
      ckpt_loss_step (the step of the loss; `train.step` is logged every 10 steps)
    Restart, one line per `restore.done` event
      restart_count (restarts so far in this events folder), restore_step

Why a separate run id (default `<run>-sys`): `watch_jsonl.py` skips a line whose (step, rank) is already stored
for the run. Ten-second samples would collide with training steps, so they get their own run. `step` of a
system sample is the UTC second, which grows across restarts of this process and never repeats.

`rank` of every line is `node_index * gpus_per_node + local gpu index` for GPU lines and `node_index *
gpus_per_node` for node lines (one node today: node_index 0).

A missing value is left out, never written as 0 (a VM without a CPU frequency has no `cpu_freq_mhz`). Monitoring
must not stop training: every read is guarded, and this process only ever appends to its own file.

    python metrics/sysmon.py --run-id dryrun3 --out /var/log/v5/sys/dryrun3-gpu1.jsonl \\
        --events /var/log/v5/events --disk-path /nvme --interval-s 10
    python teams/08-monitoring/clickhouse/watch_jsonl.py /var/log/v5/sys/dryrun3-gpu1.jsonl --poll 2
"""
import argparse
import json
import os
import signal
import socket
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from common.events import SCHEMA, parse_time, utc_now  # noqa: E402

LOSS_HISTORY = 2000          # train.step events kept to find the loss at a checkpoint step


def _num(x):
    """A finite float, or None (missing is never 0)."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if v == v and v not in (float("inf"), float("-inf")) else None


def _clean(d: dict) -> dict:
    return {k: v for k, v in ((k, _num(v)) for k, v in d.items()) if v is not None}


def _iso(t: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(t)) + f".{int((t % 1) * 1000):03d}Z"


# --- GPUs -----------------------------------------------------------------------------------------------------

class Gpus:
    """NVML readings per GPU. `nvml` is a pynvml-like module, already started (tests pass a fake)."""

    def __init__(self, nvml=None):
        self.nvml, self.handles, self.info = None, [], []
        if nvml is None:
            try:
                import pynvml
                pynvml.nvmlInit()
                nvml = pynvml
            except Exception:  # noqa: BLE001 - no pynvml, no driver: a CPU-only node has no GPU lines
                return
        self.nvml = nvml
        try:
            for i in range(nvml.nvmlDeviceGetCount()):
                h = nvml.nvmlDeviceGetHandleByIndex(i)
                self.handles.append(h)
                self.info.append({"index": i, "name": _text(nvml.nvmlDeviceGetName(h)),
                                  "uuid": _text(nvml.nvmlDeviceGetUUID(h))})
        except Exception:  # noqa: BLE001
            self.handles, self.info = [], []

    def read(self) -> list:
        """[(gpu info dict, metrics dict)], one per GPU. A failed read leaves that metric out."""
        n, out = self.nvml, []
        for h, info in zip(self.handles, self.info):
            m = {}
            for name, fn in (
                ("gpu_util_pct", lambda: n.nvmlDeviceGetUtilizationRates(h).gpu),
                ("mem_used_mib", lambda: n.nvmlDeviceGetMemoryInfo(h).used / 1048576),
                ("mem_total_mib", lambda: n.nvmlDeviceGetMemoryInfo(h).total / 1048576),
                ("power_w", lambda: n.nvmlDeviceGetPowerUsage(h) / 1000.0),
                ("temp_c", lambda: n.nvmlDeviceGetTemperature(h, getattr(n, "NVML_TEMPERATURE_GPU", 0))),
                ("sm_clock_mhz", lambda: n.nvmlDeviceGetClockInfo(h, getattr(n, "NVML_CLOCK_SM", 1))),
                ("mem_clock_mhz", lambda: n.nvmlDeviceGetClockInfo(h, getattr(n, "NVML_CLOCK_MEM", 2))),
            ):
                try:
                    m[name] = fn()
                except Exception:  # noqa: BLE001 - one unsupported counter must not hide the others
                    pass
            out.append((info, _clean(m)))
        return out


def _text(x):
    return x.decode() if isinstance(x, bytes) else str(x)


# --- the node ---------------------------------------------------------------------------------------------------

class Host:
    """CPU, disk and network of this node. `psutil` is injectable for tests."""

    def __init__(self, disk_path="/", psutil=None):
        if psutil is None:
            import psutil
        self.ps, self.disk_path = psutil, disk_path
        self.ps.cpu_percent(interval=None)                 # the first call has no previous reading
        self._net, self._net_t = self._net_totals(), time.monotonic()

    def _net_totals(self):
        try:
            nics = self.ps.net_io_counters(pernic=True)
            rx = sum(c.bytes_recv for k, c in nics.items() if k != "lo")
            tx = sum(c.bytes_sent for k, c in nics.items() if k != "lo")
            return rx, tx
        except Exception:  # noqa: BLE001
            return None

    def read(self) -> dict:
        m = {}
        try:
            m["cpu_count"] = self.ps.cpu_count(logical=True)
            m["cpu_percent"] = self.ps.cpu_percent(interval=None)
            f = self.ps.cpu_freq()
            if f is not None:
                m["cpu_freq_mhz"] = f.current
        except Exception:  # noqa: BLE001
            pass
        try:
            d = self.ps.disk_usage(self.disk_path)
            m.update(disk_free_bytes=d.free, disk_used_bytes=d.used, disk_total_bytes=d.total)
        except Exception:  # noqa: BLE001
            pass
        now, tot = time.monotonic(), self._net_totals()
        if tot is not None and self._net is not None and now > self._net_t:
            dt = now - self._net_t
            m["net_rx_bytes_per_s"] = max(tot[0] - self._net[0], 0) / dt      # a counter reset reads as 0, not negative
            m["net_tx_bytes_per_s"] = max(tot[1] - self._net[1], 0) / dt
        self._net, self._net_t = tot, now
        return _clean(m)


# --- the checkpoint and restart numbers, from Team 07's own events ------------------------------------------------

class EventFeed:
    """Reads the v5-event lines in a folder and returns the new checkpoint / restart rows.

    Safe to restart: `watermark` is the time of the last event already written to the output file, and events
    at or before it are read (to rebuild the restart count and the loss history) but not written again.
    """

    def __init__(self, events_dir, watermark=0.0):
        self.dir, self.watermark = events_dir, watermark
        self.offsets, self.losses, self.restarts = {}, {}, 0

    def _new_events(self) -> list:
        out = []
        try:
            names = sorted(n for n in os.listdir(self.dir) if n.endswith(".jsonl"))
        except OSError:
            return out
        for name in names:
            path = os.path.join(self.dir, name)
            try:
                with open(path, "rb") as f:
                    f.seek(self.offsets.get(path, 0))
                    chunk = f.read()
            except OSError:
                continue
            cut = chunk.rfind(b"\n")
            if cut < 0:
                continue                                    # only a half-written line so far
            self.offsets[path] = self.offsets.get(path, 0) + cut + 1
            for line in chunk[:cut + 1].splitlines():
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue                                # a torn line from a killed process
                if isinstance(rec, dict) and rec.get("schema") == SCHEMA and "time" in rec:
                    out.append(rec)
        return sorted(out, key=lambda r: r["time"])

    def poll(self, run_id, rank, node_id) -> list:
        rows = []
        for e in self._new_events():
            try:
                t = parse_time(e["time"])
            except (ValueError, TypeError):
                continue
            ev, step = e.get("event"), e.get("step")
            if ev == "train.step" and isinstance(step, int):
                self.losses[step] = _num(e.get("loss"))
                if len(self.losses) > LOSS_HISTORY:
                    del self.losses[min(self.losses)]
            elif ev == "restore.done":
                self.restarts += 1
                if t > self.watermark:
                    rows.append(self._line(run_id, rank, node_id, t, step, restart_count=self.restarts,
                                           restore_step=step))
            elif ev == "checkpoint.committed" and isinstance(step, int):
                if t > self.watermark:
                    before = [s for s in self.losses if s <= step and self.losses[s] is not None]
                    ls = max(before) if before else None
                    rows.append(self._line(run_id, rank, node_id, t, step, ckpt_step=step,
                                           ckpt_duration_s=e.get("commit_latency_s"),
                                           ckpt_stall_s=e.get("stall_s"), ckpt_bytes=e.get("bytes"),
                                           ckpt_loss=self.losses[ls] if ls is not None else None,
                                           ckpt_loss_step=ls))
            else:
                continue
            self.watermark = max(self.watermark, t)
        return rows

    @staticmethod
    def _line(run_id, rank, node_id, t, step, **metrics):
        return {"schema_version": 1, "event": "node_sample", "timestamp": _iso(t), "run_id": run_id,
                "node_id": node_id, "rank": rank, "step": step if isinstance(step, int) else int(t),
                **_clean(metrics)}


def last_watermark(path) -> float:
    """Time of the newest checkpoint / restart line already in the output file (0 if none)."""
    best = 0.0
    try:
        with open(path) as f:
            for line in f:
                if '"ckpt_step"' in line or '"restart_count"' in line:
                    try:
                        best = max(best, parse_time(json.loads(line)["timestamp"]))
                    except (ValueError, KeyError, TypeError):
                        pass
    except OSError:
        pass
    return best


# --- the sampler --------------------------------------------------------------------------------------------------

def sample_lines(run_id, node_id, rank_base, gpus: Gpus, host: Host, now=None) -> list:
    """The JSON lines for one sample: one per GPU and one for the node."""
    now = time.time() if now is None else now
    ts, step = _iso(now), int(now)
    lines = []
    for info, m in gpus.read():
        lines.append({"schema_version": 1, "event": "gpu_sample", "timestamp": ts, "run_id": run_id,
                      "node_id": node_id, "gpu": {**info, "index": rank_base + info["index"]},
                      "step": step, "metrics": m, "slowdown_flags": []})
    hm = host.read()
    if hm:
        lines.append({"schema_version": 1, "event": "node_sample", "timestamp": ts, "run_id": run_id,
                      "node_id": node_id, "rank": rank_base, "step": step, **hm})
    return lines


def append(path, lines):
    if not lines:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a") as f:
        f.write("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in lines))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-id", default=os.environ.get("RUN_ID", "local"), help="the training run id")
    ap.add_argument("--sys-run-id", help="run id of the system rows (default <run-id>-sys)")
    ap.add_argument("--out", required=True, help="JSONL file to append to (the file Team 08's watch_jsonl.py tails)")
    ap.add_argument("--events", default=os.environ.get("V5_EVENTS_DIR"),
                    help="folder of v5-event lines: adds checkpoint and restart rows")
    ap.add_argument("--disk-path", default="/", help="the disk to report, e.g. the checkpoint NVMe")
    ap.add_argument("--interval-s", type=float, default=10.0)
    ap.add_argument("--node-index", type=int, default=0)
    ap.add_argument("--gpus-per-node", type=int, default=8)
    ap.add_argument("--count", type=int, default=0, help="stop after this many samples (0 = until a signal)")
    a = ap.parse_args(argv)

    run_id = a.sys_run_id or f"{a.run_id}-sys"
    node_id, base = socket.gethostname(), a.node_index * a.gpus_per_node
    gpus, host = Gpus(), Host(a.disk_path)
    feed = EventFeed(a.events, last_watermark(a.out)) if a.events else None
    stop = {"now": False}
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.update(now=True))
    print(f"sysmon: run_id={run_id} out={a.out} gpus={len(gpus.handles)} every {a.interval_s}s", flush=True)

    n, nxt = 0, time.monotonic() + a.interval_s
    while not stop["now"]:
        # an absolute schedule: a slow read does not shift every later sample
        while not stop["now"] and time.monotonic() < nxt:
            time.sleep(min(0.2, max(nxt - time.monotonic(), 0)))
        if stop["now"]:
            break
        nxt += a.interval_s
        try:
            lines = sample_lines(run_id, node_id, base, gpus, host)
            if feed:
                lines += feed.poll(run_id, base, node_id)
            append(a.out, lines)
        except Exception as e:  # noqa: BLE001 - a monitoring failure must never reach the trainer
            print(f"sysmon: sample skipped: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        n += 1
        if a.count and n >= a.count:
            break
    return 0


if __name__ == "__main__":
    sys.exit(main())
