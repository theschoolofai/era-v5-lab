"""The sampler's beat: one small file per node that says "my last system sample was at <time>" (H-25).

In simple words: `metrics/sysmon.py` writes a system sample every 10 s. If it dies, nothing says so: the
dashboard just stops moving. So after every sample it overwrites one tiny file with the time of that sample.
`metrics/watch.py` (live) and `metrics/evaluate.py` (report) read these files and raise H-25 when a node's file
is older than 3 x its own interval while a job is running.

Not to be confused with `common/heartbeat.py` (#1080): that is the trainer's outside heartbeat, which `ckpt/supervisor.py`
uses to SIGKILL a hung trainer. This one is the system sampler's, and it only raises an alert (H-25).

Why a file and not an event line (`common/events.py`):
- Team 08's `load_run_events.py` stores every event line it does not know as an `other` row. A heartbeat event every
  10 s would add about 8,600 rows per node per day for nothing. It only reads `*.jsonl`, so a `.alive` file never
  reaches it. `read_all()` in `events.py` also reads only `*.jsonl`.
- The file name and content carry `node-<index>`, never the real host name.
- The file lives in the events folder, so whatever ships that folder to the controller ships the heartbeat too.

The file is replaced atomically (write a `.tmp` file next to it, then `os.replace`), so a reader sees the old or
the new content, never half of it. Its `time` is the writer's own clock, not the file's modification time, so a
sync that touches the file does not make a dead sampler look alive.

    <events dir>/sysmon-<run>-<node>.alive     {"schema": "v5-sysmon-beat/1", "run_id": "dryrun5",
                                                "node_id": "node-0", "time": "2026-11-30T14:05:57.123Z",
                                                "interval_s": 10.0, "gpus": 1, "errors": 0}
"""
import json
import os
import re

from common.events import parse_time, utc_now

SCHEMA = "v5-sysmon-beat/1"
SUFFIX = ".alive"


def _safe(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", str(text)) or "_"


def beat_path(directory: str, run_id: str, node_id: str) -> str:
    return os.path.join(directory, f"sysmon-{_safe(run_id)}-{_safe(node_id)}{SUFFIX}")


def write_beat(directory: str, run_id: str, node_id: str, interval_s: float, gpus: int = 0, errors: int = 0) -> str:
    """Replace this node's heartbeat file; returns its path. The caller guards errors (a heartbeat must not stop sampling)."""
    os.makedirs(directory, exist_ok=True)
    rec = {"schema": SCHEMA, "run_id": run_id, "node_id": node_id, "time": utc_now(),
           "interval_s": float(interval_s), "gpus": int(gpus), "errors": int(errors)}
    path = beat_path(directory, run_id, node_id)
    tmp = f"{path}.{os.getpid()}.tmp"                       # not `.alive`: a reader never picks up a half-written file
    with open(tmp, "w") as f:
        f.write(json.dumps(rec) + "\n")
    os.replace(tmp, path)
    return path


def read_beats(directory) -> list:
    """Every readable heartbeat in the folder, each with `t` (epoch seconds). A missing folder or a bad file is skipped."""
    out = []
    try:
        names = sorted(n for n in os.listdir(directory) if n.endswith(SUFFIX))
    except (OSError, TypeError):
        return out
    for name in names:
        try:
            with open(os.path.join(directory, name)) as f:
                rec = json.loads(f.read())
            if rec.get("schema") != SCHEMA:
                continue
            rec["t"] = parse_time(rec["time"])
            rec["interval_s"] = float(rec["interval_s"])
            if rec["interval_s"] <= 0:
                continue
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
        out.append(rec)
    return out
