"""Load a G8 file into a local ClickHouse with Team 08's loader and run the real panel SQL on it.

    python3 -I teams/08-monitoring/jobs/2026-12-14-g8-panel-names/panels_on_clickhouse.py . \
        out/t08-g8-replay/g8/metrics.jsonl dryrun2-1234-g8

Needs a ClickHouse server on 127.0.0.1:8123 (the one Team 08's tests use). A G8 file argument of "-" means the run
is already loaded (for example by clickhouse/watch_jsonl.py), and nothing is loaded here. A fourth argument names a run already
loaded from the trainer's own metrics.jsonl; each panel's values are then compared with it.
Prints, for private panels 37, 44, 45 and 46 (grafana/private_v1.json), the rows with a value, and the first point of
the public training-loss chart (public-page/exporter.py chart_query).
"""
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

t0 = time.perf_counter()
repo, g8, run = Path(sys.argv[1]).resolve(), sys.argv[2], sys.argv[3]
team8 = repo / "teams" / "08-monitoring"
sys.path[:0] = [str(team8 / "clickhouse"), str(team8 / "public-page")]
from load_jsonl import load_source  # noqa: E402
import exporter  # noqa: E402
import queries  # noqa: E402


def ch(sql):
    url = "http://127.0.0.1:8123/?" + urllib.parse.urlencode({"query": sql})
    with urllib.request.urlopen(urllib.request.Request(url, data=b"", method="POST"), timeout=60) as r:
        return r.read().decode("utf-8")


loaded = {"metric_rows": "already"} if g8 == "-" else load_source(str(Path(g8).resolve()), run_id_override=run)
t1 = time.perf_counter()
panels = {}
def walk(ps):
    for p in ps:
        panels[p.get("id")] = p
        walk(p.get("panels", []))
walk(json.loads((team8 / "grafana" / "private_v1.json").read_text())["panels"])
print(f"run {run}: loaded by the watcher" if g8 == "-" else
      f"run {run}: {loaded.get('metric_rows', loaded.get('rows', '?'))} metric rows loaded")


def panel(pid, run_id):
    sql = panels[pid]["targets"][0]["rawSql"].replace("$run", "'" + run_id + "'")
    rows = [json.loads(line) for line in ch(sql + " FORMAT JSONEachRow").splitlines()]
    return {(int(r["step"]), r["series"].split(" ", 1)[1]): r["value"] for r in rows}


other = sys.argv[4] if len(sys.argv) > 4 else None
for pid in (37, 44, 45, 46):
    got = panel(pid, run)
    line = (f"panel {pid} {panels[pid]['title']!r}: {len(got)} rows, "
            f"{sum(v is not None for v in got.values())} with a value")
    if other:
        ref = panel(pid, other)
        equal = sum(ref[k] is not None and got.get(k) == ref[k] for k in ref)
        line += f"; equal to {other} at {equal} of {len(ref)} (step, series) points"
    print(line)
def public_loss(run_id):
    chart = exporter.chart_query("training_loss", queries.QUERIES["training_loss"])
    rows = ch(chart.replace("{run:String}", "'" + run_id + "'") + " FORMAT JSONEachRow").splitlines()
    return [(int(r["step"]), float(r["value"])) for r in map(json.loads, rows)]


points = public_loss(run)
line = f"public training loss: {len(points)} points, first (step, value) = ({points[0][0]}, {points[0][1]:.4f})"
if other:
    line += f"; against {other}: same points {public_loss(other) == points}"
print(line)
print(f"time: load {t1 - t0:.2f} s, queries {time.perf_counter() - t1:.2f} s")
