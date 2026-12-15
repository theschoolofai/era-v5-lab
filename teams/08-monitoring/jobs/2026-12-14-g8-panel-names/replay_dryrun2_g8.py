"""Replay Team 05's dry run 2 record through the G8 adapter and Team 08's ClickHouse parser (no server needed).

    python3 -I teams/08-monitoring/jobs/2026-12-14-g8-panel-names/replay_dryrun2_g8.py . out/t08-g8-replay

Writes out/t08-g8-replay/g8/metrics.jsonl with metrics_logger/g5_adapter.py exactly as train_week2.py --logger-factory does
(one write per row), parses it with clickhouse/load_jsonl.py's parse_source(), and counts the metrics_raw rows of
the names private panels 37, 44, 45 and 46 read.
"""
import json
import sys
import time
from pathlib import Path

t0 = time.perf_counter()
repo, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
team8 = repo / "teams" / "08-monitoring"
sys.path[:0] = [str(team8 / "metrics_logger"), str(team8 / "clickhouse")]
from g5_adapter import make_writer  # noqa: E402
from load_jsonl import parse_source  # noqa: E402

source = repo / "teams" / "05-architecture" / "results" / "dryrun2-1234" / "metrics.jsonl"
rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
writer = make_writer(out)
for row in rows:
    writer.write(row)
writer.close()
t1 = time.perf_counter()
g8 = out / "g8" / "metrics.jsonl"
parsed = parse_source(str(g8), run_id_override="dryrun2-1234-g8")
t2 = time.perf_counter()
ch = [r for r in parsed["rows"] if isinstance(r, dict)] if "rows" in parsed else parsed.get("metrics_raw_rows", [])

PANELS = {
    "44 and 37: training bits per byte": lambda n: n in ("train/ce_loss", "train/utf8_bytes", "train/scored_tokens"),
    "45: validation BPB by slice": lambda n: n.startswith("val/slices/"),
    "46: three groups": lambda n: n.startswith("val/groups/") or n == "val/three_group_bpb",
}
want = {k: sum(1 for r in rows for n in r if f(n)) for k, f in PANELS.items()}
got = {k: sum(1 for r in ch if f(r["name"])) for k, f in PANELS.items()}
print(f"source: {source.relative_to(repo)}, {len(rows)} rows, {sum(1 for r in rows if 'val/nll_nats' in r)} with evaluation")
print(f"g8 file: {sum(1 for _ in g8.open())} lines; ClickHouse rows parsed: {len(ch)}")
print(f"{'panel':38} {'trainer values':>15} {'metrics_raw rows':>17}")
for k in PANELS:
    print(f"{k:38} {want[k]:>15} {got[k]:>17}")
print(f"time: adapter {t1 - t0:.2f} s, parse {t2 - t1:.2f} s, total {t2 - t0:.2f} s")
