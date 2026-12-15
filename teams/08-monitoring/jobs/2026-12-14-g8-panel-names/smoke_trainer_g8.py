"""Run Team 05's trainer (train_week2.py --smoke, CPU, the tiny model of its own tests) with
--logger-factory g5_adapter:make_writer, on held-out documents in all 15 slices, then compare the trainer's own
metrics.jsonl with the G8 file it wrote at the same time.

Usage, from the repo root: python3 -I teams/08-monitoring/jobs/2026-12-14-g8-panel-names/smoke_trainer_g8.py . out/t08-smoke [steps]
(steps: training steps, default 3)

Prints, for each name private panels 37 and 44 to 46 read, how many of the trainer's values the G8 file has (same
step, same value), and the step-0 row's training placeholder and evaluation names.
"""

import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

t0 = time.perf_counter()
repo, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
steps = sys.argv[3] if len(sys.argv) > 3 else "3"
team5, team8 = repo / "teams" / "05-architecture", repo / "teams" / "08-monitoring"
sys.path[:0] = [str(team5 / "harness"), str(team5 / "tests"), str(team8 / "metrics_logger"), str(team8 / "clickhouse")]
from test_week2_model import fixture  # noqa: E402  (the tiny model of Team 05's own tests)
import train_week2  # noqa: E402
from week2.scoring import INDIC  # noqa: E402
from load_jsonl import parse_source  # noqa: E402

SLICES = ("en", "code", "math", "sci", *INDIC)
PANEL_NAMES = re.compile(r"train/(ce_loss|scored_tokens|utf8_bytes)|val/slices/[^/]+/(bpb|nll_nats|utf8_bytes|scored_tokens)"
                         r"|val/groups/(english_bpb|code_bpb|indic_mean_bpb)|val/three_group_bpb")

out.mkdir(parents=True, exist_ok=True)
data = out / "data"
data.mkdir(exist_ok=True)
(data / "train.jsonl").write_text('{"text":"abcdefgh"}\n', encoding="utf8")
docs = [{"id": f"doc-{name}", "text": "".join(chr(ord("a") + (i + j) % 26) for j in range(12))}
        for i, name in enumerate(SLICES)]
(data / "val.jsonl").write_text("".join(json.dumps(d) + "\n" for d in docs), encoding="utf8")
(data / "val_sources.jsonl").write_text("".join(
    json.dumps({"id": d["id"], "text_sha256": hashlib.sha256(d["text"].encode("utf8")).hexdigest(), "slice": name}) + "\n"
    for d, name in zip(docs, SLICES)), encoding="utf8")

cfg, byte_rows, _ = fixture()
cfg["model"]["ke_max_pos"] = byte_rows.shape[1]
artifacts = SimpleNamespace(
    bytes=byte_rows, lengths=np.ones(len(byte_rows), dtype=np.int16), pos_dim=byte_rows.shape[1], bos_id=0, pad_id=1,
    normalize_input=False, encode=lambda text: [ord(char) - ord("a") + 2 for char in text], identity=lambda: {},
)
run = out / "run"
argv = ["train_week2.py", "--config", "fixture.yaml", "--tokenizer", "fixture.json", "--byte-table", "fixture.npz",
        "--train-data", str(data / "train.jsonl"), "--heldout-data", str(data / "val.jsonl"),
        "--heldout-sources", str(data / "val_sources.jsonl"), "--eval-batch-tokens", "64",
        "--smoke", "--smoke-steps", steps, "--smoke-batch-size", "1", "--run-id", "smoke-g8",
        "--logger-factory", "g5_adapter:make_writer", "--out", str(run)]
with (patch.object(sys, "argv", argv), patch.object(train_week2, "load_runtime", return_value=cfg),
      patch.object(train_week2, "Artifacts", return_value=artifacts)):
    train_week2.main()
t1 = time.perf_counter()

g5 = [json.loads(line) for line in (run / "metrics.jsonl").read_text(encoding="utf8").splitlines()]
g8 = [json.loads(line) for line in (run / "g8" / "metrics.jsonl").read_text(encoding="utf8").splitlines()]
g8_by_step = {}
for row in g8:
    g8_by_step.setdefault(row["step"], {}).update(row)
names = sorted({k for row in g5 for k in row if PANEL_NAMES.fullmatch(k)})
print(f"trainer: {len(g5)} rows in metrics.jsonl, steps {[r['step'] for r in g5]}; G8 file: {len(g8)} lines")
print(f"names panels 37 and 44 to 46 read, in the trainer's file: {len(names)} "
      f"({sum(n.startswith('val/slices/') for n in names)} per slice, {sum(n.startswith('val/groups/') for n in names)} "
      f"groups, {sum(n.startswith('train/') for n in names)} training, three_group {'val/three_group_bpb' in names})")
total = equal = 0
for row in g5:
    for name in names:
        if name in row:
            total += 1
            other = g8_by_step.get(row["step"], {}).get(name)
            equal += other is not None and math.isclose(other, row[name], rel_tol=0, abs_tol=0)
print(f"trainer values of those names: {total}; in the G8 file at the same step with the same value: {equal}")
step0 = g8_by_step.get(0, {})
print(f"G8 step-0 row: loss_ntp {step0.get('loss_ntp')}, tokens_per_second {step0.get('tokens_per_second')}, "
      f"evaluation names {sorted(k for k in step0 if k in ('validation_loss', 'validation_bpb'))}")
parsed = parse_source(str(run / "g8" / "metrics.jsonl"), run_id_override="smoke-g8")
rows = [r for r in parsed["rows"] if isinstance(r, dict)] if "rows" in parsed else parsed.get("metrics_raw_rows", [])
print(f"ClickHouse rows parsed from the G8 file: {len(rows)}, of them panel names: "
      f"{sum(bool(PANEL_NAMES.fullmatch(r['name'])) for r in rows)}")
print(f"time: trainer {t1 - t0:.2f} s, compare and parse {time.perf_counter() - t1:.2f} s")
