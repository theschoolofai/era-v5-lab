"""Private panels for Team 05's activation size and batch wait (M6; trainer side in #1958).

Team 05's `train_week2.py` writes `perf/batch_fetch_ms` on every training row and, on the steps that sample expert
load (`--expert-load-every`), `act/absmax_layer_<i>` and `act/rms_layer_<i>` for each block. These tests check the
JSON statically, as the other private-panel tests do: the panels exist in their own row below the system feed, read
only metrics_raw with the run filter, and ask for exactly the names the trainer and the G8 writer produce (an
unknown name leaves a panel empty without any error).
"""
from __future__ import annotations

import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
PRIVATE_JSON = HERE / "private_v1.json"
ROW_TITLE = "Activations and batch wait (Team 05 trainer, every --expert-load-every step)"
TITLES = ("Largest activation per layer (act/absmax_layer_<i>)",
          "Activation outlier ratio per layer (absmax / RMS)",
          "Batch wait as a share of step time (%)")


def _dash():
    return json.loads(PRIVATE_JSON.read_text(encoding="utf-8"))


def _panel(title):
    found = [p for p in _dash()["panels"] if p.get("title") == title]
    assert len(found) == 1, title
    return found[0]


def _sql(title):
    return " ".join(t["rawSql"] for t in _panel(title)["targets"])


def test_the_new_row_and_its_three_panels_sit_below_everything_else():
    d = _dash()
    row = _panel(ROW_TITLE)
    ours = [row] + [_panel(t) for t in TITLES]
    others = [p for p in d["panels"] if p not in ours]
    assert row["type"] == "row"
    bottom = max(p["gridPos"]["y"] + p["gridPos"]["h"] for p in others)
    assert row["gridPos"]["y"] >= bottom
    for p in ours[1:]:
        assert p["gridPos"]["y"] > row["gridPos"]["y"]
        assert p["id"] > row["id"]


def test_queries_read_metrics_raw_with_the_run_filter():
    for title in TITLES:
        sql = _sql(title)
        assert set(re.findall(r"\b(?:FROM|JOIN)\s+([a-z_0-9]+)", sql)) == {"metrics_raw"}, title
        assert "run_id IN ($run)" in sql, title
        assert sql.count("(") == sql.count(")"), title


def test_activation_panels_read_the_trainer_names_by_layer():
    absmax = _sql(TITLES[0])
    assert "startsWith(name, 'act/absmax_layer_')" in absmax
    ratio = _sql(TITLES[1])
    assert "'act/absmax_layer_'" in ratio and "'act/rms_layer_'" in ratio
    assert "nullIf(" in ratio                                    # an RMS of 0 gives no point, not a division error
    for sql in (absmax, ratio):
        assert "splitByChar('_', name)" in sql                    # the layer number is the last part of the name


def test_batch_wait_share_reads_both_names_of_the_wait_and_the_step_time():
    sql = _sql(TITLES[2])
    for name in ("'loader_wait_time'", "'perf/batch_fetch_ms'", "'perf/step_ms'"):
        assert name in sql


def test_loader_wait_panel_also_reads_the_trainer_field():
    """A run loaded from Team 05's own metrics.jsonl has perf/batch_fetch_ms (ms), not loader_wait_time (s)."""
    sql = _sql("Loader Wait Time (s)")
    assert "'loader_wait_time'" in sql and "'perf/batch_fetch_ms'" in sql and "/ 1000" in sql
    assert "GROUP BY run_id, step" in sql                         # one point per step when both names are loaded


def test_new_text_has_no_em_or_en_dash():
    text = json.dumps([(p.get("title"), p.get("description", "")) for p in map(_panel, (ROW_TITLE,) + TITLES)],
                      ensure_ascii=False)
    assert "—" not in text and "–" not in text
