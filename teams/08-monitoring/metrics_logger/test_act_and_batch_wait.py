"""M6: the G8 writer keeps Team 05's activation size per layer and turns its batch wait into loader_wait_time.

Team 05's train_week2.py (#1958) writes `perf/batch_fetch_ms` on every row and `act/absmax_layer_<i>`,
`act/rms_layer_<i>` on the steps that sample expert load. Before this, MetricsWriter skipped all of them as unknown.
"""
import json
from pathlib import Path
import sys

import pytest
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from metrics_writer import MetricsWriter  # noqa: E402


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_batch_fetch_ms_is_stored_as_loader_wait_time_in_seconds(tmp_path, capsys):
    path = tmp_path / "metrics.jsonl"
    with MetricsWriter(str(path)) as w:
        w.write(1, **{"perf/batch_fetch_ms": 12.5, "perf/step_ms": 250.0})
    row, = rows(path)
    assert row["loader_wait_time"] == pytest.approx(0.0125)
    assert "perf/batch_fetch_ms" not in row
    assert "perf/batch_fetch_ms" not in capsys.readouterr().err


def test_an_explicit_loader_wait_time_wins(tmp_path):
    path = tmp_path / "metrics.jsonl"
    with MetricsWriter(str(path)) as w:
        w.write(1, loader_wait_time=0.5, **{"perf/batch_fetch_ms": 12.5})
    assert rows(path)[0]["loader_wait_time"] == 0.5


def test_activation_size_per_layer_is_kept_without_a_warning(tmp_path, capsys):
    path = tmp_path / "metrics.jsonl"
    stats = {f"act/{kind}_layer_{i}": v for i, (a, r) in enumerate([(9.0, 1.5), (40.0, 2.0)])
             for kind, v in (("absmax", a), ("rms", r))}
    with MetricsWriter(str(path)) as w:
        w.write(50, **stats)
    row, = rows(path)
    for name, value in stats.items():
        assert row[name] == value
    assert "act/" not in capsys.readouterr().err


@pytest.mark.parametrize("name", ["act/absmax_layer_", "act/absmax_layer_x", "act/mean_layer_0", "act/absmax_layer_0_extra"])
def test_other_act_names_are_still_unknown(tmp_path, capsys, name):
    path = tmp_path / "metrics.jsonl"
    with MetricsWriter(str(path)) as w:
        w.write(1, **{name: 1.0})
    assert name not in rows(path)[0]
    assert name in capsys.readouterr().err


def test_metric_list_names_the_trainer_fields():
    data = yaml.safe_load((HERE.parent / "metrics" / "metric_list_v1.yaml").read_text(encoding="utf-8"))
    by_name = {m["name"]: m for m in data["metrics"]}
    assert "perf/batch_fetch_ms" in by_name["loader_wait_time"]["source"]
    assert "Not written by G5" not in by_name["loader_wait_time"]["source"]
    assert {"act/absmax_layer_<i>", "act/rms_layer_<i>"} <= set(by_name)
