"""GPU cost checks. Run: python -m pytest -q support/tests/test_gpu_cost.py"""
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, ".."), os.path.join(HERE, "..", "..")]
from cost import gpu_cost as gc  # noqa: E402

INPUTS = os.path.join(HERE, "..", "cost", "data_capacity_inputs.json")


def inputs():
    return {"node": {"gpus": 8},
            "gpu": {"prices": [{"gpu": "G", "on_demand": 4.0, "spot": 2.0, "statistic": "s", "url": "u",
                                "page_updated": "d", "read": "d"}],
                    "restart": {"unplanned_node_hours": 0.5, "planned_node_hours": 0.25, "source": "s"}}}


def dryrun():
    """1,000 real tokens/s over the wall clock: one million tokens in 1,000 s."""
    rate = lambda v: {"value": v, "formula": "f"}
    return {"steps": 1, "scored_share": 0.5,
            "rates": {"wall_scored": rate(1000), "step_scored": rate(2000), "wall_positions": rate(2000)}}


def test_cost_per_million_tokens():
    assert gc.per_million(3.6, 1000) == pytest.approx(1.0)        # $3.60 an hour, 3.6M tokens an hour
    p = gc.plan(inputs(), dryrun())
    od, spot = p["cost"]
    assert (od["kind"], spot["kind"]) == ("on_demand", "spot")
    assert od["per_million"]["wall_scored"] == pytest.approx(4.0 / 3.6)
    assert od["per_million"]["step_scored"] == pytest.approx(2.0 / 3.6)
    assert spot["per_million"]["wall_scored"] == pytest.approx(2.0 / 3.6)
    assert od["node_price"] == 32.0                                # 8 GPUs x $4.00


def test_report_states_prices_per_node_only():
    """TSAI's rule: GPU prices are stated per node; per-GPU prices stay in the inputs file."""
    text = gc.report(gc.plan(inputs(), dryrun()))
    assert "| G | $32.00 | $16.00 | 50% |" in text and "on-demand, $32.00/node-h" in text
    assert "/GPU-h" not in text and "| G | $4.00 |" not in text      # $4.00 is the per-GPU price


def test_restart_cost_and_spot_breakeven():
    p = gc.plan(inputs(), dryrun())
    od, spot = p["restarts"]
    assert od["node_hour"] == 32 and od["unplanned"] == pytest.approx(16) and od["planned"] == pytest.approx(8)
    assert spot["unplanned"] == pytest.approx(8)
    b = p["breakeven"][0]
    # spot at half price: it evens out when restarts take half of each clock hour (1 x 0.5 node-h, or 2 x 0.25)
    assert b["ratio"] == 0.5 and b["unplanned_per_h"] == pytest.approx(1.0) and b["planned_per_h"] == pytest.approx(2.0)


def test_committed_inputs_name_a_source_and_date_for_every_price():
    data = json.load(open(INPUTS))["gpu"]
    assert [x["gpu"] for x in data["prices"]] == ["H100 80GB", "B200"]   # TSAI, 29 Nov
    for x in data["prices"] + data.get("cross_check", []):
        assert x["url"].startswith("https://") and x["read"] and x["page_updated"]
        assert 0 < x["spot"] < x["on_demand"]


def test_cli(tmp_path, capsys):
    f, m, s = tmp_path / "in.json", tmp_path / "metrics.jsonl", tmp_path / "summary.json"
    f.write_text(json.dumps(inputs()))
    m.write_text("\n".join(json.dumps(r) for r in [
        {"step": 1, "train/input_positions": 100, "train/scored_tokens": 50, "perf/step_ms": 100.0},
        {"step": 2, "train/input_positions": 100, "train/scored_tokens": 50, "perf/step_ms": 100.0}]) + "\n")
    s.write_text(json.dumps({"wall_seconds": 0.5}))
    f.write_text(json.dumps({**inputs(), "dry_run": {"metrics": str(m), "summary": str(s)}}))  # absolute paths
    out = tmp_path / "out.json"
    assert gc.main(["--inputs", str(f), "--json", str(out)]) == 0
    text = capsys.readouterr().out
    for section in ("### Prices", "### Cost per million tokens", "### What a restart costs", "### When spot stops"):
        assert section in text
    assert json.loads(out.read_text())["rates"]["wall_scored"]["value"] == pytest.approx(200)  # 100 tokens / 0.5 s


def test_committed_inputs_run():
    assert gc.main([]) == 0
