"""CPU capacity checks. Run: python -m pytest -q support/tests/test_cpu_capacity.py"""
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, ".."), os.path.join(HERE, "..", "..")]
from cost import cpu_capacity as cc  # noqa: E402

INPUTS = os.path.join(HERE, "..", "cost", "cpu_capacity_inputs.json")


def inputs():
    return {"rates": [{"stage": "a", "brief": "x", "input": "raw", "tokens": 3600, "seconds": 1, "cores": 2,
                       "machine": "m", "source": "s", "caveats": "c"},
                      {"stage": "b", "brief": "y", "input": "cleaned", "tokens": 7200, "seconds": 2, "cores": 1,
                       "machine": "m", "source": "s", "caveats": "c"}],
            "scenarios": [{"name": "n", "raw": 3600 * 1800, "cleaned": 3600 * 3600, "source": "s"}],
            "boxes_vcpu": [2, 4],
            "download": {"stored_bytes": 450e9, "source": "s", "bandwidths_gbit_s": [1]}}


def test_rate_and_core_hours():
    p = cc.plan(inputs())
    assert [r["tokens_per_core_s"] for r in p["rates"]] == [1800, 3600]
    a, b = p["scenarios"][0]["stages"]
    assert a["tokens"] == 3600 * 1800 and a["core_hours"] == pytest.approx(1.0)   # raw input for "a"
    assert b["tokens"] == 3600 * 3600 and b["core_hours"] == pytest.approx(1.0)   # cleaned input for "b"
    s = p["scenarios"][0]
    assert s["core_hours"] == pytest.approx(2.0) and s["hours_on"] == {"2": pytest.approx(1.0), "4": pytest.approx(0.5)}
    assert p["download"]["hours_at"]["1"] == pytest.approx(1.0)                  # 450 GB x 8 / 1 Gbit/s = 3,600 s


def test_measured_pool_efficiency():
    data = inputs()
    data["rates"][1]["pool"] = {"tokens": 7200, "seconds": 1, "workers": 4, "source": "s"}  # 7,200/s vs 4 x 3,600
    p = cc.plan(data)
    assert p["rates"][1]["efficiency"] == pytest.approx(0.5)
    s = p["scenarios"][0]
    b = s["stages"][1]
    assert b["hours_on_measured"]["2"] == pytest.approx(b["hours_on"]["2"] * 2)
    # "a" has no pool, so it stays at its best case: 0.5 h + 0.5 h x 2 on 2 vCPU
    assert s["hours_on_with_measured"]["2"] == pytest.approx(1.5)
    assert "hours_on_measured" not in s["stages"][0]


def test_committed_inputs_give_back_the_sample_measurements():
    """The sample-v0 scenario must return the core-seconds each rate was measured from."""
    data = json.load(open(INPUTS))
    p = cc.plan(data)
    sample = next(s for s in p["scenarios"] if s["name"].startswith("sample v0"))
    for r, x in zip(data["rates"], sample["stages"]):
        if r["tokens"] == sample["stages"][0]["tokens"]:  # rates measured on the sample's own token count
            assert x["core_hours"] * 3600 == pytest.approx(r["seconds"] * r["cores"])
    full = next(s for s in p["scenarios"] if s["name"].startswith("full supply"))
    assert 30_000 < full["core_hours"] < 40_000


def test_cli(tmp_path, capsys):
    f = tmp_path / "in.json"
    f.write_text(json.dumps(inputs()))
    out = tmp_path / "out.json"
    assert cc.main(["--inputs", str(f), "--json", str(out)]) == 0
    text = capsys.readouterr().out
    assert "### Measured rates" in text and "| **Total** | | **2.0** |" in text and "### Download" in text
    assert json.loads(out.read_text())["scenarios"][0]["core_hours"] == pytest.approx(2.0)


def test_committed_inputs_run():
    assert cc.main([]) == 0
