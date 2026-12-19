import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import finish_plan as fp  # noqa: E402


def man():
    return {"packs": {"big": {"region": "east", "class": "shared", "target_p1536_tokens_b": 1000.0}, "small": {"region": "east", "class": "shared", "target_p1536_tokens_b": 10.0},
                      "west-one": {"region": "west", "class": "tsai-only", "estimated_supply_p1536_tokens_b": 50.0}, "nosize": {"region": "east", "class": "shared"}}}


def test_the_finish_disk_is_the_largest_pack_with_margin_because_packs_finish_in_sequence():
    r = fp.plan(man(), region="east", margin=1.1)
    assert r["largest_pack"] == "big" and r["largest_pack_bytes"] == int(1000e9 * 4 * 1.25) == 5_000_000_000_000
    assert r["finish_disk_gb"] == 5500 and r["packs_without_a_size"] == ["nosize"] and r["basis"] == "selected-forecast" and r["sequential"]
    assert r["total_bytes_to_finish"] == int(1010e9 * 5)


def test_a_measurement_replaces_the_estimate_in_the_disk_size():
    r = fp.plan(man(), region="east", measured={"big": 3_000_000_000_000})
    assert r["per_pack"]["big"]["basis"] == "measured" and r["largest_pack_bytes"] == 3_000_000_000_000 and r["finish_disk_gb"] == 3300


def test_the_selected_forecast_and_the_whole_supply_are_two_separate_numbers():
    m = {"packs": {"dclm": {"region": "west", "class": "tsai-only", "target_p1536_tokens_b": 944.9, "estimated_supply_p1536_tokens_b": 2531.3}}}
    r = fp.plan(m)
    assert r["finish_disk_gb"] == 5197 and r["finish_disk_gb_upper"] == 13923                                   # 944.9B and 2531.3B tokens, GB = 1e9 bytes, 1.1 margin
    assert r["per_pack"]["dclm"]["selected_bytes"] < r["per_pack"]["dclm"]["upper_bytes"]


def test_a_missing_negative_or_boolean_measurement_is_refused():
    import pytest
    for bad in (0, -5, True):
        with pytest.raises(ValueError):
            fp.plan(man(), measured={"big": bad})
