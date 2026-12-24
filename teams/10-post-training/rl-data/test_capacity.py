import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import capacity as cap  # noqa: E402


def test_the_reviewers_702b_scenario_needs_five_point_three_million_distinct_tasks():
    r = cap.forecast(702e9, 4096, 4, 2, 4)
    assert r["learner_tokens_per_distinct_task"] == 131072 and r["distinct_tasks_required"] == 5355835
    c = cap.forecast(702e9, 4096, 4, 2, 4, eligible_tasks=3251)
    assert c["capacity_learner_tokens"] == 3251 * 131072 and c["covered_fraction"] < 0.001


def test_unknown_inputs_are_refused_not_defaulted():
    for bad in (dict(target_learner_tokens=0), dict(passes=-1), dict(visits=True)):
        kw = dict(target_learner_tokens=1e9, tokens_per_sequence=2048, kept_per_visit=1, passes=1, visits=1)
        kw.update(bad)
        with pytest.raises(ValueError):
            cap.forecast(**kw)


def test_the_recorded_inventory_separates_training_candidates_from_heldout_and_reserved():
    inv = cap.inventory(HERE / "manifests")
    by = {r["part"]: r for r in inv["rows"]}
    assert by["code"]["training_candidates"] == 3251 and by["heldout"]["training_candidates"] == 0 and by["math"]["training_candidates"] == 0
    assert by["heldout"]["kind"] == "heldout" and by["math"]["kind"] == "reserved" and by["code"]["verified_tasks"] is None
    assert inv["training_candidates"] == 3251


def test_measure_invents_nothing():
    assert cap.main(["measure"]) == 3
