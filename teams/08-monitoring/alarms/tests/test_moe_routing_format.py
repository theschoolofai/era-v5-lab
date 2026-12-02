"""moe_routing reads the trainer's expert_load format and, opt-in, sparse snapshots (TSAI evidence review, defect 11)."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from alarms import AlarmMonitor  # noqa: E402

BAD = [[0.97, 0.01, 0.01, 0.01], [0.25, 0.25, 0.25, 0.25]]   # layer 0 far over MaxVio 1.0, layer 1 even


def hits(rows, **kw):
    mon = AlarmMonitor(**kw)
    return [(s, a["layer"]) for s, load in rows for a in mon.step(s, expert_load=load) if a["rule"] == "moe_routing"]


@pytest.mark.parametrize("load", [BAD, tuple(map(tuple, BAD)), np.array(BAD), {0: BAD[0], 1: BAD[1]}])
def test_list_of_layers_array_and_dict_are_read_the_same(load):
    assert hits([(1, load)], moe_patience=1) == [(1, 0)]   # only the uneven layer


def test_a_flat_list_is_still_one_layer():
    assert hits([(1, BAD[0])], moe_patience=1) == [(1, "all")]


def test_default_gap_resets_on_a_step_gap():
    assert hits([(s, BAD) for s in (50, 100, 150)], moe_patience=3) == []


def test_gap_option_counts_sparse_snapshots_as_consecutive():
    assert hits([(s, BAD) for s in (50, 100, 150)], moe_patience=3, moe_gap_steps=50) == [(150, 0)]
    # a gap wider than the option still resets
    assert hits([(s, BAD) for s in (50, 100, 300)], moe_patience=3, moe_gap_steps=50) == []


def test_repeated_or_earlier_step_resets():
    assert hits([(50, BAD), (100, BAD), (100, BAD)], moe_patience=3, moe_gap_steps=50) == []
    assert hits([(50, BAD), (100, BAD), (60, BAD)], moe_patience=3, moe_gap_steps=50) == []


def test_gap_must_be_positive():
    with pytest.raises(ValueError):
        AlarmMonitor(moe_gap_steps=0)
