"""V7-PT-003: a run's profile carries its workload contract and its performance controls, so two real profiles can be compared as matched work.
The contract is a file the operator commits for the workload (it names the checkpoint, dictionary, task split and so on); the controls come from the
run's own train config, limited to the allowlist."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import native_profile as np_  # noqa: E402
from test_native_profile_workload import raw, workload  # noqa: E402


def test_the_controls_come_from_the_train_config_and_only_the_allowlisted_ones():
    train = {"micro_rows": 4, "head_checkpoint": True, "sampler_max_rows": 32, "lr": 0.1, "k": 8}
    assert np_.controls_from_train(train) == {"micro_rows": 4, "head_checkpoint": True, "sampler_max_rows": 32}
    assert np_.controls_from_train({"lr": 0.1}) == {}


def test_the_workload_file_is_loaded_and_a_profile_built_from_it_compares_as_matched(tmp_path):
    f = tmp_path / "workload.json"
    f.write_text(json.dumps(workload()))
    extra = np_.profile_extras(f, {"micro_rows": 1})
    a = np_.build_profile({**{k: v for k, v in raw().items() if k not in ("workload", "controls")}, **extra})
    b = np_.build_profile({**{k: v for k, v in raw(decoder="g5_batch").items() if k not in ("workload", "controls")},
                           **np_.profile_extras(f, {"micro_rows": 4, "head_checkpoint": True})})
    assert np_.compare_profiles(a, b)["same_work"] is True


def test_without_a_workload_file_the_profile_has_none_and_a_comparison_is_exploratory_only():
    extra = np_.profile_extras(None, {"micro_rows": 1})
    assert "workload" not in extra and extra["controls"] == {"micro_rows": 1}
    a = np_.build_profile({**{k: v for k, v in raw().items() if k not in ("workload", "controls")}, **extra})
    with pytest.raises(np_.ProfileError, match="workload"):
        np_.compare_profiles(a, a)
    assert np_.compare_profiles(a, a, exploratory=True)["same_work"] is False


def test_a_missing_or_unreadable_workload_file_is_refused(tmp_path):
    with pytest.raises(np_.ProfileError, match="workload"):
        np_.profile_extras(tmp_path / "absent.json", {})
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    with pytest.raises(np_.ProfileError, match="workload"):
        np_.profile_extras(bad, {})
