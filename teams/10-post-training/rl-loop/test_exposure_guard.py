"""V3-PK-005: the trainers pass training updates through the global exposure budget (registry/exposure_ledger.py) behind a config key that is OFF by
default. Off: nothing changes. On: reserve before a step, record after, checkpoint with the trainer state and the resume identity, roll back a failed step,
import the old log on a restart (the budget never resets), stop cleanly on a refused reservation."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exposure_guard as eg  # noqa: E402

BLOCK = {"ledger_path": None, "cap": 1000, "contract": "unit-v1", "stage": "rl", "source": "toy", "language": "en"}


def block(tmp_path, **kw):
    return {**BLOCK, "ledger_path": str(tmp_path / "ledger.jsonl"), **kw}


def test_off_means_no_guard():
    assert eg.from_config(None, "run") is None and eg.from_config({}, "run") is None


@pytest.mark.parametrize("bad", [{"cap": 0}, {"cap": -5}, {"cap": True}, {"cap": "9"}, {"contract": ""}, {"stage": None}, {"unknown_key": 1}, {"ledger_path": ""}])
def test_a_malformed_or_unknown_block_is_refused(tmp_path, bad):
    with pytest.raises(eg.ExposureConfigError):
        eg.from_config(block(tmp_path, **bad), "run")


def test_reserve_then_record_moves_allowance_from_reserved_to_spent(tmp_path):
    g = eg.from_config(block(tmp_path), "run")
    g.reserve(1, 300)
    assert g.totals()["reserved"] == 300 and g.totals()["processed"] == 0
    g.record(processed=250, padding=50, supervised=100)
    t = g.totals()
    assert t["reserved"] == 0 and t["processed"] == 250 and t["padding"] == 50 and t["events"] == 1


def test_a_second_attempt_of_the_same_step_has_its_own_id_and_counts_again(tmp_path):
    g = eg.from_config(block(tmp_path), "run")
    g.reserve(1, 100); g.record(processed=100)
    g.reserve(1, 100); g.record(processed=100)
    assert g.totals()["processed"] == 200 and g.totals()["events"] == 2


def test_a_reservation_past_the_cap_is_refused_and_holds_nothing(tmp_path):
    g = eg.from_config(block(tmp_path, cap=500), "run")
    g.reserve(1, 300); g.record(processed=300)
    with pytest.raises(eg.ExposureRefused):
        g.reserve(2, 300)
    assert g.totals()["reserved"] == 0 and g.totals()["processed"] == 300


def test_a_failed_step_frees_its_hold_abandons_pending_attempts_and_keeps_them_spent(tmp_path):
    g = eg.from_config(block(tmp_path), "run")
    g.reserve(1, 100); g.record(processed=100)
    g.checkpoint("state1")
    g.reserve(2, 100); g.record(processed=90)          # an update that happened after the last checkpoint
    g.reserve(3, 100)                                    # in flight when the step fails
    g.fail()
    t = g.totals()
    assert t["reserved"] == 0 and t["processed"] == 190 and t["accepted_lineage"] == 100 and t["frontier"] == "run:state1"


def test_a_failure_before_any_checkpoint_still_releases_the_hold(tmp_path):
    g = eg.from_config(block(tmp_path), "run")
    g.reserve(1, 100)
    g.fail()
    assert g.totals()["reserved"] == 0 and g.totals()["processed"] == 0


def test_checkpoint_names_the_state_and_is_idempotent(tmp_path):
    g = eg.from_config(block(tmp_path), "run")
    g.reserve(1, 100); g.record(processed=100)
    assert g.checkpoint("state1") is True and g.checkpoint("state1") is False
    assert g.totals()["accepted_lineage"] == 100 and g.state() == {"checkpoint": "run:state1"}


def test_a_restart_on_the_same_ledger_never_resets_the_budget(tmp_path):
    g = eg.from_config(block(tmp_path, cap=500), "run")
    g.reserve(1, 300); g.record(processed=300)
    del g
    g2 = eg.from_config(block(tmp_path, cap=500), "run")                     # a new process, same ledger path
    assert g2.totals()["processed"] == 300
    with pytest.raises(eg.ExposureRefused):
        g2.reserve(2, 300)                                                    # 300 + 300 passes the cap: the earlier spend counts


def test_a_restart_imports_an_old_jsonl_log_when_the_database_is_gone(tmp_path):
    g = eg.from_config(block(tmp_path, cap=500), "run")
    g.reserve(1, 300); g.record(processed=300)
    del g
    (tmp_path / "ledger.jsonl.db").unlink()
    g2 = eg.from_config(block(tmp_path, cap=500), "run")
    assert g2.totals()["processed"] == 300


def test_a_different_contract_is_refused_on_reopen(tmp_path):
    eg.from_config(block(tmp_path), "run")
    with pytest.raises(eg.ExposureRefused):
        eg.from_config(block(tmp_path, contract="another"), "run")


def test_identity_is_the_budget_declaration_and_changes_with_it(tmp_path):
    a = eg.from_config(block(tmp_path), "run").identity()
    b = eg.from_config(block(tmp_path), "run").identity()
    assert a == b and set(a) == {"contract", "cap", "stage", "source", "language", "stage_caps"}
    assert eg.identity_of(block(tmp_path, cap=999)) != a
