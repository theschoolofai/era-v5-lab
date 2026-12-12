"""V8-PK-003 on the SFT trainer: a ledger checkpoint becomes the durable parent only after its model state committed. #1767 made the guard
PREPARE a checkpoint on a save request and CONFIRM it after the commit; the RL trainer confirms its own saves, and sft_g5.py now does too:
on the local --save-every path right after the state file is in place, and with --team7-ckpt-remote when Team 7 reports the upload
committed (at the next save and at the end). A failure rolls back to the last confirmed parent, and the attempts stay spent.
Same tiny CPU stand-in as test_sft_g5_exposure.py, with Team 7's real Checkpointer on a directory store for the Team 7 cases.

    python -m pytest capstone/test_sft_g5_exposure_commit.py -q -p no:cacheprovider
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
from test_sft_g5_exposure import totals, with_budget  # noqa: E402
from test_sft_g5_resume import _die_in_update, _run, deterministic, standin  # noqa: E402,F401  (fixtures)


def test_local_saves_are_confirmed_so_a_crash_keeps_the_last_saved_state_as_the_frontier(standin, monkeypatch):
    restore = _die_in_update(monkeypatch, 6)
    with pytest.raises(KeyboardInterrupt):
        _run(standin, "crashed", "full", "--save-every", "2", *with_budget(standin))
    restore()
    t = totals(standin, "crashed")
    assert t["frontier"].startswith("crashed:state4.a") and t["reserved"] == 0
    assert 0 < t["accepted_lineage"] < t["processed"]


def test_an_uninterrupted_local_run_ends_with_every_saved_state_confirmed(standin):
    done = _run(standin, "whole", "full", "--save-every", "2", *with_budget(standin))
    t = totals(standin, "whole")
    assert t["frontier"].startswith("whole:final.a") and t["reserved"] == 0 and done["exposure"]["events"] == 7   # V10-PT-002: the final snapshot follows the state6 save and is the frontier


def test_team7_saves_are_confirmed_only_after_the_upload_committed_and_a_resume_continues_the_lineage(standin, monkeypatch):
    pytest.importorskip("torch.distributed.checkpoint")
    from test_sft_g5_resume_team7 import _t7, _wait_committed
    restore = _die_in_update(monkeypatch, 6)
    with pytest.raises(KeyboardInterrupt):
        _run(standin, "t7", "full", *_t7(standin, "t7"), *with_budget(standin))
    restore()
    _wait_committed(standin, "t7", 4)
    # step 4's upload was requested but never reconciled before the crash: the conservative frontier is the save confirmed at step 4's request (step 2)
    assert totals(standin, "t7")["frontier"].startswith("t7:state2.a")
    done = _run(standin, "t7", "full", *_t7(standin, "t7"), *with_budget(standin))
    t = totals(standin, "t7")
    assert done["resumed_from_step"] == 4 and t["reserved"] == 0
    assert t["frontier"].startswith("t7:final.a")       # V10-PT-002: the resumed run's step-6 save is confirmed at finish, then the final snapshot follows it
