import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import allocation as al  # noqa: E402
import exposure as ex  # noqa: E402

PROPOSED = HERE / "stage_allocation_10t_flex_proposed.json"


def make(tmp_path, cap=4):
    led = al.Ledger(tmp_path / "led.json", al.load(PROPOSED))
    e = ex.Exposure(tmp_path / "e.sqlite", charge=led.charge, parent_cap=cap)
    return e, led


def test_one_physical_document_is_exposure_in_every_stage_that_uses_it_and_the_two_totals_differ(tmp_path):
    e, led = make(tmp_path)
    e.add_record("r1", "web", "p1", "en", 10_000)
    for st in ("D1", "D2", "D3"):
        e.request(st, 10_000, ["web"], source_reuse={"web": 3})
        e.commit(f"ev-{st}", e.assign(st, "r1"), 10_000, 0)
    rep = e.reconcile()
    assert e.physical() == {"web": 10_000} and rep["exposure_by_source"] == {"web": 30_000} and rep["problems"] == []
    assert [led.s["spent"][s] for s in ("D1", "D2", "D3")] == [10_000] * 3


def test_a_replayed_commit_charges_once_and_a_changed_replay_is_refused(tmp_path):
    e, led = make(tmp_path)
    e.add_record("r1", "web", "p1", "en", 100)
    e.request("D1", 1000, ["web"])
    a = e.assign("D1", "r1")
    assert e.commit("ev", a, 100, 40) is True
    assert e.commit("ev", a, 100, 40) is False and led.s["spent"]["D1"] == 100                 # a restart replays: nothing is charged again
    with pytest.raises(ex.ExposureRefused, match="another commit"):
        e.commit("ev", a, 100, 41)
    with pytest.raises(ex.ExposureRefused, match="double charge"):
        e.commit("ev2", a, 100, 40)
    assert led.s["spent"]["D1"] == 100


def test_targets_are_never_added_to_the_learner_count_and_the_record_is_whole(tmp_path):
    e, led = make(tmp_path)
    e.add_record("r1", "chat", "p1", "en", 150)
    e.request("SFT", 1000, ["chat"])
    a = e.assign("SFT", "r1", passes=2)
    with pytest.raises(ex.ExposureRefused, match="whole record"):
        e.commit("bad", a, 200, 100)                                                          # 150 x 2 = 300 learner tokens, not the 200 targets
    e.commit("ok", a, 300, 200)
    assert led.s["spent"]["SFT"] == 300 and e.reconcile()["stages"]["SFT"]["targets"] == 200


def test_assignment_respects_eligibility_requested_sources_the_stage_request_and_the_parent_cap(tmp_path):
    e, led = make(tmp_path, cap=2)
    e.add_record("held", "code", "ph", "en", 10, eligible=False, reason="held-out evaluation id")
    e.add_record("a", "code", "pa", "en", 10)
    e.add_record("a2", "code", "pa", "en", 10)
    e.add_record("a3", "code", "pa", "en", 10)
    e.add_record("m", "math", "pm", "en", 10)
    e.request("RL", 25, ["code"])
    with pytest.raises(ex.ExposureRefused, match="not eligible"):
        e.assign("RL", "held")
    with pytest.raises(ex.ExposureRefused, match="did not request source"):
        e.assign("RL", "m")
    e.assign("RL", "a")
    e.assign("RL", "a2")
    with pytest.raises(ex.ExposureRefused, match="visited"):
        e.assign("RL", "a3")                                                                  # variants of one parent share one cap
    with pytest.raises(ex.ExposureRefused, match="no request"):
        e.assign("D9", "a")


def test_the_reserve_cannot_be_consumed_and_a_stage_cannot_pass_its_request(tmp_path):
    e, led = make(tmp_path)
    e.add_record("r", "web", "p", "en", 100)
    e.request("unassigned_reserve", 1000, ["web"])
    with pytest.raises(al.AllocationRefused, match="reserve cannot be charged"):
        e.commit("x", e.assign("unassigned_reserve", "r"), 100, 0)
    e.request("D2", 150, ["web"])
    e.add_record("r2", "web", "p2", "en", 100)
    e.assign("D2", "r")
    with pytest.raises(ex.ExposureRefused, match="over its request"):
        e.assign("D2", "r2")


def test_reconcile_reports_language_obligations_unfilled_demand_and_exposure_above_the_reuse_ceiling(tmp_path):
    e, led = make(tmp_path, cap=10)
    e.add_record("hi", "indic", "p1", "hi", 100)
    e.add_record("en", "web", "p2", "en", 100)
    e.request("D1", 500, ["indic", "web"], min_lang_tokens={"hi": 300, "en": 100}, source_reuse={"indic": 2})
    for n in range(3):
        a = e.assign("D1", "hi")
        e.commit(f"hi{n}", a, 100, 0)                                                         # the same record three times: 300 exposure of 100 physical
    rep = e.reconcile()
    assert any("source indic" in p and "reuse ceiling 2" in p for p in rep["problems"])
    assert any("language en has 0" in p for p in rep["problems"]) and rep["stages"]["D1"]["unfilled"] == 200
    assert rep["stages"]["D1"]["by_language"] == {"hi": 300}


def test_an_inventoried_record_is_immutable(tmp_path):
    e, _ = make(tmp_path)
    assert e.add_record("r", "web", "p", "en", 10) is True and e.add_record("r", "web", "p", "en", 10) is False
    with pytest.raises(ex.ExposureRefused, match="immutable"):
        e.add_record("r", "web", "p", "en", 11)


def test_review_a5f5dc8f_a_negative_or_bool_or_float_pass_count_cannot_inflate_a_request(tmp_path):
    e, led = make(tmp_path)
    e.add_record("r", "web", "p", "en", 100)
    e.request("D1", 100, ["web"])
    for bad in (-1, 0, True, 1.5, "2"):
        with pytest.raises(ex.ExposureRefused, match="positive integer"):
            e.assign("D1", "r", bad)
    e.assign("D1", "r", 1)
    assert e.reconcile()["problems"] == [] and e.reconcile()["stages"]["D1"]["assigned"] == 100


def test_review_a5f5dc8f_a_request_is_frozen_once_assignments_exist(tmp_path):
    e, led = make(tmp_path)
    e.add_record("r", "web", "p", "en", 100)
    e.request("D1", 1000, ["web"])
    e.assign("D1", "r")
    e.request("D1", 1000, ["web"])                                                          # the same request again is fine
    with pytest.raises(ex.ExposureRefused, match="frozen"):
        e.request("D1", 5000, ["web"])


def test_review_a5f5dc8f_a_crash_between_the_pending_row_and_the_charge_is_recovered_without_a_double_charge(tmp_path):
    e, led = make(tmp_path)
    e.add_record("r", "web", "p", "en", 100)
    e.request("D1", 1000, ["web"])
    a = e.assign("D1", "r")
    boom = {"on": True}
    real = e.charge

    def flaky(stage, tokens, event):
        if boom["on"]:
            raise RuntimeError("crash before the charge")
        return real(stage, tokens, event)
    e.charge = flaky
    with pytest.raises(RuntimeError):
        e.commit("ev", a, 100, 0)
    assert any("pending" in p for p in e.reconcile()["problems"]) and led.s["spent"]["D1"] == 0
    with pytest.raises(ex.ExposureRefused, match="another event"):
        e.commit("other-event", a, 100, 0)                                                  # a distinct event cannot race the pending one
    boom["on"] = False
    assert e.recover() == 1 and led.s["spent"]["D1"] == 100
    assert e.commit("ev", a, 100, 0) is False and led.s["spent"]["D1"] == 100              # the repeat is a no-op
    assert e.reconcile()["problems"] == []


def test_review_a5f5dc8f_two_connections_cannot_both_pass_the_same_cap_check(tmp_path):
    e1, led = make(tmp_path)
    e1.add_record("a", "web", "p1", "en", 100)
    e1.add_record("b", "web", "p2", "en", 100)
    e1.request("D1", 150, ["web"])
    e2 = ex.Exposure(tmp_path / "e.sqlite", charge=led.charge)
    e1.assign("D1", "a")
    with pytest.raises(ex.ExposureRefused, match="over its request"):
        e2.assign("D1", "b")                                                                # the second connection sees the first one's write


def test_review_a5f5dc8f_overfill_is_reported_explicitly(tmp_path):
    e, led = make(tmp_path)
    e.add_record("a", "web", "p1", "en", 100)
    e.request("D1", 100, ["web"])
    a = e.assign("D1", "a")
    e.commit("ev", a, 100, 0)
    e.db.execute("UPDATE request SET tokens=50 WHERE stage='D1'")                          # a request lowered behind the ledger's back
    assert any("overfill" in p for p in e.reconcile()["problems"])


def test_review_0dbd759c_a_production_ledger_cannot_exist_without_a_funding_authority(tmp_path):
    with pytest.raises(ex.ExposureRefused, match="funding authority"):
        ex.Exposure(tmp_path / "p.sqlite", production=True)
    led = al.Ledger(tmp_path / "led.json", al.load(PROPOSED))
    assert ex.Exposure(tmp_path / "q.sqlite", charge=led.charge, production=True)
