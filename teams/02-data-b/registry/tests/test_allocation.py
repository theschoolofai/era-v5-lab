"""allocation.py: the proposed flexible profile, reserve transfers, separate counters and artifact vs allocation identity (review a91c74fc, 02_AGENT_DIRECTIVE_SCALING.md acceptance)."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

REG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REG))
sys.path.insert(0, str(REG.parent / "pipeline" / "run"))
import allocation as al  # noqa: E402
import run_manifest as rm  # noqa: E402

PROPOSED = REG / "stage_allocation_10t_flex_proposed.json"
B = 10 ** 9


def test_the_current_profile_loads_unchanged_and_the_proposed_one_sums_exactly_to_10t():
    cur = rm.load_allocation()
    assert cur["stages_t"] == {"D1": 8.29, "D2": 1.5, "D3": 0.15, "post_training": 0.06} and cur["total_t"] == 10.0
    p = al.load(PROPOSED)
    assert sum(p["stages_tokens"].values()) == 10_000_000_000_000 and p["stages_tokens"]["unassigned_reserve"] == 1000 * B and p["stages_tokens"]["RL"] == 0
    assert p["stages_tokens"]["D1"] == 7290 * B and p["status"] == "proposed" and p["meter"] == "native_learner_passes"


def test_loading_the_proposal_changes_neither_the_approved_file_nor_a_run():
    before = (REG / "stage_allocation_10t.json").read_bytes()
    al.load(PROPOSED)
    assert (REG / "stage_allocation_10t.json").read_bytes() == before


@pytest.mark.parametrize("edit,why", [
    (lambda p: p.update(meter="p1536"), "unsupported meter"),
    (lambda p: p["stages_tokens"].update(D1=p["stages_tokens"]["D1"] + 1), "add up"),
    (lambda p: p["stages_tokens"].update(RL=-1, unassigned_reserve=p["stages_tokens"]["unassigned_reserve"] + 1), "non-negative"),
    (lambda p: p["stages_tokens"].update(D1=7.29e12), "exact"),
    (lambda p: p["stages_tokens"].pop("SFT"), "stages must be exactly"),
    (lambda p: p.update(counters=p["counters"] + ["made_up"]), "counters"),
    (lambda p: p.update(ceiling_tokens=9_000_000_000_000), "not the approved"),
])
def test_bad_profiles_are_refused(tmp_path, edit, why):
    p = json.loads(PROPOSED.read_text())
    edit(p)
    f = tmp_path / "p.json"
    f.write_text(json.dumps(p))
    with pytest.raises(al.AllocationRefused, match=why):
        al.load(f)


def test_nan_and_duplicate_keys_are_refused(tmp_path):
    f = tmp_path / "p.json"
    f.write_text(PROPOSED.read_text().replace('"RL": 0', '"RL": NaN'))
    with pytest.raises(al.AllocationRefused, match="not a number"):
        al.load(f)
    f.write_text(PROPOSED.read_text().replace('"RL": 0,', '"RL": 0, "RL": 0,'))
    with pytest.raises(al.AllocationRefused, match="duplicate"):
        al.load(f)


def test_a_reserve_transfer_is_a_debit_and_an_equal_credit_idempotent_and_never_new_allowance(tmp_path):
    led = al.Ledger(tmp_path / "l.json", al.load(PROPOSED))
    assert led.transfer("t1", "unassigned_reserve", "RL", 702 * B) and led.transfer("t2", "unassigned_reserve", "D1", 298 * B)
    s = led.s["balance"]
    assert s["D1"] == 7588 * B and s["RL"] == 702 * B and s["unassigned_reserve"] == 0 and sum(s.values()) == 10_000_000_000_000
    assert s["D1"] + s["D2"] + s["D3"] == 9238 * B                               # the spec's example: total pretraining 9,238B
    assert led.transfer("t1", "unassigned_reserve", "RL", 702 * B) is False and led.s["balance"] == s    # a replayed id has zero additional effect
    with pytest.raises(al.AllocationRefused, match="another transfer"):
        led.transfer("t1", "unassigned_reserve", "RL", 1)


def test_a_grant_cannot_reissue_spent_work_or_exceed_the_balance(tmp_path):
    led = al.Ledger(tmp_path / "l.json", al.load(PROPOSED))
    led.charge("D1", 7290 * B, "e1")
    with pytest.raises(al.AllocationRefused, match="unspent"):
        led.transfer("t1", "D1", "RL", 1)                                         # D1's balance is all spent: it cannot be moved again
    with pytest.raises(al.AllocationRefused, match="over its balance"):
        led.charge("D1", 1, "e-over")
    with pytest.raises(al.AllocationRefused, match="unspent"):
        led.transfer("t2", "unassigned_reserve", "RL", 1001 * B)


def test_two_concurrent_requests_that_exceed_the_reserve_cannot_both_commit(tmp_path):
    led = al.Ledger(tmp_path / "l.json", al.load(PROPOSED))
    code = ("import sys; sys.path.insert(0, %r); import allocation as al; l = al.Ledger(sys.argv[1]);"
            "\ntry:\n l.transfer(sys.argv[2], 'unassigned_reserve', 'RL', 700 * 10**9); print('OK')\nexcept al.AllocationRefused: print('REFUSED')") % str(REG)
    procs = [subprocess.Popen([sys.executable, "-c", code, str(tmp_path / "l.json"), f"t{i}"], stdout=subprocess.PIPE, text=True) for i in range(3)]
    outs = sorted(p.communicate()[0].strip() for p in procs)
    assert outs == ["OK", "REFUSED", "REFUSED"]
    assert al.Ledger(tmp_path / "l.json").s["balance"]["RL"] == 700 * B


def test_the_unit_or_ceiling_cannot_change_when_the_ledger_is_reopened(tmp_path):
    al.Ledger(tmp_path / "l.json", al.load(PROPOSED))
    other = al.load(PROPOSED)
    other["meter"] = "x"
    with pytest.raises(al.AllocationRefused, match="never changed on reopen"):
        al.Ledger(tmp_path / "l.json", other)
    p2 = json.loads(PROPOSED.read_text())
    p2["stages_tokens"].update(D1=7289 * B, unassigned_reserve=1001 * B)       # another split of the same ceiling is another plan: refused too
    (tmp_path / "p2.json").write_text(json.dumps(p2))
    with pytest.raises(al.AllocationRefused, match="never changed on reopen"):
        al.Ledger(tmp_path / "l.json", al.load(tmp_path / "p2.json"))


def test_a_money_stop_overrides_remaining_tokens(tmp_path):
    led = al.Ledger(tmp_path / "l.json", al.load(PROPOSED))
    led.stop_money("funded grant used")
    with pytest.raises(al.AllocationRefused, match="money stop"):
        led.charge("D1", 1, "e-over")


def test_rl_counters_follow_the_reviewers_worked_example():
    """One task generated three times (300 tokens each), one discarded, the two kept are used twice; one retried attempt costs 50 more generated tokens."""
    c = al.Counters()
    c.rl_attempt(300, retained=True, passes=2)
    c.rl_attempt(300, retained=True, passes=2)
    c.rl_attempt(300, retained=False, passes=0, retried_tokens=50)
    assert c.c["rl_generated_tokens"] == 950 and c.c["rl_discarded_tokens"] == 300 and c.c["rl_update_tokens"] == 1200
    assert c.c["sft_supervised_tokens"] == 0                                    # learner exposure is never inferred from a task's static length
    with pytest.raises(al.AllocationRefused):
        c.add("made_up", 1)
    with pytest.raises(al.AllocationRefused):
        c.add("gpu_hours", float("nan"))


def test_a_budget_revision_reuses_artifacts_and_a_changed_transformation_invalidates_them():
    art = {"selection": "q1", "source_sha256": "s", "cleaner_sha256": "c", "tokenizer_sha256": "t", "transformation": "v1", "split": "train", "shard_format": "brahmic_u32_v2"}
    prof = al.load(PROPOSED)
    a0 = al.allocation_identity(prof, {}, [al.artifact_identity(art)])
    p2 = json.loads(PROPOSED.read_text())
    p2["stages_tokens"].update(D1=7590 * B, unassigned_reserve=700 * B)         # D1 7.29T -> 7.59T: a budget change
    f = REG.parent / "pipeline" / "run" / "_p2_tmp.json"
    f.write_text(json.dumps(p2))
    try:
        a1 = al.allocation_identity(al.load(f), {}, [al.artifact_identity(art)])
    finally:
        f.unlink()
    assert a0 != a1 and al.artifact_identity(art) == al.artifact_identity(dict(art))      # a new allocation revision, the same immutable artifact
    assert al.artifact_identity(dict(art, cleaner_sha256="c2")) != al.artifact_identity(art)
    assert al.artifact_identity(dict(art, split="validation")) != al.artifact_identity(art)


def test_reuse_across_stages_does_not_multiply_supply_and_a_shortfall_is_reported_not_filled():
    rows = [{"source": "fw", "stage": "D1", "requested": 600, "repeats": 2}, {"source": "fw", "stage": "D2", "requested": 100, "repeats": 1}, {"source": "fw", "stage": "D3", "requested": 50, "repeats": 5, "reuse_ceiling": 4}]
    problems, unfilled = al.reconcile_exposure(rows, {"fw": 300})
    assert any("D3" in p and "ceiling" in p for p in problems) and unfilled == {"fw": 110}


def test_the_manifest_embeds_the_approved_profile_only(tmp_path):
    assert rm.load_allocation()["stages_t"]["D1"] == 8.29
    assert "unassigned_reserve" not in json.dumps(rm.load_allocation())


def test_review_ce28edf1_the_reserve_is_never_charged_and_a_charge_is_idempotent_by_event_id(tmp_path):
    led = al.Ledger(tmp_path / "l.json", al.load(PROPOSED))
    with pytest.raises(al.AllocationRefused, match="reserve cannot be charged"):
        led.charge("unassigned_reserve", 100, "e1")
    assert led.charge("D1", 5, "e2") is True
    assert led.charge("D1", 5, "e2") is False and led.s["spent"]["D1"] == 5                   # identical replay: no second charge
    with pytest.raises(al.AllocationRefused, match="another charge"):
        led.charge("D1", 6, "e2")
    with pytest.raises(al.AllocationRefused, match="event id"):
        led.charge("D1", 1, "")
    again = al.Ledger(tmp_path / "l.json", al.load(PROPOSED))                                  # a restart keeps the journal
    assert again.charge("D1", 5, "e2") is False and again.s["spent"]["D1"] == 5


def test_review_ce28edf1_the_learner_meter_counts_prompt_completion_and_tool_tokens_per_pass():
    c = al.Counters()
    c.rl_attempt(100, True, 2, prompt_tokens=50)
    assert c.c["rl_learner_tokens"] == 300 and c.c["rl_update_tokens"] == 200 and c.c["rl_prompt_tokens"] == 50
    c.rl_attempt(100, True, 1, prompt_tokens=0, tool_observation_tokens=40)
    assert c.c["rl_learner_tokens"] == 440
    c.rl_attempt(10, True, 1)                                                                  # prompt length unknown
    assert c.c["rl_unknown_usage_attempts"] == 1 and c.c["rl_learner_tokens"] == 440
    c.rl_attempt(7, False, 1)
    assert c.c["rl_discarded_tokens"] == 7 and c.c["rl_learner_tokens"] == 440
