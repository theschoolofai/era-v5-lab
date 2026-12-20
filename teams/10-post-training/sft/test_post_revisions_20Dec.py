"""SFT per-set pins (20 Dec, after #2343): post_revisions_20Dec.json pins the SFT sources the 18 Dec plan excluded for no pin, and post_plan_production_20Dec.json
is what post_plan_build makes from it. The 18 Dec pins are kept as they were; the sets left unpinned are listed with a reason and stay excluded."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import post_plan as pp  # noqa: E402
import post_plan_build as ppb  # noqa: E402

DICT = "12940ddad79d98e00068bdf351dbc34f73f44f40104ffba75be372df45189584"
REV20, REV18 = HERE / "post_revisions_20Dec.json", HERE / "post_revisions_18Dec.json"


def test_the_committed_20dec_plan_is_what_the_builder_makes_and_passes_the_check():
    committed = json.loads((HERE / "post_plan_production_20Dec.json").read_text())
    fresh = ppb.build(REV20, DICT, "era-v5-10t-run2", frozen_at=committed["frozen_at"])
    assert committed == fresh
    pp.check(fresh, REV20)


def test_the_18dec_pins_are_unchanged_and_every_new_pin_is_a_full_commit():
    old, new = json.loads(REV18.read_text())["datasets"], json.loads(REV20.read_text())["datasets"]
    assert all(new[k]["sha"] == v["sha"] for k, v in old.items())
    added = {k: v for k, v in new.items() if k not in old}
    assert added and all(pp.HEX40.fullmatch(v["sha"]) and v["pinned"].startswith("2026-12-20") and "hub_licence_tags" in v for v in added.values())


def test_the_sets_left_unpinned_say_why_and_stay_out_of_the_plan():
    rev = json.loads(REV20.read_text())
    plan = json.loads((HERE / "post_plan_production_20Dec.json").read_text())
    held = rev["not_pinned"]
    assert held and all(h["reason"] and h["source"] not in rev["datasets"] for h in held.values())
    assert set(held) <= set(plan["excluded"]) and not set(held) & {s["id"] for s in plan["sets"]}
    assert {"sft-indic-gsm8k-tamil-all", "sft-indic-telugu-multitask-77k-all"} <= set(held)     # licence cell says excluded (benchmark): TSAI to confirm


def test_only_sets_excluded_for_a_pin_on_18dec_were_added_and_no_selected_set_was_lost():
    p18 = json.loads((HERE / "post_plan_production_18Dec.json").read_text())
    p20 = json.loads((HERE / "post_plan_production_20Dec.json").read_text())
    ids18, ids20 = {s["id"] for s in p18["sets"]}, {s["id"] for s in p20["sets"]}
    assert ids18 <= ids20
    assert all(p18["excluded"].get(i, "").startswith("no 40-hex pin for ") for i in ids20 - ids18)
