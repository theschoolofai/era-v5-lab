import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import post_plan as pp  # noqa: E402
import post_plan_build as ppb  # noqa: E402

DICT = "12940ddad79d98e00068bdf351dbc34f73f44f40104ffba75be372df45189584"


def test_the_production_plan_is_built_from_the_registry_and_passes_the_same_check_the_wrapper_runs():
    plan = ppb.build(HERE / "post_revisions_18Dec.json", DICT, "era-v5-10t-run2", frozen_at=1797000000)
    pp.check(plan, HERE / "post_revisions_18Dec.json")
    stages = [s["stage"] for s in plan["sets"]]
    assert stages.count("sft") >= 30 and stages.count("preference") == 8 and stages.count("rl") == 1
    assert all(plan["excluded"][k] for k in plan["excluded"])                              # every registered set that is not selected says why
    ids = {s["id"] for s in plan["sets"]}
    assert not ids & set(plan["excluded"])                                                  # selected and excluded never overlap
    assert "rl-math-hendrycks-math-train" in plan["excluded"] and not any("heldout" in i for i in ids)


def test_the_committed_plan_is_what_the_builder_makes_today():
    committed = json.loads((HERE / "post_plan_production_18Dec.json").read_text())
    fresh = ppb.build(HERE / "post_revisions_18Dec.json", DICT, "era-v5-10t-run2", frozen_at=committed["frozen_at"])
    assert committed == fresh


def test_a_graded_set_needs_an_immutable_checkpoint_and_swe_needs_a_planned_id_list(tmp_path):
    ids = tmp_path / "swe.json"
    ids.write_text(json.dumps(["a", "b", "c"]))
    plan = ppb.build(HERE / "post_revisions_18Dec.json", DICT, "r", frozen_at=1.0, model_id="a" * 64, k=8, swe_ids=ids)
    pp.check(plan, HERE / "post_revisions_18Dec.json")
    g = next(s for s in plan["sets"] if s.get("artifact") == "graded")
    assert g["model_id"] == "a" * 64 and g["k"] == 8
    swe = next(s for s in plan["sets"] if s["stage"] == "swe")
    assert swe["expected"] == 3 and len(swe["expected_ids_sha256"]) == 64
    with pytest.raises(pp.PlanRefused):
        pp.check(ppb.build(HERE / "post_revisions_18Dec.json", DICT, "r", frozen_at=1.0, model_id="unknown", k=8), HERE / "post_revisions_18Dec.json")


def test_data_10_review_each_preference_set_has_its_own_output_folder():
    import json as _j
    plan = _j.loads((Path(__file__).resolve().parent / "post_plan_production_18Dec.json").read_text())
    outs = [s["output"] for s in plan["sets"] if s["stage"] == "preference"]
    assert outs and all(o.startswith("pref/") and o.endswith("/manifest.json") and o.count("/") == 2 for o in outs)
    assert len({o.split("/")[1] for o in outs}) == len(outs)          # one folder per set: two sets never share shard-00000.jsonl
