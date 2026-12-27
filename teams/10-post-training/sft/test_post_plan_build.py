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


def _math_tasks(path, ids):
    path.write_text("".join(json.dumps({"id": i, "kind": "math", "problem": f"p{i}", "answer": "1"}) + "\n" for i in ids), encoding="utf-8")


def test_t10_readiness_rl_roots_come_from_the_validator_and_match_what_the_release_check_recomputes(tmp_path):
    """The roots a plan carries are exactly what post_validate.rl_tasks recomputes on the same file, so a production plan with them validates COMPLETE."""
    import hashlib
    import post_validate as pv
    f = tmp_path / "tasks.jsonl"
    _math_tasks(f, ["b", "a", "c"])
    close_form = hashlib.sha256("".join(f"{i}\n" for i in ["a", "b", "c"]).encode()).hexdigest()
    roots = ppb.roots_from_tasks(f, 3, close_form)
    assert roots["expected_ids_sha256"] == hashlib.sha256("a\nb\nc".encode()).hexdigest() != close_form      # the two digest forms differ
    st, _msg, ev = pv.rl_tasks({"expected": 3, **roots}, f, {"mode": "production"})
    assert st == "COMPLETE" and ev["content_sha256"] == roots["expected_content_sha256"]


def test_t10_readiness_rl_roots_refuse_a_file_that_is_not_the_reviewed_split(tmp_path):
    f = tmp_path / "tasks.jsonl"
    _math_tasks(f, ["a", "b", "c"])
    with pytest.raises(SystemExit, match="not the reviewed split"):
        ppb.roots_from_tasks(f, 3, hashlib_close(["a", "b", "x"]))
    with pytest.raises(SystemExit, match="INCOMPLETE"):
        ppb.roots_from_tasks(f, 4)


def hashlib_close(ids):
    import hashlib
    return hashlib.sha256("".join(f"{i}\n" for i in sorted(ids)).encode()).hexdigest()


def test_t10_readiness_the_cli_takes_roots_from_the_task_file_and_clears_the_rl_blocker(tmp_path, monkeypatch):
    close = json.loads((ppb.RL / "rl_data_v1_close.json").read_text())["parts"]["code"]
    ids = [f"t{i}" for i in range(5)]
    f = tmp_path / "tasks.jsonl"
    _math_tasks(f, ids)
    fake = {"set": close["set"], "train_pool_tasks": 5, "train_pool_ids_sha256": hashlib_close(ids)}
    real = ppb.roots_from_tasks
    monkeypatch.setattr(ppb, "roots_from_tasks", lambda p, n, d: real(p, fake["train_pool_tasks"], fake["train_pool_ids_sha256"]))
    out = tmp_path / "plan.json"
    assert ppb.main(["--revisions", str(HERE / "post_revisions_18Dec.json"), "--dictionary-sha256", DICT, "--run-id", "r", "--frozen-at", "1", "--out", str(out),
                     "--roots-from-tasks", str(f)]) == 0
    plan = json.loads(out.read_text())
    rl = next(s for s in plan["sets"] if s["stage"] == "rl")
    assert rl["expected_ids_sha256"] and rl["expected_content_sha256"]
    assert not any(b.startswith(close["set"]) for b in plan["production_blockers"])
    with pytest.raises(SystemExit, match="exclude each other"):
        ppb.main(["--revisions", str(HERE / "post_revisions_18Dec.json"), "--dictionary-sha256", DICT, "--run-id", "r", "--out", str(out),
                  "--roots", str(f), "--roots-from-tasks", str(f)])


def test_data_run_20dec_the_hold_list_leaves_the_held_sets_out_with_their_reasons_and_the_rest_reconcile(tmp_path):
    """The 20 Dec selection: 120 pinned SFT sets, 105 candidates, 15 held. Every held set is in `excluded` with its reason and in `held`; planned and excluded never overlap; the CSV
    names exactly the 120 sets of the 20 Dec plan with the pins of the 20 Dec revisions."""
    import csv
    rows = list(csv.DictReader(open(HERE / "post_selection_20Dec.csv", encoding="utf-8", newline="")))
    plan20 = json.loads((HERE / "post_plan_production_20Dec.json").read_text(encoding="utf-8"))
    assert {r["set_id"] for r in rows} == {s["id"] for s in plan20["sets"] if s["stage"] == "sft"} and len(rows) == 120
    revs = json.loads((HERE / "post_revisions_20Dec.json").read_text(encoding="utf-8"))["datasets"]
    assert all(revs[r["repo"]]["sha"] == r["revision"] for r in rows)
    held = {r["set_id"]: r["reason"] for r in rows if r["recommendation"] == "HOLD"}
    assert len(held) == 15 and sum(r["recommendation"] == "CANDIDATE" for r in rows) == 105
    out = tmp_path / "plan.json"
    assert ppb.main(["--revisions", str(HERE / "post_revisions_20Dec.json"), "--dictionary-sha256", "12940ddad79d98e00068bdf351dbc34f73f44f40104ffba75be372df45189584",
                    "--run-id", "era-v5-10t-run2", "--frozen-at", "1", "--hold-csv", str(HERE / "post_selection_20Dec.csv"), "--out", str(out)]) in (0, None)
    plan = json.loads(out.read_text(encoding="utf-8"))
    sft = {s["id"] for s in plan["sets"] if s["stage"] == "sft"}
    assert len(sft) == 105 and not sft & set(held) and sorted(held) == plan["held"]
    assert all(plan["excluded"][h].startswith("held for the first release: ") and held[h] in plan["excluded"][h] for h in held)
    assert {r["set_id"] for r in rows} == sft | set(held)                                    # disjoint and exhaustive over the 120


def test_data_run_20dec_a_hold_naming_an_unknown_set_is_refused(tmp_path):
    bad = tmp_path / "h.csv"
    bad.write_text("set_id,recommendation,reason\nsft-not-a-set,HOLD,x\n")
    with pytest.raises(SystemExit, match="not pinned SFT sets"):
        ppb.main(["--revisions", str(HERE / "post_revisions_20Dec.json"), "--dictionary-sha256", "12940ddad79d98e00068bdf351dbc34f73f44f40104ffba75be372df45189584",
                 "--run-id", "r", "--frozen-at", "1", "--hold-csv", str(bad), "--out", str(tmp_path / "p.json")])


def _selection(tmp_path, edit):
    """The committed 20 Dec selection with one edit applied, written to tmp_path."""
    import csv
    with open(HERE / "post_selection_20Dec.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    fields = list(rows[0])
    edit(rows)
    out = tmp_path / "sel.csv"
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(rows)
    return out


def _build_with(tmp_path, csv_path):
    return ppb.main(["--revisions", str(HERE / "post_revisions_20Dec.json"), "--dictionary-sha256", DICT, "--run-id", "r", "--frozen-at", "1",
                     "--hold-csv", str(csv_path), "--out", str(tmp_path / "p.json")])


def _set(sid, **kw):
    def edit(rows):
        for r in rows:
            if r["set_id"] == sid:
                r.update(kw)
    return edit


@pytest.mark.parametrize("edit,match", [
    (_set("sft-chat-openhermes-2-5", recommendation="HLOD"), "is not CANDIDATE or HOLD"),       # a typo would plan a held set
    (_set("sft-chat-openhermes-2-5", recommendation=""), "is not CANDIDATE or HOLD"),
    (_set("sft-chat-openhermes-2-5", reason=" "), "HOLD without a reason"),
    (_set("sft-chat-openhermes-2-5", revision="0" * 40), "is not the --revisions pin"),       # a selection made against other pins
    (lambda rows: rows.append(dict(rows[0])), "named twice"),
    (lambda rows: rows.append(dict(rows[0], set_id="sft-not-a-set", recommendation="CANDIDATE")), "CANDIDATE sets that are not pinned SFT sets"),
])
def test_t10_hold_csv_a_slip_in_the_selection_is_refused_not_planned(tmp_path, edit, match):
    with pytest.raises(SystemExit, match=match):
        _build_with(tmp_path, _selection(tmp_path, edit))
    assert not (tmp_path / "p.json").exists()


def test_t10_hold_csv_the_committed_selection_still_builds_the_same_plan(tmp_path):
    """The checks change nothing for the committed CSV: same 105 planned, 15 held as before."""
    assert _build_with(tmp_path, HERE / "post_selection_20Dec.csv") in (0, None)
    plan = json.loads((tmp_path / "p.json").read_text(encoding="utf-8"))
    assert sum(s["stage"] == "sft" for s in plan["sets"]) == 105 and len(plan["held"]) == 15
