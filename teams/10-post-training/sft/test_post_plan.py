"""post_plan.py: a run is a frozen, checked plan; empty, unknown, repeated, unpinned or refused sets fail BEFORE conversion; completion is reconciled from published results (POST-001, POST-002)."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import convert  # noqa: E402
import post_plan as pp  # noqa: E402
import sft_run_state as st  # noqa: E402

LIM = {"budget_gb": 30, "global_budget_gb": 800, "max_hub_gb": 60, "threads": 4, "roll_mb": 400}
SET = "sft-code-commitpackft"


def write(tmp_path, sets, limits=LIM, excluded=None, pins=None):
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"schema": "era-post-plan/1", "run_id": "r1", "limits": limits, "sets": sets, "excluded": excluded or {}, "frozen_at": 1.0}))
    repo = convert.licence_row(SET)["source"]
    rev = tmp_path / "rev.json"
    rev.write_text(json.dumps({"datasets": pins if pins is not None else {repo: {"sha": "a" * 40}}}))
    return plan, rev


def test_a_runnable_plan_lists_its_sets_with_a_final_newline(tmp_path, capsys):
    plan, rev = write(tmp_path, [{"id": SET, "stage": "sft"}])
    assert pp.main(["check", "--plan", str(plan), "--revisions", str(rev)]) == 0
    assert capsys.readouterr().out == SET + "\n"


@pytest.mark.parametrize("sets,pins,why", [
    ([], None, "selects no set"),
    ([{"id": SET, "stage": "sft"}, {"id": SET, "stage": "sft"}], None, "repeated"),
    ([{"id": "sft-does-not-exist", "stage": "sft"}], None, "no SFT adapter"),
    ([{"id": SET, "stage": "sft"}], {}, "no 40-hex pin"),
    ([{"id": SET, "stage": "tool"}], None, "is not one of"),
    ([{"id": "pref-x", "stage": "preference"}], None, "must name its final output"),
    ([{"id": "rl-x", "stage": "rl", "artifact": "tasks", "output": "a.jsonl"}], None, "how many items"),
    ([{"id": "rl-x", "stage": "rl", "artifact": "tasks", "expected": 1, "output": "a.jsonl"}, {"id": "rl-y", "stage": "rl", "artifact": "tasks", "expected": 1, "output": "a.jsonl"}], None, "aliased outputs"),
    ([{"id": "rl-g", "stage": "rl", "artifact": "graded", "expected": 1, "output": "g.json", "model_id": "unknown", "k": 8}], None, "immutable model_id"),
    ([{"id": "unknown-preference", "stage": "preference", "expected": 1, "output": "p.json", "revision": "a" * 40, "dictionary_sha256": "b" * 64}], None, "no preference converter"),
])
def test_bad_plans_fail_before_any_conversion(tmp_path, sets, pins, why, capsys):
    plan, rev = write(tmp_path, sets, pins=pins)
    assert pp.main(["check", "--plan", str(plan), "--revisions", str(rev)]) == 2
    assert why in capsys.readouterr().err


def test_a_set_refused_by_the_licence_gate_fails_the_plan(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(convert, "check_allowed", lambda row: (_ for _ in ()).throw(SystemExit("decision EXCLUDED")))
    plan, rev = write(tmp_path, [{"id": SET, "stage": "sft"}])
    assert pp.main(["check", "--plan", str(plan), "--revisions", str(rev)]) == 2
    assert "licence gate refuses" in capsys.readouterr().err


def test_limits_come_from_the_plan_and_missing_ones_are_refused(tmp_path, capsys):
    plan, _ = write(tmp_path, [{"id": SET, "stage": "sft"}])
    assert pp.main(["limits", "--plan", str(plan), "--key", "global_budget_gb"]) == 0 and capsys.readouterr().out == "800\n"
    plan2, _ = write(tmp_path, [{"id": SET, "stage": "sft"}], limits={"budget_gb": 30})
    assert pp.main(["limits", "--plan", str(plan2), "--key", "budget_gb"]) == 2


def published(out, sid="sft-a", complete=True, damage=False):
    folder = out / sid / "ff"
    folder.mkdir(parents=True)
    gz = folder / f"{sid}.part0000.jsonl.gz"
    gz.write_bytes(b"x" * 50)
    rec = {"name": gz.name, "plain_bytes": 1, "plain_sha256": "0" * 64, "gz_bytes": 50, "gz_sha256": st.sha256_file(gz)}
    st.publish(folder, sid, [rec], "f" * 64)
    st.write_json(folder / "RUN_STATUS.json", {"status": "COMPLETE" if complete else "CAP_STOP", "complete": complete})
    if damage:
        gz.write_bytes(b"y" * 50)


def test_reconcile_completes_only_for_published_hash_verified_sets(tmp_path, capsys):
    out = tmp_path / "out"
    plan, _ = write(tmp_path, [{"id": "sft-a", "stage": "sft"}, {"id": "sft-b", "stage": "sft"}, {"id": "rl-c", "stage": "rl", "artifact": "tasks", "expected": 2, "output": "rl/c.tasks.jsonl"}])
    published(out, "sft-a")
    assert pp.main(["reconcile", "--plan", str(plan), "--out-dir", str(out)]) == 1
    o = capsys.readouterr().out
    assert "NOT_COMPLETE sft-b: MISSING" in o and "NOT_COMPLETE rl-c: MISSING" in o and "INCOMPLETE 1 of 3" in o
    published(out, "sft-b")
    (out / "rl").mkdir()
    (out / "rl/c.tasks.jsonl").write_text('{"id": "t1"}\n{"id": "t2"}\n')
    assert pp.main(["reconcile", "--plan", str(plan), "--out-dir", str(out)]) == 0


def test_a_cap_stopped_or_corrupted_set_is_not_complete(tmp_path, capsys):
    out = tmp_path / "out"
    plan, _ = write(tmp_path, [{"id": "sft-a", "stage": "sft"}, {"id": "sft-b", "stage": "sft"}])
    published(out, "sft-a", complete=False)
    published(out, "sft-b", damage=True)
    assert pp.main(["reconcile", "--plan", str(plan), "--out-dir", str(out)]) == 1
    o = capsys.readouterr().out
    assert "sft-a: INCOMPLETE" in o and "sft-b: CORRUPT" in o


def test_d3_completes_only_when_its_selection_verifies_against_the_fetched_shards(tmp_path, capsys):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "02-data-b" / "pipeline" / "run"))
    pytest.importorskip("numpy")
    pytest.importorskip("pyarrow")
    import d3_select as d3
    import test_d3_select as t3
    root = tmp_path / "root"
    objs = t3.shard(root, "p1", "a1", "s", [500, 600])
    plan_file = tmp_path / "winning_plan.json"
    plan_file.write_text(json.dumps({"objects": objs}))
    d3.select(plan_file, root, tmp_path / "out" / "d3sel", 100, dictionary_sha256=t3.DICT)
    plan, _ = write(tmp_path, [{"id": "d3-long", "stage": "d3", "output": "d3sel", "shard_root": str(root)}])
    assert pp.main(["reconcile", "--plan", str(plan), "--out-dir", str(tmp_path / "out")]) == 0
    b = next(o for o in objs if o["key"].endswith(".bin"))
    f = root / b["key"]
    raw = bytearray(f.read_bytes())
    raw[-8] ^= 1
    f.write_bytes(bytes(raw))                                                          # a shard payload changed after selection
    assert pp.main(["reconcile", "--plan", str(plan), "--out-dir", str(tmp_path / "out")]) == 1
    assert "d3-long: INCOMPLETE" in capsys.readouterr().out


# ---- review a91c74fc POST-001/002: the stale published=false file must never complete three unknown sets ----
def test_the_reviewers_false_success_three_unknown_sets_sharing_one_stale_failed_file_is_refused(tmp_path, capsys):
    out = tmp_path / "out"
    out.mkdir()
    (out / "old.json").write_text(json.dumps({"published": False, "unresolved": 1}))
    sets = [{"id": "unknown-" + s, "stage": s, "output": "old.json", "expected": 1, **({"revision": "a" * 40, "dictionary_sha256": "b" * 64} if s == "preference" else {}),
             **({"artifact": "graded", "model_id": "m1", "k": 8} if s == "rl" else {})} for s in ("preference", "rl", "swe")]
    plan, rev = write(tmp_path, sets)
    assert pp.main(["check", "--plan", str(plan), "--revisions", str(rev)]) == 2                 # unknown preference id and aliased outputs: refused before work
    err = capsys.readouterr().err
    assert "aliased outputs" in err and "no preference converter" in err
    res = pp.reconcile(pp.load(plan), out, evidence={})                                            # even reconciled directly, none is COMPLETE
    assert all(v[0] != "COMPLETE" for v in res.values())


def _plan_for(tmp_path, s):
    plan, rev = write(tmp_path, [s])
    return pp.load(plan), plan


def test_rl_graded_needs_published_zero_unresolved_the_planned_model_and_unique_rows(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    s = {"id": "rl-g", "stage": "rl", "artifact": "graded", "expected": 2, "output": "g.json", "model_id": "m1", "k": 8}
    plan, _ = _plan_for(tmp_path, s)
    ok = {"published": True, "unresolved_ids": [], "model_id": "m1", "k": 8, "tasks": 2, "rows": [{"id": "a"}, {"id": "b"}]}
    for bad, why in ((dict(ok, published=False, unresolved_ids=["a"]), "INCOMPLETE"), (dict(ok, model_id="unknown"), "INVALID"), (dict(ok, rows=[{"id": "a"}, {"id": "a"}]), "INCOMPLETE")):
        (out / "g.json").write_text(json.dumps(bad))
        assert pp.reconcile(plan, out, evidence={})["rl-g"][0] == why
    (out / "g.json").write_text(json.dumps(ok))
    ev = {}
    assert pp.reconcile(plan, out, evidence=ev)["rl-g"][0] == "COMPLETE" and ev["rl-g"]["model_id"] == "m1"


def test_an_artifact_older_than_the_plan_is_stale(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    s = {"id": "rl-t", "stage": "rl", "artifact": "tasks", "expected": 1, "output": "t.jsonl"}
    (out / "t.jsonl").write_text('{"id": "x"}\n')
    plan, _ = _plan_for(tmp_path, s)
    plan["frozen_at"] = (out / "t.jsonl").stat().st_mtime + 100
    assert pp.reconcile(plan, out, evidence={})["rl-t"][0] == "STALE"


def test_swe_needs_every_expected_environment_approved(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    s = {"id": "swe-1", "stage": "swe", "expected": 2, "output": "j.jsonl"}
    plan, _ = _plan_for(tmp_path, s)
    (out / "j.jsonl").write_text('{"id": "a", "status": "approved"}\n{"id": "b", "status": "built"}\n')
    assert pp.reconcile(plan, out, evidence={})["swe-1"][0] == "INCOMPLETE"
    (out / "j.jsonl").write_text('{"id": "a", "status": "approved"}\n{"id": "b", "status": "failed"}\n{"id": "b", "status": "approved"}\n')
    assert pp.reconcile(plan, out, evidence={})["swe-1"][0] == "COMPLETE"      # the LAST record of an id decides


def test_the_receipt_binds_the_plan_and_every_artifact(tmp_path, capsys):
    out = tmp_path / "out"
    (out / "rl").mkdir(parents=True)
    (out / "rl/t.jsonl").write_text('{"id": "x"}\n')
    plan, _ = write(tmp_path, [{"id": "rl-t", "stage": "rl", "artifact": "tasks", "expected": 1, "output": "rl/t.jsonl"}])
    rc = pp.main(["reconcile", "--plan", str(plan), "--out-dir", str(out), "--receipt", str(tmp_path / "R.json")])
    r = json.loads((tmp_path / "R.json").read_text())
    assert rc == 0 and r["schema"] == "era-post-receipt/1" and r["complete"] and r["sets"]["rl-t"]["evidence"]["tasks"] == 1 and len(r["digest"]) == 64


def test_a_current_pointer_and_manifest_with_no_fingerprint_are_not_complete(tmp_path):
    out = tmp_path / "out"
    published(out, "sft-a")
    cur = out / "sft-a" / "CURRENT"
    c = json.loads(cur.read_text())
    c.pop("fingerprint", None)
    cur.write_text(json.dumps(c))
    man = next((out / "sft-a" / c["folder"]).glob("*.PARTS.json"))
    m = json.loads(man.read_text())
    m.pop("fingerprint", None)
    man.write_text(json.dumps(m))
    assert pp.sft_result(out, "sft-a")[0] == "INCOMPLETE"       # two absent values are not equal fingerprints
