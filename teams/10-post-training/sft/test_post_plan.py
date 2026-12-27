"""post_plan.py: a run is a frozen, checked plan; empty, unknown, repeated, unpinned or refused sets fail BEFORE conversion; completion is reconciled from published results (POST-001, POST-002)."""
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'rl-data'))
import convert  # noqa: E402
import post_plan as pp  # noqa: E402
import sft_run_state as st  # noqa: E402

LIM = {"budget_gb": 30, "global_budget_gb": 800, "max_hub_gb": 60, "threads": 4, "roll_mb": 400}
SET = "sft-code-commitpackft"


def write(tmp_path, sets, limits=LIM, excluded=None, pins=None, freeze=True):
    import hashlib
    plan = tmp_path / "plan.json"
    repo = convert.licence_row(SET)["source"]
    rev = tmp_path / "rev.json"
    rev.write_text(json.dumps({"datasets": pins if pins is not None else {repo: {"sha": "a" * 40}}}))
    frozen = {"revisions_sha256": hashlib.sha256(rev.read_bytes()).hexdigest()} if freeze else {}
    plan.write_text(json.dumps({"schema": "era-post-plan/1", "run_id": "r1", "limits": limits, "sets": sets, "excluded": excluded or {}, "frozen_at": 1.0, "production_ready": True, "production_blockers": [], **frozen}))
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
    (out / "rl/c.tasks.jsonl").write_text('{"id": "t1", "kind": "math", "problem": "p", "answer": "a"}\n{"id": "t2", "kind": "math", "problem": "p2", "answer": "a"}\n')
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
    ok = {"published": True, "unresolved_ids": [], "model_id": "m1", "k": 8, "tasks": 2, "rows": [{"id": "a", "scored": 8, "solved": 3, "decision": "keep"}, {"id": "b", "scored": 8, "solved": 0, "decision": "too_hard"}]}
    row = ok["rows"][0]
    for bad, why in ((dict(ok, published=False, unresolved_ids=["a"]), "INCOMPLETE"), (dict(ok, model_id="unknown"), "INVALID"), (dict(ok, rows=[row, row]), "INCOMPLETE"),
                     (dict(ok, rows=[{"id": "a"}, {"id": "b"}]), "INVALID"), (dict(ok, rows=[dict(row, scored=7), ok["rows"][1]]), "INVALID"), (dict(ok, rows=[dict(row, solved=9), ok["rows"][1]]), "INVALID")):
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
    (out / "rl/t.jsonl").write_text('{"id": "x", "kind": "math", "problem": "p", "answer": "a"}\n')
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


def test_review_c3c7b77c_an_id_only_task_and_an_empty_graded_row_are_not_complete(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    s = {"id": "rl-t", "stage": "rl", "artifact": "tasks", "expected": 1, "output": "t.jsonl"}
    plan, _ = _plan_for(tmp_path, s)
    (out / "t.jsonl").write_text('{"id": "only-id"}\n')
    assert pp.reconcile(plan, out, evidence={})["rl-t"][0] == "INVALID"
    (out / "t.jsonl").write_text('{"id": "x", "kind": "math", "problem": "p"}\n')
    assert pp.reconcile(plan, out, evidence={})["rl-t"][0] == "INVALID"                  # no verifier input


def test_review_c3c7b77c_a_production_receipt_needs_a_verified_publication_and_evidence(tmp_path):
    out = tmp_path / "out"
    published(out, "sft-a")
    plan, _ = write(tmp_path, [{"id": "sft-a", "stage": "sft"}])
    pub = tmp_path / "pub.tsv"
    r = tmp_path / "R.json"
    assert pp.main(["reconcile", "--plan", str(plan), "--out-dir", str(out), "--receipt", str(r), "--mode", "production", "--publication", str(pub)]) == 1      # nothing published
    pub.write_text("sft-a\ts3://x/sft-a/f\t1\n")                                                                      # verified but bound to no digest of what was read back
    assert pp.main(["reconcile", "--plan", str(plan), "--out-dir", str(out), "--receipt", str(r), "--mode", "production", "--publication", str(pub)]) == 1
    assert any("not bound to a digest" in g for g in json.loads(r.read_text())["gaps"])
    ev = {}
    pp.sft_result(out, "sft-a", ev)
    pub.write_text("sft-a\ts3://x/sft-a/f\t1\t" + "\t".join(ev["sft-a"][k] for k in ("parts_manifest_sha256", "run_status_sha256", "current_sha256")) + "\n")
    assert pp.main(["reconcile", "--plan", str(plan), "--out-dir", str(out), "--receipt", str(r), "--mode", "production", "--publication", str(pub)]) == 0
    d = json.loads(r.read_text())
    assert d["mode"] == "production" and d["complete"] and d["sets"]["sft-a"]["evidence"]["fingerprint"] and d["digest"] == pp.receipt_digest(d)


def _graded(tmp_path, rows, k=2, **plan_kw):
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    s = {"id": "rl-g", "stage": "rl", "artifact": "graded", "expected": len(rows), "output": "g.json", "model_id": "a" * 64, "k": k, **plan_kw}
    plan, _ = _plan_for(tmp_path, s)
    (out / "g.json").write_text(json.dumps({"published": True, "unresolved_ids": [], "model_id": "a" * 64, "k": k, "tasks": len(rows), "rows": rows}))
    return pp.reconcile(plan, out, evidence={})["rl-g"]


def test_review_ce28edf1_every_real_filter_decision_is_accepted_and_an_impossible_one_is_not(tmp_path):
    import filter as pf
    std = dict(id="s", kind="stdio", statement="Echo input", tests=[dict(input="1", output="1")])
    for vals, want in (([0, 0], "too_hard"), ([0, 1], "keep"), ([1, 1], "too_easy")):
        row = pf.run_filter([std], lambda prompt, seed, v=vals: str(v[seed - 1000]), 2, score=lambda task, text: dict(reward=int(text)), workers=1)[0]
        assert row["decision"] == want
        assert _graded(tmp_path / want if (tmp_path / want).mkdir() is None else tmp_path, [row])[0] == "COMPLETE"
    bad = dict(row, decision="keep")                                                         # 2/2 cannot be keep
    (tmp_path / "bad").mkdir()
    assert _graded(tmp_path / "bad", [bad])[0] == "INVALID"


def test_review_ce28edf1_wrong_planned_ids_unresolved_rows_and_k1_are_refused(tmp_path):
    row = {"id": "s", "scored": 2, "solved": 1, "decision": "keep", "pass_rate": 0.5}
    for name, kw, rows, k, want in (("ids", {"expected_ids_sha256": "0" * 64}, [row], 2, "INVALID"), ("unres", {}, [dict(row, decision="unresolved")], 2, "INCOMPLETE"), ("k1", {}, [dict(row, scored=1, solved=1, decision="too_easy")], 1, "INVALID")):
        (tmp_path / name).mkdir()
        assert _graded(tmp_path / name, rows, k, **kw)[0] == want, name


def test_review_ce28edf1_one_contract_serves_the_filter_and_the_release(tmp_path):
    import filter as pf
    out = tmp_path / "out"
    out.mkdir()
    s = {"id": "rl-t", "stage": "rl", "artifact": "tasks", "expected": 1, "output": "t.jsonl"}
    plan, _ = _plan_for(tmp_path, s)
    for task, want in ((dict(id="s", kind="stdio", statement="Echo", tests=[dict(input="1", output="1")]), "COMPLETE"), (dict(id="m", kind="math", problem="1+1", answer="2"), "COMPLETE"),
                       (dict(id="x", prompt="p", answer="a"), "INVALID")):
        (out / "t.jsonl").write_text(json.dumps(task) + "\n")
        assert pp.reconcile(plan, out, evidence={})["rl-t"][0] == want
        try:
            pf.validate_task(task)
            ok = True
        except pf.SchemaError:
            ok = False
        assert ok == (want == "COMPLETE")                                                   # the filter and the release agree on every record


def test_review_ce28edf1_a_hidden_answer_never_reaches_the_prompt():
    import filter as pf
    t = dict(id="s", kind="stdio", statement="Echo input", tests=[dict(input="1", output="SENTINEL-HIDDEN")])
    m = dict(id="m", kind="math", problem="1+1", answer="SENTINEL-ANSWER")
    assert "SENTINEL" not in pf.validate_task(t).prompt(t) and "SENTINEL" not in pf.validate_task(m).prompt(m)


def _tasks_set(tmp_path, rows, **plan_extra):
    import hashlib
    import post_validate as pv
    f = tmp_path / "t.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    ids = sorted(r["id"] for r in rows)
    s = {"id": "rl-x", "stage": "rl", "artifact": "tasks", "expected": len(rows), "output": "t.jsonl", **plan_extra}
    return pv, s, f


def test_review_a5f5dc8f_one_task_repeated_under_many_ids_is_refused(tmp_path):
    rows = [{"id": f"t{i}", "kind": "stdio", "statement": "echo", "tests": [{"input": "1", "output": "1"}]} for i in range(50)]
    pv, s, f = _tasks_set(tmp_path, rows)
    assert pv.rl_tasks(s, f, {"frozen_at": 0})[0] == "INVALID"


def test_review_a5f5dc8f_a_production_rl_set_needs_both_immutable_roots_and_catches_swap_and_edit(tmp_path):
    import hashlib
    import task_schema as ts
    rows = [{"id": f"t{i}", "kind": "math", "problem": f"p{i}", "answer": str(i)} for i in range(4)]
    contents = {ts.content_sha256(r): r["id"] for r in rows}
    ids_root = hashlib.sha256("\n".join(sorted(r["id"] for r in rows)).encode()).hexdigest()
    pv, s, f = _tasks_set(tmp_path, rows)
    assert pv.rl_tasks(s, f, {"frozen_at": 0, "mode": "production"})[0] == "INVALID"                         # no roots frozen: not production
    s = dict(s, expected_ids_sha256=ids_root, expected_content_sha256=ts.content_root(contents))
    st, why, ev = pv.rl_tasks(s, f, {"frozen_at": 0, "mode": "production"})
    assert st == "COMPLETE" and ev["content_sha256"] == s["expected_content_sha256"]
    edited = [dict(r, answer="999") if r["id"] == "t2" else r for r in rows]                                  # an edited answer, same ids and count
    _, _, f2 = _tasks_set(tmp_path, edited)
    assert pv.rl_tasks(s, f2, {"frozen_at": 0, "mode": "production"})[0] == "INVALID"
    swapped = [dict(r, id={"t0": "t1", "t1": "t0"}.get(r["id"], r["id"])) for r in rows]                     # swapped ids: same id set, other content per id
    _, _, f3 = _tasks_set(tmp_path, swapped)
    assert pv.rl_tasks(s, f3, {"frozen_at": 0, "mode": "production"})[0] == "INVALID"


def test_review_a5f5dc8f_the_plan_freezes_the_revisions_file_and_names_what_blocks_production(tmp_path):
    import post_plan_build as ppb
    rev = HERE / "post_revisions_18Dec.json"
    plan = ppb.build(rev, "12940ddad79d98e00068bdf351dbc34f73f44f40104ffba75be372df45189584", "r", frozen_at=1.0)
    pp.check(plan, rev)
    assert plan["production_ready"] is False and len(plan["production_blockers"]) == 9                      # 8 preference thresholds + the RL roots
    other = tmp_path / "other.json"
    d = json.loads(rev.read_text())
    next(iter(d["datasets"].values()))["sha"] = "f" * 40                                                      # a different VALID pin
    other.write_text(json.dumps(d))
    with pytest.raises(pp.PlanRefused, match="not the one the plan froze"):
        pp.check(plan, other)
    ok = ppb.build(rev, "12940ddad79d98e00068bdf351dbc34f73f44f40104ffba75be372df45189584", "r", frozen_at=1.0, thresholds={s["id"]: 5000 for s in plan["sets"] if s["stage"] == "preference"},
                   roots={"rl-code-code-contests-noncf": {"expected_ids_sha256": "a" * 64, "expected_content_sha256": "b" * 64}})
    assert ok["production_ready"] is True and ok["production_blockers"] == []


def _pref_set(tmp_path, rows, n_declared=None):
    import hashlib
    sys.path.insert(0, str(HERE.parent / "adapters"))
    import preference_record as pr
    import post_validate as pv
    shard = tmp_path / "shard-00000.jsonl"
    shard.write_text("".join(json.dumps(r) + "\n" for r in rows))
    n = len(rows) if n_declared is None else n_declared
    man = {"schema": pr.SHARD_SCHEMA, "set": "pref-x", "revision": "a" * 40, "codec": {"dictionary": "d" * 64}, "pairs": n,
           "shards": [{"name": shard.name, "sha256": hashlib.sha256(shard.read_bytes()).hexdigest(), "pairs": n}]}
    (tmp_path / "m.json").write_text(json.dumps(man))
    return pv, {"id": "pref-x", "stage": "preference", "revision": "a" * 40, "dictionary_sha256": "d" * 64, "expected": 1}, tmp_path / "m.json", pr


def _pair(pr, i, chosen=(5, 6, 9), rejected=(7, 8, 9)):
    prov = {k: "x" for k in pr.PROVENANCE_KEYS}
    return pr.build_pair(f"p{i}", [1, 2, 3], list(chosen), list(rejected), stop_id=9, provenance=prov)


def test_review_a5f5dc8f_a_preference_shard_with_only_a_fixture_flag_is_refused_even_when_its_hash_and_counts_match(tmp_path):
    pv, s, m, pr = _pref_set(tmp_path, [{"fixture": True}])
    assert pv.preference(s, m, {"frozen_at": 0})[0] == "INVALID"


def test_review_a5f5dc8f_real_pairs_pass_and_duplicate_ids_identical_branches_and_count_lies_do_not(tmp_path):
    sys.path.insert(0, str(HERE.parent / "adapters"))
    import preference_record as pr
    pv, s, m, _ = _pref_set(tmp_path, [_pair(pr, 1), _pair(pr, 2, (5, 5, 9))])
    st, why, ev = pv.preference(s, m, {"frozen_at": 0})
    assert st == "COMPLETE", why
    pv, s, m, _ = _pref_set(tmp_path, [_pair(pr, 1), _pair(pr, 1, (4, 9))])
    assert pv.preference(s, m, {"frozen_at": 0})[0] == "INVALID" and "twice" in pv.preference(s, m, {"frozen_at": 0})[1]       # one pair id twice
    pv, s, m, _ = _pref_set(tmp_path, [_pair(pr, 1)], n_declared=3)
    assert pv.preference(s, m, {"frozen_at": 0})[0] == "INVALID"                                                                 # the manifest says 3, the shard holds 1
    bad = dict(_pair(pr, 3), rejected_actions=_pair(pr, 3)["chosen_actions"], rejected_suffix=_pair(pr, 3)["chosen_suffix"], rejected_mask=_pair(pr, 3)["chosen_mask"])
    pv, s, m, _ = _pref_set(tmp_path, [bad])
    assert pv.preference(s, m, {"frozen_at": 0})[0] == "INVALID"                                                                 # chosen equals rejected


def test_review_a5f5dc8f_a_production_preference_set_needs_an_approved_threshold(tmp_path):
    sys.path.insert(0, str(HERE.parent / "adapters"))
    import preference_record as pr
    pv, s, m, _ = _pref_set(tmp_path, [_pair(pr, 1)])
    assert pv.preference(s, m, {"frozen_at": 0, "mode": "production"})[0] == "INVALID"
    assert pv.preference(dict(s, expected_pairs_min=1), m, {"frozen_at": 0, "mode": "production"})[0] == "COMPLETE"


def test_review_0dbd759c_a_direct_production_reconcile_refuses_a_blocked_or_undeclared_plan(tmp_path):
    for extra in ({"production_ready": False, "production_blockers": ["x"]}, {"production_blockers": ["x"]}, {}):
        plan = tmp_path / "p.json"
        plan.write_text(json.dumps({"schema": "era-post-plan/1", "run_id": "r", "limits": {"budget_gb": 1, "global_budget_gb": 2, "max_hub_gb": 1, "threads": 1, "roll_mb": 1}, "sets": [{"id": "x", "stage": "rl", "artifact": "tasks", "expected": 1, "output": "o.jsonl"}], "frozen_at": 1.0, **extra}))
        with pytest.raises(SystemExit, match="POST_TRAINING_REFUSED"):
            pp.main(["reconcile", "--plan", str(plan), "--out-dir", str(tmp_path), "--mode", "production"])


def test_review_0dbd759c_a_preference_set_below_its_approved_minimum_is_incomplete_in_production(tmp_path):
    sys.path.insert(0, str(HERE.parent / "adapters"))
    import preference_record as pr
    pv, s, m, _ = _pref_set(tmp_path, [_pair(pr, 1), _pair(pr, 2, (5, 5, 9))])
    assert pv.preference(dict(s, expected_pairs_min=2), m, {"frozen_at": 0, "mode": "production"})[0] == "COMPLETE"
    st, why, _ = pv.preference(dict(s, expected_pairs_min=3), m, {"frozen_at": 0, "mode": "production"})
    assert st == "INCOMPLETE" and "minimum" in why
    for bad in (0, -1, True, "3", 2.5):
        assert pv.preference(dict(s, expected_pairs_min=bad), m, {"frozen_at": 0, "mode": "production"})[0] == "INVALID"


def test_data_a_review_swe_needs_the_exact_planned_id_set_not_just_the_count(tmp_path):
    import hashlib
    out = tmp_path / "out"
    out.mkdir()
    root = lambda ids: hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()
    s = {"id": "swe-1", "stage": "swe", "expected": 1, "output": "j.jsonl", "expected_ids_sha256": root(["env-a"])}
    plan, _ = _plan_for(tmp_path, s)
    (out / "j.jsonl").write_text('{"id": "env-b", "status": "approved"}\n')          # one approved environment, but another id
    status = pp.reconcile(plan, out, evidence={})["swe-1"]
    assert status[0] == "INVALID" and "planned id set" in status[1]
    (out / "j.jsonl").write_text('{"id": "env-a", "status": "approved"}\n')
    assert pp.reconcile(plan, out, evidence={})["swe-1"][0] == "COMPLETE"


def test_data_12_review_a_plan_without_the_revisions_freeze_is_refused_and_only_checks_something(tmp_path, capsys):
    plan, rev = write(tmp_path, [{"id": SET, "stage": "sft"}], freeze=False)
    assert pp.main(["check", "--plan", str(plan), "--revisions", str(rev)]) == 2
    plan, rev = write(tmp_path / "x" if (tmp_path / "x").mkdir() is None else tmp_path, [{"id": SET, "stage": "sft"}])
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(SystemExit, match="not a set of the plan"):
        pp.main(["reconcile", "--plan", str(plan), "--out-dir", str(out), "--only", "rl-mth-x"])
    with pytest.raises(SystemExit, match="writes no receipt"):
        pp.main(["reconcile", "--plan", str(plan), "--out-dir", str(out), "--only", SET, "--receipt", str(tmp_path / "R.json")])


def test_data_10_review_files_for_an_unknown_set_is_a_refusal_not_a_traceback(tmp_path):
    plan, rev = write(tmp_path, [{"id": SET, "stage": "sft"}])
    with pytest.raises(SystemExit, match="not a set of the plan"):
        pp.main(["files", "--plan", str(plan), "--rl-dir", str(tmp_path), "--set", "nope"])
