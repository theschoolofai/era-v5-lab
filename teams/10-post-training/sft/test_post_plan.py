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
    plan.write_text(json.dumps({"schema": "era-post-plan/1", "run_id": "r1", "limits": limits, "sets": sets, "excluded": excluded or {}}))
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
    plan, _ = write(tmp_path, [{"id": "sft-a", "stage": "sft"}, {"id": "sft-b", "stage": "sft"}, {"id": "pref-c", "stage": "preference", "output": "pref/c.manifest.json"}])
    published(out, "sft-a")
    assert pp.main(["reconcile", "--plan", str(plan), "--out-dir", str(out)]) == 1
    o = capsys.readouterr().out
    assert "NOT_COMPLETE sft-b: MISSING" in o and "NOT_COMPLETE pref-c: MISSING" in o and "INCOMPLETE 1 of 3" in o
    published(out, "sft-b")
    (out / "pref").mkdir()
    (out / "pref/c.manifest.json").write_text("{}")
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
    import hashlib
    import io
    import d3_select as d3
    np = pytest.importorskip("numpy")
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    def put(key, data):
        f = tmp_path / "root" / key
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(data)
        return {"key": key, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(), "part": "p1"}
    b, t = io.BytesIO(), io.BytesIO()
    np.save(b, np.array([0, 500, 1100], dtype="int64"))
    pq.write_table(pa.table({"doc_id": ["a", "b"], "n_tokens": [500, 600], "source_family": ["f", "f"]}), t)
    objs = [put("out/p1/a1/s.docs.parquet", t.getvalue()), put("out/p1/a1/s.idx.npy", b.getvalue()), put("out/p1/a1/s.bin", b"\0" * 2200)]
    plan_file = tmp_path / "winning_plan.json"
    plan_file.write_text(json.dumps({"objects": objs}))
    d3.select(plan_file, tmp_path / "root", tmp_path / "out" / "d3sel", 100)
    plan, _ = write(tmp_path, [{"id": "d3-long", "stage": "d3", "output": "d3sel", "shard_root": str(tmp_path / "root")}])
    assert pp.main(["reconcile", "--plan", str(plan), "--out-dir", str(tmp_path / "out")]) == 0
    (tmp_path / "root" / objs[2]["key"]).write_bytes(b"\1" * 2200)                    # a shard payload changed after selection
    assert pp.main(["reconcile", "--plan", str(plan), "--out-dir", str(tmp_path / "out")]) == 1
    assert "d3-long: INCOMPLETE" in capsys.readouterr().out
