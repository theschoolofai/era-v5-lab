"""CPU tests for the proposed v3 effort manifest: the 15 indic slots from Team 10's eval-only templates, the indic checker,
the category filter and the Stage C subset. No model and no network (the indic templates are in this tree).
Run: python -m pytest teams/10-post-training/eval/test_effort_suite_v3.py -q -p no:cacheprovider"""
import json
import re
import shutil
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import effort_suite as E  # noqa: E402

V3 = HERE / "effort_manifest_v3_proposed.json"


@pytest.fixture(scope="module")
def m3():
    return E.load_manifest(V3)


def _indic(m):
    return [s for s in m["slots"] if s["category"] == "indic"]


def test_v3_is_sealed_with_every_slot_resolved(m3):
    assert m3["suite"] == "g10-effort-dev-v3-proposed"
    assert all(s["status"] == "resolved" for s in m3["slots"]) and len(m3["slots"]) == 100
    assert {c: sum(s["category"] == c for s in m3["slots"]) for c in E.COMPOSITION} == E.COMPOSITION


def test_v3_keeps_every_v2_slot_unchanged():
    v2 = json.loads((HERE / "effort_manifest_v2_proposed.json").read_text(encoding="utf-8"))
    v3 = json.loads(V3.read_text(encoding="utf-8"))
    old = {s["slot"]: s for s in v2["slots"] if s["category"] != "indic"}
    new = {s["slot"]: s for s in v3["slots"] if s["category"] != "indic"}
    assert old == new


def test_indic_slots_are_eval_only_templates_one_item_each(m3):
    gen, _ = E._indic_modules()
    tpls = {t["id"]: t for t in gen.load_templates(E.INDIC_DIR / E.INDIC_FILE)}
    groups = [s["group"] for s in _indic(m3)]
    assert len(groups) == 15 and len(set(groups)) == 15
    assert all(tpls[g]["eligibility"] == "eval" for g in groups)        # never a training template


def test_the_builder_is_deterministic(tmp_path, m3):
    out = tmp_path / "v3.json"
    assert E.main(["build-v3-manifest", "--out", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["manifest_sha256"] == m3["manifest_sha256"]


def test_indic_prompts_resolve_and_no_answer_is_stored_in_the_manifest(m3):
    prompts = E.resolve_prompts(m3, {}, slots={s["slot"] for s in _indic(m3)})
    assert len(prompts) == 15
    blob = re.sub(r"[0-9a-f]{64}", "", json.dumps(_indic(m3), ensure_ascii=False))  # hashes hold digit runs
    for p in prompts.values():
        assert all(str(a) not in blob for a in p.task["accepted"] if len(str(a)) > 2)  # answers live in the checker only


def test_review_sheet_prompts_are_never_drawn(m3):
    excluded = E._indic_excluded(E.INDIC_DIR)
    gen, _ = E._indic_modules()
    prompts = E.resolve_prompts(m3, {}, slots={s["slot"] for s in _indic(m3)})
    assert not {gen.prompt_key(p.text) for p in prompts.values()} & excluded


def test_indic_checker_scores_the_key_one_and_a_wrong_answer_zero(m3):
    _, iv = E._indic_modules()
    p = E.resolve_prompts(m3, {}, slots={"indic-00"})["indic-00"]
    key = next(iter(p.task["accepted"]))
    assert E.score_indic(p.task, iv.wrap(key))["reward"] == 1
    assert E.score_indic(p.task, "no answer at all")["reward"] == 0


def test_a_changed_template_is_refused(tmp_path, m3):
    base = tmp_path / "indic"
    shutil.copytree(E.INDIC_DIR / "templates", base / "templates")
    shutil.copytree(E.INDIC_DIR / "review", base / "review")
    f = base / E.INDIC_FILE
    f.write_text(f.read_text(encoding="utf-8") + "\n# changed\n", encoding="utf-8")
    with pytest.raises(E.SourceError, match="sha256"):
        E.resolve_prompts(m3, {"g10_indic": base}, slots={"indic-00"})


def test_training_exclusion_lists_the_indic_tasks_and_prompts(m3):
    p = E.resolve_prompts(m3, {}, slots={s["slot"] for s in _indic(m3)})
    excl = m3["training_exclusion"]
    assert {s["task_id"] for s in _indic(m3)} <= set(excl["task_ids"])
    assert {E.sha256_text(x.text) for x in p.values()} <= set(excl["text_sha256"])


def test_stage_c_adds_two_slots_of_each_new_category(m3):
    c = m3["stages"]["C"]["slots"]
    for cat in ("tool_agentic", "general", "indic"):
        assert sum(x.startswith(cat) for x in c) == 2
    v2 = json.loads((HERE / "effort_manifest_v2_proposed.json").read_text(encoding="utf-8"))
    assert c[:len(v2["stages"]["C"]["slots"])] == v2["stages"]["C"]["slots"]


def test_category_filter_keeps_only_those_slots_and_refuses_unknown(m3):
    keep = E._category_slots(m3, "tool_agentic,general,indic")
    assert len(keep) == 45 and all(not x.startswith(("code", "math")) for x in keep)
    assert E._category_slots(m3, None) is None
    with pytest.raises(SystemExit):
        E._category_slots(m3, "indic,poetry")


class _Echo(E.Backend):
    """Answers every prompt with a fixed reply; one id per character (no model)."""
    name, template, model_id = "echo", "g10", "echo"

    def __init__(self, reply, context=100_000):
        self.reply, self.context = reply, context

    def prompt_ids(self, text, label):
        return [ord(c) for c in f"{label}|{text}"]

    def generate(self, ids, cap, seed, temperature):
        body = self.reply[:cap]
        return E.Generation([ord(c) for c in body] + [0], body, "stop:0")

    def count(self, text):
        return len(text)


def test_run_stage_with_the_filter_runs_only_the_kept_slots(tmp_path, m3):
    keep = {s["slot"] for s in _indic(m3)}
    prompts = E.resolve_prompts(m3, {}, slots=keep)
    checkers, why, _ = E.load_checkers(E.TEAM / "rl-data", execute_code=False)
    s = E.run_stage(m3, "B", _Echo("<answer>0</answer>"), prompts, tmp_path, checkers, why, {}, only_slots=keep)
    recs = [json.loads(x) for x in (tmp_path / "effort_stageB.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {r["slot"] for r in recs} == keep and len(recs) == 15 * 4
    assert s["slots_run"] == sorted(keep)
