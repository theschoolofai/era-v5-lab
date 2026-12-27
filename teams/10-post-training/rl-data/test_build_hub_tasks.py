"""build_hub_tasks.py: APPS and SWE-rebench (V1, V2) task records. Rows are shaped like the first rows of the pinned files (15 Dec 2026)."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


bh = _load("g10_build_hub_tasks_t", HERE / "build_hub_tasks.py")
build_py = _load("g10_rl_build_t", HERE / "build.py")


def io_json(n=4, fn=None):
    d = {"inputs": [f"{i}\n" for i in range(n)], "outputs": [f"{i * 2}\n" for i in range(n)]}
    if fn:
        d["fn_name"] = fn
    return json.dumps(d)


def apps(**kw):
    row = {"id": 7, "question": "Read n and print 2n.", "solutions": "[]", "input_output": io_json(), "difficulty": "interview", "url": "https://codeforces.com/problemset/problem/1259/D", "starter_code": ""}
    row.update(kw)
    return row


# ---------------------------------------------------------------------------------------------- APPS
def test_apps_stdio_row_becomes_a_task_record_with_the_build_py_fields():
    rec = bh.apps_task(apps())
    ref = build_py.other_judge_rows([{"source": 2, "name": "x", "description": "d", "public_tests": {"input": ["1"], "output": ["2"]}, "private_tests": {"input": ["3", "4"], "output": ["6", "8"]},
                                     "generated_tests": {"input": [], "output": []}, "difficulty": 1}], {2}, 20)[0]
    assert set(ref) <= set(rec), "same record fields as build.py"
    assert rec["id"] == "apps-7" and rec["kind"] == "stdio" and rec["judge"] == "codeforces.com" and rec["licence_table_set"] == "rl-code-apps"
    assert rec["tests"][0] == {"input": "0\n", "output": "0\n"} and len(rec["tests"]) == 4 and rec["licence"] == "MIT"


@pytest.mark.parametrize("row,why", [
    (apps(input_output=io_json(fn="solve")), "call-based"),
    (apps(input_output=io_json(n=2)), "fewer than 3 tests"),
    (apps(input_output=json.dumps({"inputs": ["1"], "outputs": []})), "do not pair up"),
    (apps(input_output=json.dumps({"inputs": [1, 2, 3], "outputs": [1, 2, 3]})), "not a string"),
    (apps(input_output="{not json"), "not JSON"),
    (apps(input_output=""), "no input_output|not JSON"),
    (apps(question="  "), "empty statement")])
def test_apps_refuses_what_it_cannot_score(row, why):
    with pytest.raises(bh.Skip, match=why):
        bh.apps_task(row)


def test_apps_caps_tests_and_honours_min_tests_and_the_exclusion_list():
    assert len(bh.apps_task(apps(input_output=io_json(n=50)), max_tests=20)["tests"]) == 20
    assert bh.apps_task(apps(input_output=io_json(n=1)), min_tests=1)["tests"]
    with pytest.raises(bh.Skip, match="exclusion list"):
        bh.apps_task(apps(), exclude_urls=frozenset({"https://codeforces.com/problemset/problem/1259/D"}))


def test_apps_build_counts_every_skip_and_drops_duplicate_ids():
    rows = [apps(id=1), apps(id=1), apps(id=2, input_output=io_json(fn="f")), apps(id=3, input_output=io_json(n=1))]
    recs, man = bh.build("apps", rows)
    assert [r["id"] for r in recs] == ["apps-1"] and man["rows_scanned"] == 4 and man["tasks"] == 1
    assert sum(man["skipped"].values()) == 3 and "duplicate task id" in man["skipped"]


# ---------------------------------------------------------------------------------------------- SWE-rebench V1 and V2
def swe1(**kw):
    row = {"instance_id": "0b01001001__spectree-64", "base_commit": "a091fab020ac26548250c907bae0855273a98778", "created_at": "2020-10-12 13:21:50", "patch": "diff --git a/s b/s\n",
           "test_patch": "diff --git a/t b/t\n", "problem_statement": "[BUG] description can not show", "repo": "0b01001001/spectree", "FAIL_TO_PASS": ["tests/t.py::a"],
           "PASS_TO_PASS": ["tests/t.py::b"], "license_name": "Apache License 2.0", "install_config": {"install": "pip install -e ."}, "docker_image": "swerebench/sweb.eval.x86_64.x",
           "image_name": "swerebench/sweb.eval.x86_64.x", "meta": {"llm_score": {}}, "requirements": "pytest==8", "environment": "name: x"}
    row.update(kw)
    return row


def swe2(**kw):
    row = {"instance_id": "elastic__synthetics-316", "base_commit": "f52f0bf3d18c", "created_at": "2021-06-22 22:21:33", "patch": "diff --git a/r b/r\n", "test_patch": "diff --git a/q b/q\n",
           "problem_statement": "propagate errors", "repo": "elastic/synthetics", "language": "py", "license": "MIT", "FAIL_TO_PASS": ["t1"], "PASS_TO_PASS": ["t2"],
           "interface": "No new interfaces.", "pr_description": "fix: x", "image_name": "docker.io/swerebenchv2/x:1", "install_config": {"install": ["pip install ."]}, "meta": {"llm_metadata": {}}}
    row.update(kw)
    return row


@pytest.mark.parametrize("source,row", [("swe_rebench", swe1()), ("swe_rebench_v2", swe2())])
def test_a_swe_row_keeps_only_the_human_parts_and_none_of_the_recipes(source, row):
    rec = bh.swe_candidate(row, source, set())
    assert rec["kind"] == "swe_candidate" and rec["language"] == "python" and rec["FAIL_TO_PASS"] and rec["PASS_TO_PASS"] and rec["patch"] and rec["test_patch"]
    for key in ("install_config", "docker_image", "image_name", "requirements", "environment", "meta", "pr_description", "interface", "license", "license_name"):
        assert key not in rec, key
    text = json.dumps(rec)
    for value in ("pip install", "swerebench", "No new interfaces", "fix: x", "name: x", "pytest==8", "llm_"):
        assert value not in text, value
    assert rec["licence_table_set"] == bh.SOURCES[source]["licence_table_set"] and rec["repo_licence"] in {"Apache-2.0", "MIT"}


@pytest.mark.parametrize("source,row,why", [
    ("swe_rebench", swe1(created_at="2023-02-01 00:00:00"), "2023 or later"),
    ("swe_rebench", swe1(created_at=None), "created_at"),
    ("swe_rebench", swe1(repo="django/django"), "benchmark"),
    ("swe_rebench", swe1(license_name="GPL"), "licence not accepted"),
    ("swe_rebench", swe1(license_name=None), "licence not accepted"),
    ("swe_rebench", swe1(FAIL_TO_PASS=[]), "empty FAIL_TO_PASS"),
    ("swe_rebench", swe1(problem_statement="Fixed with Claude and Copilot"), "AI-tool marker"),
    ("swe_rebench", swe1(patch="  "), "empty patch"),
    ("swe_rebench_v2", swe2(language="go"), "Python repos only"),
    ("swe_rebench_v2", swe2(language=None), "Python repos only"),
    ("swe_rebench_v2", swe2(license="GPL-3.0"), "licence not accepted"),
    ("swe_rebench_v2", swe2(created_at="2024-01-01 00:00:00"), "2023 or later")])
def test_swe_rows_that_break_a_rule_are_counted_and_not_written(source, row, why):
    with pytest.raises(bh.Skip, match=why):
        bh.swe_candidate(row, source, {"django/django"})


def test_v2_spdx_licence_ids_map_to_the_accepted_set():
    for lic in ("MIT", "Apache-2.0", "BSD-3-Clause", "BSD-2-Clause", "ISC"):
        assert bh.swe_candidate(swe2(license=lic), "swe_rebench_v2", set())["repo_licence"] == lic


def test_the_swe_envs_rules_are_the_ones_used_not_a_copy():
    assert bh.pool.keep_row.__module__ == bh.pool.__name__ and bh.pool.CUTOFF == "2023-01-01"
    assert "django/django" in bh.pool.benchmark_repos()


def test_every_source_names_a_licence_table_row_and_a_file():
    for name, meta in bh.SOURCES.items():
        assert meta["licence_table_set"].startswith("rl-code-") and meta["file"] and meta["generator"] and "/" in meta["dataset"], name


def test_cli_writes_records_and_a_manifest(tmp_path):
    f = tmp_path / "apps.jsonl"
    f.write_text("\n".join(json.dumps(r) for r in (apps(id=1), apps(id=2, input_output=io_json(fn="f")))) + "\n", encoding="utf-8")
    assert bh.main(["--source", "apps", "--input", str(f), "--out", str(tmp_path / "o.jsonl")]) == 0
    man = json.loads((tmp_path / "o.jsonl.manifest.json").read_text())
    assert man["tasks"] == 1 and man["rows_scanned"] == 2 and len((tmp_path / "o.jsonl").read_text().splitlines()) == 1


def test_the_manifest_records_whether_the_benchmark_repo_filter_and_the_url_list_were_used(tmp_path):
    f = tmp_path / "swe.jsonl"
    f.write_text("\n".join(json.dumps(r) for r in (swe1(), swe1(repo="django/django", instance_id="django__django-11099"))) + "\n", encoding="utf-8")
    assert bh.main(["--source", "swe_rebench", "--input", str(f), "--out", str(tmp_path / "off.jsonl")]) == 0
    off = json.loads((tmp_path / "off.jsonl.manifest.json").read_text())
    assert off["benchmark_repo_filter"] == {"on": False, "repos": 0, "sha256": None} and off["tasks"] == 2
    assert bh.main(["--source", "swe_rebench", "--input", str(f), "--out", str(tmp_path / "on.jsonl"), "--benchmark-repo-filter"]) == 0
    on = json.loads((tmp_path / "on.jsonl.manifest.json").read_text())
    assert on["benchmark_repo_filter"]["on"] is True and on["benchmark_repo_filter"]["repos"] == len(bh.pool.benchmark_repos()) and on["tasks"] == 1
    assert len(on["benchmark_repo_filter"]["sha256"]) == 64
    _, man = bh.build("apps", [apps(id=1)], exclude_urls=frozenset({"https://x/1"}))
    assert man["exclude_urls"]["on"] is True and man["exclude_urls"]["urls"] == 1 and "benchmark_repo_filter" not in man


def gym(**kw):
    row = {"instance_id": "getmoto__moto-4000", "base_commit": "a091fab020ac26548250c907bae0855273a98778", "created_at": "2021-03-01 10:00:00",
           "patch": "diff --git a/m b/m\n", "test_patch": "diff --git a/t b/t\n", "problem_statement": "update_item fails", "repo": "getmoto/moto",
           "FAIL_TO_PASS": "['tests/t.py::a']", "PASS_TO_PASS": "['tests/t.py::b', 'tests/t.py::c']", "hints_text": "", "version": "2.0"}
    row.update(kw)
    return row


def test_swe_gym_reads_text_lists_and_repo_licence():
    rec = bh.swe_candidate(gym(), "swe_gym", set())
    assert rec["FAIL_TO_PASS"] == ["tests/t.py::a"] and rec["PASS_TO_PASS"] == ["tests/t.py::b", "tests/t.py::c"]
    assert rec["repo_licence"] == "Apache-2.0" and rec["licence_table_set"] == "rl-code-swe-gym"


@pytest.mark.parametrize("row,why", [
    (gym(repo="someone/unlisted"), "no recorded licence"),
    (gym(created_at="2023-06-01 00:00:00"), "2023 or later"),
    (gym(FAIL_TO_PASS="not a list ["), "not a list"),
    (gym(PASS_TO_PASS="[]"), "empty FAIL_TO_PASS or PASS_TO_PASS"),
])
def test_swe_gym_skips(row, why):
    with pytest.raises(bh.Skip, match=why):
        bh.swe_candidate(row, "swe_gym", set())


def afm(**kw):
    prompt = [{"role": "user", "content": "You are an expert.\n\nTask: Count pairs.\n\nInput\n\nA string.\n\nThe code you answered should be implemented in such way that reads stdin."}]
    gt = json.dumps({"fn_name": None, "inputs": ["a\n", "b\n", "c\n"], "outputs": ["1\n", "1\n", "1\n"]})
    row = {"data_source": "skywork", "prompt": str(prompt), "reward_model": str({"ground_truth": gt, "style": "rule"}), "extra_info": {"index": "skywork_code-7"}}
    row.update(kw)
    return row


def test_afm_code_task_reads_the_skywork_slice():
    rec = bh.afm_code_task(afm())
    assert rec["id"] == "afm-skywork_code-7" and rec["statement"].startswith("Count pairs.") and "reads stdin" not in rec["statement"]
    assert len(rec["tests"]) == 3 and rec["licence_table_set"] == "rl-code-afm-codeagent"


@pytest.mark.parametrize("row,why", [
    (afm(data_source="skywork_livecodebench_v1_to_v3"), "not the Skywork code slice"),
    (afm(data_source="math_dapo"), "not the Skywork code slice"),
    (afm(reward_model=str({"ground_truth": json.dumps({"fn_name": "f", "inputs": [], "outputs": []})})), "call-based"),
    (afm(reward_model=str({"ground_truth": json.dumps({"fn_name": None, "inputs": ["a"], "outputs": ["1"]})})), "fewer than 3 tests"),
])
def test_afm_code_task_skips(row, why):
    with pytest.raises(bh.Skip, match=why):
        bh.afm_code_task(row)


def test_one_malformed_row_does_not_abort_the_build():
    good = afm(extra_info={"index": "skywork_code-1"})
    bad_prompt = afm(prompt="not a literal [", extra_info={"index": "skywork_code-2"})
    bad_json = afm(reward_model=str({"ground_truth": "{not json"}), extra_info={"index": "skywork_code-3"})
    bad_type = afm(reward_model=str({"ground_truth": [1, 2]}), extra_info={"index": "skywork_code-4"})
    recs, manifest = bh.build("afm_rl_code", [bad_prompt, good, bad_json, bad_type])
    assert [r["id"] for r in recs] == ["afm-skywork_code-1"]
    assert sum(v for k, v in manifest["skipped"].items() if k.startswith("row shape")) == 3
