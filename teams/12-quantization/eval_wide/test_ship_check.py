"""Tests of ship_check.py (CPU only; synthetic per-item files, plus the committed results of two models).

    python -m pytest teams/12-quantization/eval_wide/test_ship_check.py -q

No benchmark dataset is read or downloaded: the per-item files hold doc ids and 0/1 scores only.
"""
import hashlib, importlib.util, json, re, subprocess, sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
TEAM = HERE.parent
SCRIPT = HERE / "ship_check.py"
_spec = importlib.util.spec_from_file_location("ship_check_under_test", SCRIPT)
sc = importlib.util.module_from_spec(_spec)
sys.modules["ship_check_under_test"] = sc
_spec.loader.exec_module(sc)

DOC = TEAM / "docs" / "bitwidth_proposal.md"
QWEN = TEAM / "e2e" / "results" / "qwen2.5-coder-1.5b"
LLAMA = HERE / "results" / "raw" / "llama-3.2-1b-instruct"
MINUS = "−"


# ---- synthetic results -----------------------------------------------------------------------------------------------
def scores(n, b, c):
    """Per-item 0/1 for the base (alternating) and for a format that loses b right items and gains c wrong ones."""
    base = [float(i % 2) for i in range(n)]
    ones = [i for i in range(n) if base[i] == 1.0][:b]
    zeros = [i for i in range(n) if base[i] == 0.0][:c]
    fmt = list(base)
    for i in ones:
        fmt[i] = 0.0
    for i in zeros:
        fmt[i] = 1.0
    return base, fmt


def write_samples(folder, task, values, metric=None, ids=None):
    metric = metric or sc.PRIMARY[task]
    folder.mkdir(parents=True, exist_ok=True)
    ids = ids or [f"{task}/{i}" for i in range(len(values))]
    (folder / f"{task}.samples.jsonl").write_text(
        "".join(json.dumps({"task": task, "doc_id": d, "filter": "none", metric: v}) + "\n" for d, v in zip(ids, values)))


def guard(folder, overrides=None, warnings=None, result="PASS", diff=0.001, tasks=("mmlu", "arc_challenge")):
    (folder / "guard.json").write_text(json.dumps({"runs": [{
        "result": result, "cache_diff": diff, "line": "x", "overrides": overrides or {}, "warnings": warnings or [],
        "tasks_scored": sorted(tasks), "logged": "2026-11-30T00:00:00"}]}))


# MMLU 2000 items, ARC-C 200 items. (b, c) per task and format.
SPECS = {
    "Q8_0": {"mmlu": (10, 12), "arc_challenge": (3, 4)},                # clean
    "Q6_K": {"mmlu": (50, 15), "arc_challenge": (3, 4)},                # -1.75 points, p << 0.01: fails on p only
    "Q5_K_M": {"mmlu": (10, 12), "arc_challenge": (8, 2)},              # ARC-C -3.0: past the -2 limit, p 0.11
    "Q4_K_M": {"mmlu": (10, 12), "arc_challenge": (6, 2)},              # ARC-C exactly -2.0: passes
}
N = {"mmlu": 2000, "arc_challenge": 200}


def make(tmp_path, specs=None, guards=None, name="results"):
    root = tmp_path / name
    specs = SPECS if specs is None else specs
    for fmt, per_task in specs.items():
        for task, (b, c) in per_task.items():
            base, other = scores(N[task], b, c)
            write_samples(root / "bf16", task, base)       # same base items for every format (b and c count against them)
            write_samples(root / fmt, task, other)
    guard(root / "bf16")
    for fmt in specs:
        guard(root / fmt, **(guards or {}).get(fmt, {}))
    return root


REAL_SPLIT_TESTS = ("test_committed_", "test_real_splits_")        # these see the real split sizes (14,042 / 1,172 / 900)


@pytest.fixture(autouse=True)
def small_splits(request, monkeypatch):
    """The synthetic folders are small: the full-split sizes become theirs, except in the tests on committed results."""
    if not request.node.name.startswith(REAL_SPLIT_TESTS):
        monkeypatch.setitem(sc.FULL_ITEMS, "mmlu", 2000)
        monkeypatch.setitem(sc.FULL_ITEMS, "arc_challenge", 200)


@pytest.fixture
def results(tmp_path):
    return make(tmp_path)


def rows(doc):
    return {r["format"]: r for r in doc["rows"]}


# ---- verdicts ----------------------------------------------------------------------------------------------------------
def test_clean_pass(results):
    r = rows(sc.build(results))["Q8_0"]
    assert r["verdict"] == "pass" and r["rule_verdict"] == "pass"
    t = r["tasks"]["mmlu"]
    assert t["n"] == 2000 and (t["b"], t["c"]) == (10, 12) and t["diff_points"] == pytest.approx(0.1)
    assert t["limit_points"] == -3 and t["gated"] and t["within_limit"] and t["p_ok"]
    assert r["guard"]["mode"] == "strict" and r["guard"]["result"] == "PASS"


def test_base_row_is_the_reference_and_passes(results):
    r = rows(sc.build(results))["bf16"]
    assert r["role"] == "base" and r["verdict"] == "pass"


def test_mmlu_p_below_001_fails_inside_the_point_limit(results):
    r = rows(sc.build(results))["Q6_K"]
    t = r["tasks"]["mmlu"]
    assert -3 < t["diff_points"] < 0 and t["mcnemar_p"] < 0.01          # the point limit alone would pass it
    assert t["within_limit"] and not t["p_ok"]
    assert r["verdict"] == "fail" and any("McNemar p" in x and x.startswith("mmlu") for x in r["reasons"])


def test_point_limit_fails_when_p_does_not(results):
    r = rows(sc.build(results))["Q5_K_M"]
    t = r["tasks"]["arc_challenge"]
    assert t["diff_points"] == pytest.approx(-3.0) and t["mcnemar_p"] > 0.01
    assert not t["within_limit"] and t["p_ok"]
    assert r["verdict"] == "fail" and any("past the -2 limit" in x for x in r["reasons"])


def test_a_drop_equal_to_the_limit_passes(results):
    r = rows(sc.build(results))["Q4_K_M"]
    assert r["tasks"]["arc_challenge"]["diff_points"] == pytest.approx(-2.0)
    assert r["tasks"]["arc_challenge"]["within_limit"] and r["verdict"] == "pass"


def test_p_equal_to_the_threshold_passes(results, monkeypatch):
    p = rows(sc.build(results))["Q6_K"]["tasks"]["mmlu"]["mcnemar_p"]
    monkeypatch.setattr(sc, "P_FAIL", p)                    # "p < P_FAIL": a p equal to the threshold does not fail
    assert rows(sc.build(results))["Q6_K"]["verdict"] == "pass"
    monkeypatch.setattr(sc, "P_FAIL", p * 1.0001)
    assert rows(sc.build(results))["Q6_K"]["verdict"] == "fail"


def test_a_significant_gain_does_not_fail(tmp_path):
    root = make(tmp_path, {"Q8_0": {"mmlu": (5, 60), "arc_challenge": (3, 4)}})
    r = rows(sc.build(root))["Q8_0"]
    assert r["tasks"]["mmlu"]["mcnemar_p"] < 0.01 and r["tasks"]["mmlu"]["diff_points"] > 0
    assert r["verdict"] == "pass"


def test_milu_is_a_control_and_not_gated(tmp_path):
    root = make(tmp_path, {"Q8_0": {"mmlu": (10, 12), "arc_challenge": (3, 4)}})
    base, fmt = scores(500, 100, 0)
    write_samples(root / "bf16", "milu_Hindi", base)
    write_samples(root / "Q8_0", "milu_Hindi", fmt)
    guard(root / "Q8_0", tasks=("mmlu", "arc_challenge", "milu_Hindi"))
    guard(root / "bf16", tasks=("mmlu", "arc_challenge", "milu_Hindi"))
    r = rows(sc.build(root))["Q8_0"]
    t = r["tasks"]["milu_Hindi"]
    assert t["diff_points"] == pytest.approx(-20.0) and not t["gated"] and t["limit_points"] is None
    assert r["verdict"] == "pass"


def test_belebele_limit_is_per_language(tmp_path):
    specs = {"Q8_0": {"mmlu": (10, 12), "arc_challenge": (3, 4)}}
    root = make(tmp_path, specs)
    for lang, (b, c) in {"hin_Deva": (5, 4), "kan_Knda": (30, 2)}.items():     # kan: -3.11 of 900, hin fine
        base, fmt = scores(900, b, c)
        write_samples(root / "bf16", f"belebele_{lang}", base)
        write_samples(root / "Q8_0", f"belebele_{lang}", fmt)
    for f in ("Q8_0", "bf16"):
        guard(root / f, tasks=("mmlu", "arc_challenge", "belebele_hin_Deva", "belebele_kan_Knda"))
    r = rows(sc.build(root))["Q8_0"]
    assert r["tasks"]["belebele_hin_Deva"]["within_limit"] and not r["tasks"]["belebele_kan_Knda"]["within_limit"]
    assert r["verdict"] == "fail" and any("belebele_kan_Knda" in x for x in r["reasons"])


# ---- guard --------------------------------------------------------------------------------------------------------------
def test_warn_mode_guard_is_not_eligible_whatever_the_numbers(tmp_path):
    root = make(tmp_path, guards={"Q8_0": {"overrides": {"EVAL_GUARD_CHECK4": "warn"},
                                           "warnings": ["4. easy item answered wrong: [-1.8, -1.8]"]}})
    r = rows(sc.build(root))["Q8_0"]
    assert r["verdict"] == "not-eligible" and r["rule_verdict"] == "pass" and r["guard"]["mode"] == "relaxed"
    assert any("not eligible for the ship table" in x for x in r["reasons"])
    # the same row whose numbers fail keeps both facts
    root = make(tmp_path, guards={"Q6_K": {"overrides": {"EVAL_GUARD_CHECK4": "warn"}}}, name="r2")
    r = rows(sc.build(root))["Q6_K"]
    assert r["verdict"] == "not-eligible" and r["rule_verdict"] == "fail"
    assert any(x.startswith("numbers alone would fail") for x in r["reasons"])


def test_a_check3_limit_other_than_the_default_is_not_eligible(tmp_path):
    root = make(tmp_path, guards={"Q8_0": {"overrides": {"EVAL_GUARD_CACHE_TOL": "0.10"}}})
    r = rows(sc.build(root))["Q8_0"]
    assert r["verdict"] == "not-eligible" and r["guard"]["mode"] == "relaxed"


@pytest.mark.parametrize("override", [{"EVAL_GUARD_CONTEXT": "The capital of France is the city of"},
                                      {"EVAL_GUARD_ANSWER": " Paris."}])
def test_a_guard_prompt_override_is_labelled_not_excluded(tmp_path, override):
    """It relaxes no check (guard_status.py, #857; Soma on #857: labelled but does not exclude a row)."""
    root = make(tmp_path, guards={"Q8_0": {"overrides": override}})
    r = rows(sc.build(root))["Q8_0"]
    assert r["verdict"] == "pass" and r["guard"]["mode"] == "strict"
    if "EVAL_GUARD_CONTEXT" in override:        # guard_status.task_label labels the prompt; EVAL_GUARD_ANSWER has no label there
        assert any("guard prompt override" in x for x in r["guard"]["labels"])


def test_check4_set_to_its_default_is_not_an_override(tmp_path):
    root = make(tmp_path, guards={"Q8_0": {"overrides": {"EVAL_GUARD_CHECK4": "fail"}}})
    r = rows(sc.build(root))["Q8_0"]
    assert r["verdict"] == "pass" and "labels" not in r["guard"]


def test_check3_limit_equal_to_the_default_is_not_an_override(tmp_path):
    root = make(tmp_path, guards={"Q8_0": {"overrides": {"EVAL_GUARD_CACHE_TOL": "0.05"}}})
    assert rows(sc.build(root))["Q8_0"]["verdict"] == "pass"


def test_a_failed_strict_guard_is_a_fail_and_check3_above_the_limit_too(tmp_path):
    root = make(tmp_path, guards={"Q8_0": {"result": "FAIL"}, "Q6_K": {"diff": 0.0784}})
    d = rows(sc.build(root))
    assert d["Q8_0"]["verdict"] == "fail" and d["Q6_K"]["verdict"] == "fail"
    assert any("check 3 difference 0.0784" in x for x in d["Q6_K"]["reasons"])


def test_a_check3_miss_fails_even_in_warn_mode(tmp_path):
    """TSAI, #998: fails check 3, not shipped, whatever the mode."""
    root = make(tmp_path, guards={"Q8_0": {"overrides": {"EVAL_GUARD_CHECK4": "warn"}, "diff": 0.0784}})
    r = rows(sc.build(root))["Q8_0"]
    assert r["verdict"] == "fail" and r["guard"]["mode"] == "relaxed"
    assert any("check 3 failed" in x for x in r["reasons"])


def test_no_guard_record_is_not_eligible(tmp_path):
    root = make(tmp_path)
    (root / "Q8_0" / "guard.json").unlink()
    r = rows(sc.build(root))["Q8_0"]
    assert r["verdict"] == "not-eligible" and r["guard"]["mode"] == "missing"


def test_guard_json_without_a_run_for_a_task_is_not_eligible(tmp_path):
    root = make(tmp_path, guards={"Q8_0": {"tasks": ("mmlu",)}})        # arc_challenge not covered
    r = rows(sc.build(root))["Q8_0"]
    assert r["verdict"] == "not-eligible" and any("arc_challenge" in x for x in r["reasons"])


LOG_LINE = "m-Q8_0.gguf: log p(' Paris') = -0.4, generation -0.4, off-by-one value -9.0; cache max diff 0.0100"


def test_strict_log_is_used_when_there_is_no_guard_json(tmp_path):
    root = make(tmp_path)
    (root / "Q8_0" / "guard.json").unlink()
    (root / "logs").mkdir()
    (root / "logs" / "test_llamacpp_lm_Q8_0.log").write_text("noise\n" + LOG_LINE + "\nPASS\n")
    r = rows(sc.build(root))["Q8_0"]
    assert r["verdict"] == "pass" and r["guard"]["source"] == "logs/test_llamacpp_lm_Q8_0.log"
    assert "logs/test_llamacpp_lm_Q8_0.log" in r["files"]


@pytest.mark.parametrize("log,verdict", [
    (LOG_LINE + "; check 4 warn only (EVAL_GUARD_CHECK4)\nWARN 4. easy item answered wrong: [-1, -1]\nPASS\n", "not-eligible"),
    (LOG_LINE + "; guard prompt 'x' (EVAL_GUARD_CONTEXT)\nPASS\n", "pass"),             # labelled, not excluded
    (LOG_LINE + "; check 3 limit 0.1 (EVAL_GUARD_CACHE_TOL)\nPASS\n", "not-eligible"),
    (LOG_LINE + "\nFAIL 4. easy item answered wrong: [-1, -1]\n1 check(s) failed\n", "fail"),
    (LOG_LINE.replace("0.0100", "0.0784") + "; check 4 warn only (EVAL_GUARD_CHECK4)\nFAIL 3. prefix cache changes a score "
     "by 0.0784\n1 check(s) failed\n", "fail"),                   # check 3 fails the format in warn mode too (#998)
    ("model does not rank ' Paris' in its top-5\n", "not-eligible"),
])
def test_log_modes(tmp_path, log, verdict):
    root = make(tmp_path)
    (root / "Q8_0" / "guard.json").unlink()
    (root / "logs").mkdir()
    (root / "logs" / "test_llamacpp_lm_Q8_0.log").write_text(log)
    r = rows(sc.build(root))["Q8_0"]
    assert r["verdict"] == verdict
    if "guard prompt" in log:
        assert r["guard"]["labels"] == ["guard prompt override (EVAL_GUARD_CONTEXT)"]


def test_a_base_whose_guard_is_relaxed_makes_every_row_not_eligible(tmp_path):
    root = make(tmp_path)
    guard(root / "bf16", overrides={"EVAL_GUARD_CHECK4": "warn"})
    d = rows(sc.build(root))
    assert d["bf16"]["verdict"] == "not-eligible"
    assert all(d[f]["verdict"] == "not-eligible" for f in ("Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M"))


# ---- inconsistent inputs -------------------------------------------------------------------------------------------------
def test_mismatched_doc_ids_is_an_error(tmp_path):
    root = make(tmp_path)
    base, fmt = scores(2000, 10, 12)
    write_samples(root / "Q8_0", "mmlu", fmt, ids=[f"mmlu/{i + 1}" for i in range(2000)])       # shifted by one
    with pytest.raises(sc.InputError, match="doc_ids do not match"):
        sc.build(root)


def test_a_format_with_fewer_items_than_the_base_is_an_error(tmp_path):
    root = make(tmp_path)
    base, fmt = scores(1990, 10, 12)
    write_samples(root / "Q8_0", "mmlu", fmt)
    with pytest.raises(sc.InputError, match="doc_ids do not match"):
        sc.build(root)


def test_duplicate_rows_are_an_error(tmp_path):
    root = make(tmp_path)
    f = root / "Q8_0" / "mmlu.samples.jsonl"
    f.write_text(f.read_text() + f.read_text().splitlines()[0] + "\n")
    with pytest.raises(sc.InputError, match="duplicate row for doc_id"):
        sc.build(root)


def test_missing_base_is_an_error(tmp_path):
    root = make(tmp_path)
    for p in (root / "bf16").iterdir():
        p.unlink()
    with pytest.raises(sc.InputError, match="no base format"):
        sc.build(root)


def test_a_required_task_scored_for_no_format_makes_every_row_not_eligible(tmp_path):
    root = make(tmp_path)
    for f in root.iterdir():
        (f / "arc_challenge.samples.jsonl").unlink()
    d = rows(sc.build(root))
    assert d["bf16"]["verdict"] == "not-eligible" and d["Q8_0"]["verdict"] == "not-eligible"
    assert d["Q8_0"]["rule_verdict"] is None
    assert "not eligible for the ship table: required task arc_challenge was not scored for the base" in d["bf16"]["reasons"]


def test_value_that_is_not_0_or_1_and_missing_metric_are_errors(tmp_path):
    root = make(tmp_path)
    write_samples(root / "Q8_0", "mmlu", [0.5] * 2000)
    with pytest.raises(sc.InputError, match="not 0 or 1"):
        sc.build(root)
    root = make(tmp_path, name="r2")
    write_samples(root / "Q8_0", "mmlu", [1.0] * 2000, metric="acc_norm")
    with pytest.raises(sc.InputError, match="no doc_id or no acc"):
        sc.build(root)


def test_a_format_scored_on_a_task_the_base_lacks_is_an_error(tmp_path):
    root = make(tmp_path)
    write_samples(root / "Q8_0", "milu_Hindi", [1.0] * 10)
    with pytest.raises(sc.InputError, match="milu_Hindi"):
        sc.build(root)


def test_a_gated_task_missing_for_a_format_is_not_eligible_and_missing_mmlu_has_no_rule_verdict(tmp_path):
    root = make(tmp_path)
    (root / "Q8_0" / "arc_challenge.samples.jsonl").unlink()
    r = rows(sc.build(root))["Q8_0"]
    assert r["verdict"] == "not-eligible" and any("arc_challenge was scored for the base" in x for x in r["reasons"])
    (root / "Q6_K" / "mmlu.samples.jsonl").unlink()
    r = rows(sc.build(root))["Q6_K"]
    assert r["verdict"] == "not-eligible" and r["rule_verdict"] is None


def test_formats_differing_only_in_case_are_an_error(tmp_path):
    (tmp_path / "A").mkdir()
    if (tmp_path / "a").exists():
        pytest.skip("case-insensitive file system")
    root = make(tmp_path)
    base, fmt = scores(2000, 10, 12)
    write_samples(root / "q8_0", "mmlu", fmt)
    with pytest.raises(sc.InputError, match="differ only in case"):
        sc.build(root)


def test_base_name_is_matched_without_case(tmp_path):
    root = make(tmp_path)
    assert sc.build(root, "BF16")["base"] == "bf16"


# ---- the file, the hashes, the command line ---------------------------------------------------------------------------
def test_every_file_read_is_hashed(results):
    doc = sc.build(results)
    r = rows(doc)["Q8_0"]
    assert set(r["files"]) == {"Q8_0/mmlu.samples.jsonl", "Q8_0/arc_challenge.samples.jsonl", "Q8_0/guard.json"}
    for rel, sha in {**r["files"], **doc["base_files"]}.items():
        assert hashlib.sha256((results / rel).read_bytes()).hexdigest() == sha
    assert set(doc["base_files"]) == {"bf16/mmlu.samples.jsonl", "bf16/arc_challenge.samples.jsonl"}


def test_the_rule_and_limits_used_are_in_the_file(results):
    rule = sc.build(results)["rule"]
    assert rule["limits_points"]["mmlu"] == 3 and rule["limits_points"]["arc_challenge"] == 2
    assert rule["p_fail_below"] == 0.01 and rule["check3_limit"] == 0.05 and rule["version"].startswith("bitwidth_proposal v2")


def cli(*args):
    return subprocess.run([sys.executable, str(SCRIPT), *map(str, args)], capture_output=True, text=True)


def test_cli_exits_0_even_when_a_format_fails_and_writes_a_deterministic_file(results):
    p = cli(results)
    assert p.returncode == 0, p.stderr
    out = results / "ship_rows.json"
    first = out.read_bytes()
    doc = json.loads(first)
    # the synthetic folder is small, so against the real split sizes every row is not-eligible; the numbers still show
    assert [r["verdict"] for r in doc["rows"]] == ["not-eligible"] * 5
    assert [r["rule_verdict"] for r in doc["rows"]] == [None, "pass", "fail", "fail", "pass"]
    assert doc["results_dir_from_this_file"] == "."
    assert cli(results).returncode == 0 and out.read_bytes() == first
    assert "Q6_K" in p.stdout and "not-eligible" in p.stdout


def test_committed_cli_out_elsewhere_records_the_folder_from_the_repo_root_and_no_home_path(tmp_path):
    out = tmp_path / "rows.json"
    assert cli(QWEN, "--out", out).returncode == 0
    text = out.read_text()
    doc = json.loads(text)
    assert doc["results_dir_from_repo_root"] == "teams/12-quantization/e2e/results/qwen2.5-coder-1.5b"
    assert "results_dir_from_this_file" not in doc
    assert str(Path.home()) not in text and str(tmp_path) not in text and str(QWEN) not in text


def test_a_results_folder_outside_the_repo_and_the_output_file_outside_it_record_neither_key(results, tmp_path):
    out = tmp_path / "elsewhere" / "rows.json"
    out.parent.mkdir()
    assert cli(results, "--out", out).returncode == 0
    text = out.read_text()
    doc = json.loads(text)
    assert "results_dir_from_this_file" not in doc and "results_dir_from_repo_root" not in doc
    assert str(Path.home()) not in text and str(tmp_path) not in text


def test_the_output_file_under_the_results_folder_records_the_way_down_to_it(results):
    out = results / "sub" / "rows.json"
    out.parent.mkdir()
    assert cli(results, "--out", out).returncode == 0
    assert json.loads(out.read_text())["results_dir_from_this_file"] == ".."


def test_cli_nonzero_on_bad_inputs(tmp_path, results):
    for p in (results / "bf16").iterdir():
        p.unlink()
    p = cli(results)
    assert p.returncode == 2 and "no base format" in p.stderr and not (results / "ship_rows.json").exists()
    assert cli(tmp_path / "nope").returncode == 2


# ---- the limits are the proposal's -------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def doc_text():
    return DOC.read_text(encoding="utf-8")


def doc_limit(text, row_start):
    m = re.search(r"^\| " + row_start + r"[^\n]*?" + MINUS + r"(\d+)\*{0,2} \|", text, re.M)
    assert m, f"no limit row starting {row_start!r} in bitwidth_proposal.md"
    return int(m.group(1))


def test_limits_equal_the_numbers_in_bitwidth_proposal_md(doc_text):
    assert sc.LIMITS_POINTS["arc_challenge"] == doc_limit(doc_text, "ARC-C")
    assert sc.LIMITS_POINTS["mmlu"] == doc_limit(doc_text, "MMLU")
    belebele = doc_limit(doc_text, r"\*\*Belebele, per language")
    langs = [t for t in sc.PRIMARY if t.startswith("belebele_")]
    assert len(langs) == 5 and {sc.LIMITS_POINTS[t] for t in langs} == {belebele}
    assert set(sc.LIMITS_POINTS) == {"arc_challenge", "mmlu", *langs}       # no gate in the code that the document lacks


def test_p_rule_check3_limit_and_version_equal_the_proposal(doc_text):
    assert float(re.search(r"a task also fails at McNemar p < (0\.\d+)\.", doc_text).group(1)) == sc.P_FAIL
    assert float(re.search(r"by the p < (0\.\d+) rule", doc_text).group(1)) == sc.P_FAIL
    assert float(re.search(r"prefix cache equals scoring from scratch \(limit ([\d.]+) nats\)", doc_text).group(1)) == sc.CHECK3_LIMIT
    assert int(re.search(r"^# Bit-width proposal \(G12\), version (\d+)", doc_text, re.M).group(1)) == int(
        re.search(r"proposal v(\d+)", sc.RULE_VERSION).group(1))
    assert "a drop equal to the limit passes; a gain does not fail" in doc_text
    assert "Belebele" in doc_text and "MILU stays a control" in doc_text
    assert sc.REQUIRED_TASKS == ("mmlu", "arc_challenge")      # the rule's two English tasks, in the full-split sentence


def test_real_splits_full_split_sizes_equal_the_proposal(doc_text):
    m = re.search(r"full MMLU \(([\d,]+) items\), ARC-C \(([\d,]+)\) and Belebele \((\d+) per language\)", doc_text)
    assert m, "the proposal's full-split sentence changed"
    mmlu, arc, belebele = (int(g.replace(",", "")) for g in m.groups())
    assert (sc.FULL_ITEMS["mmlu"], sc.FULL_ITEMS["arc_challenge"]) == (mmlu, arc) == (14042, 1172)
    langs = [t for t in sc.PRIMARY if t.startswith("belebele_")]
    assert {sc.FULL_ITEMS[t] for t in langs} == {belebele} and set(sc.FULL_ITEMS) == {"mmlu", "arc_challenge", *langs}


def test_non_mmlu_gated_task_fails_on_p_inside_the_point_limit(tmp_path):
    """Belebele Hindi, 900 items, 20 right-to-wrong and no reverse: -2.22 points (inside -3), p about 2e-6."""
    root = make(tmp_path, {"Q8_0": {"mmlu": (10, 12), "arc_challenge": (3, 4)}})
    base, fmt = scores(900, 20, 0)
    write_samples(root / "bf16", "belebele_hin_Deva", base)
    write_samples(root / "Q8_0", "belebele_hin_Deva", fmt)
    for f in ("Q8_0", "bf16"):
        guard(root / f, tasks=("mmlu", "arc_challenge", "belebele_hin_Deva"))
    r = rows(sc.build(root))["Q8_0"]
    t = r["tasks"]["belebele_hin_Deva"]
    assert t["diff_points"] == pytest.approx(-2.2222, abs=1e-3) and t["mcnemar_p"] < 1e-5
    assert t["within_limit"] and not t["p_ok"]
    assert r["verdict"] == "fail" and any(x.startswith("belebele_hin_Deva: McNemar p") for x in r["reasons"])


def test_a_gated_task_on_fewer_items_than_its_full_split_is_not_eligible(tmp_path):
    root = make(tmp_path, {"Q8_0": {"mmlu": (10, 12), "arc_challenge": (3, 4)}})
    base, fmt = scores(500, 3, 3)
    write_samples(root / "bf16", "belebele_hin_Deva", base)
    write_samples(root / "Q8_0", "belebele_hin_Deva", fmt)
    for f in ("Q8_0", "bf16"):
        guard(root / f, tasks=("mmlu", "arc_challenge", "belebele_hin_Deva"))
    r = rows(sc.build(root))["Q8_0"]
    assert r["verdict"] == "not-eligible" and "not eligible for the ship table: belebele_hin_Deva: scored on 500 of 900 items" in r["reasons"]


def test_real_splits_a_20_item_mmlu_only_folder_is_not_eligible(tmp_path):
    root = tmp_path / "small"
    base, fmt = scores(20, 0, 0)
    write_samples(root / "bf16", "mmlu", base)
    write_samples(root / "Q8_0", "mmlu", fmt)
    for f in ("bf16", "Q8_0"):
        guard(root / f, tasks=("mmlu",))
    d = rows(sc.build(root))
    assert d["Q8_0"]["verdict"] == "not-eligible" and d["bf16"]["verdict"] == "not-eligible"
    assert "not eligible for the ship table: mmlu: scored on 20 of 14042 items" in d["Q8_0"]["reasons"]
    assert any("required task arc_challenge was not scored" in x for x in d["Q8_0"]["reasons"])


# ---- committed results ---------------------------------------------------------------------------------------------------
def test_committed_qwen_rows_reproduce_the_proposal():
    before = sorted(p.name for p in QWEN.iterdir())
    doc = sc.build(QWEN)
    d = rows(doc)
    assert {f: d[f]["verdict"] for f in ("Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M")} == {
        "Q8_0": "pass", "Q6_K": "pass", "Q5_K_M": "fail", "Q4_K_M": "fail"}
    assert d["bf16"]["verdict"] == "pass"
    q6 = d["Q6_K"]["tasks"]["mmlu"]
    assert round(q6["mcnemar_p"], 3) == 0.027 and (q6["b"], q6["c"]) == (249, 201) and round(q6["diff_points"], 2) == -0.34
    assert round(q6["ci_low_points"], 2) == -0.64 and round(q6["ci_high_points"], 2) == -0.05      # proposal: -0.64 to -0.05
    assert {f: round(d[f]["tasks"]["mmlu"]["diff_points"], 2) for f in ("Q8_0", "Q5_K_M", "Q4_K_M")} == {
        "Q8_0": 0.02, "Q5_K_M": -0.85, "Q4_K_M": -1.52}
    assert round(d["Q4_K_M"]["tasks"]["arc_challenge"]["diff_points"], 2) == -0.94
    assert all(d[f]["guard"]["mode"] == "strict" for f in d)
    assert all(d[f]["tasks"]["mmlu"]["mcnemar_p"] < 0.01 for f in ("Q5_K_M", "Q4_K_M"))
    assert sorted(p.name for p in QWEN.iterdir()) == before          # reading the committed folder does not change it


def test_committed_llama_q5_k_m_was_scored_in_check4_warn_mode_so_it_is_not_eligible():
    d = rows(sc.build(LLAMA))
    assert {f: d[f]["verdict"] for f in ("Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M")} == {
        "Q8_0": "pass", "Q6_K": "pass", "Q5_K_M": "not-eligible", "Q4_K_M": "fail"}
    q5 = d["Q5_K_M"]
    assert q5["rule_verdict"] == "fail" and q5["guard"]["mode"] == "relaxed" and q5["guard"]["source"] == "Q5_K_M/guard.json"
    assert round(q5["tasks"]["mmlu"]["diff_points"], 2) == -0.76 and round(q5["tasks"]["mmlu"]["mcnemar_p"], 3) == 0.001
    assert round(d["Q4_K_M"]["tasks"]["mmlu"]["diff_points"], 2) == -0.89
    assert round(d["Q6_K"]["tasks"]["belebele_hin_Deva"]["diff_points"], 2) == -1.33       # proposal: -1.33 (0.065)
    assert round(d["Q6_K"]["tasks"]["belebele_hin_Deva"]["mcnemar_p"], 3) == 0.065
    assert d["Q8_0"]["guard"]["source"] == "logs/test_llamacpp_lm_Q8_0.log"


def test_committed_gemma_guard_prompt_override_is_labelled_and_the_base_without_a_record_keeps_every_row_out():
    """gemma-2-2b's Q6_K and Q5_K_M logs say 'guard prompt ... (EVAL_GUARD_CONTEXT)' (labelled, not excluded);
    its bf16, Q8_0 and Q4_K_M have no guard record, so the base is not eligible and neither is any row."""
    d = rows(sc.build(HERE / "results" / "raw" / "gemma-2-2b"))
    assert all(r["verdict"] == "not-eligible" for r in d.values())
    assert d["Q6_K"]["guard"]["mode"] == "strict" and d["Q6_K"]["guard"]["labels"] == ["guard prompt override (EVAL_GUARD_CONTEXT)"]
    assert d["Q8_0"]["guard"]["mode"] == "missing" and d["bf16"]["guard"]["mode"] == "missing"
    assert any("the base format does not allow a ship row" in x for x in d["Q6_K"]["reasons"])


def test_committed_folders_are_all_full_splits_and_verdicts_are_the_proposals():
    """Every committed model folder is on the full splits, so none is not-eligible because of n."""
    for folder in (QWEN, *sorted((HERE / "results" / "raw").glob("*/"))):
        if not folder.is_dir() or folder.name in ("logs",) or not any((folder / "bf16").glob("*.jsonl")):
            continue
        for r in sc.build(folder)["rows"]:
            assert not any("items" in x and "scored on" in x for x in r["reasons"]), (folder.name, r["format"])
            for t, v in r["tasks"].items():
                if t in sc.FULL_ITEMS:
                    assert v["n"] == sc.FULL_ITEMS[t], (folder.name, r["format"], t)
