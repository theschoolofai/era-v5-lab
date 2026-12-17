"""Tests for the proposed RL code top-up. Inline fixtures are for testing only."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_code_topup as topup  # noqa: E402
import build_deepcoder as deepcoder  # noqa: E402
import stdio_check  # noqa: E402

parametrize = pytest.mark.parametrize

HEAD = "Solve the following coding problem using the programming language python:\n\n"
TAIL = ("\n\nThe input will be stdin and you should print your solution to stdout\n\n\n"
        "Now solve the problem and return the code.")
PROBLEM = ("You are given two integers on one line. Print the sum of twice the first integer and the second one.\n\n"
           "Input\n\nTwo integers a and b.\n\nOutput\n\nOne integer.\n\n"
           "Examples\n\nInput\n\n2 3\n\nOutput\n\n7")
SOLUTION = "a, b = map(int, input().split())\nprint(2 * a + b)"
FENCED = f"```python\n{SOLUTION}\n```"


def case(a: int, b: int) -> dict:
    return {"input": f"{a} {b}\n", "output": f"{2 * a + b}\n"}


def task(problem: str = PROBLEM, tests: list | None = None, rating: int = 800, i: int = 0,
         references: list | None = None) -> dict:
    tests = [case(i + k + 2, 2 * k + 3) for k in range(6)] if tests is None else tests
    return {"id": f"cc-codeforces-{i}", "kind": "stdio", "statement": problem, "tests": tests, "time_limit_s": 4,
            "judge": "codeforces", "rating": rating, "provenance": {"cf_contest_id": 100 + i},
            "references": [FENCED] if references is None else references}


def reason(problem: str = PROBLEM, tests: list | None = None) -> str | None:
    return topup.screen_reason(task(problem, tests), lambda text: False)


def test_body_drops_only_the_dataset_wrapper():
    assert topup.body(HEAD + PROBLEM + TAIL) == PROBLEM == topup.body(PROBLEM)


def test_fenced_solutions_read_back():
    assert stdio_check.extract_code(topup.fenced(SOLUTION))[0] == SOLUTION + "\n"
    assert topup.fenced("print('```')") is None


def test_plain_task_passes_the_screen():
    assert reason() is None
    assert topup.screen_reason(task(references=[]), lambda s: False) == "no_python3_reference"
    assert topup.screen_reason(task(), lambda s: True) == "sft_heldout_rule"


@parametrize("problem, expected", [
    ("Input\n\nOne integer n between 1 and 30 on a single line.\n\nOutput\n\nOne integer.", "statement_less"),
    (PROBLEM.replace("Print the sum", "<image> Print the sum"), "needs_an_image"),
    (PROBLEM + "\n\nNote\n\nSee <image> for the first example.", None),
    ("This is an interactive problem. " + PROBLEM, "interactive"),
    (PROBLEM + "\nIf there are multiple answers, print any of them.", "several_right_answers"),
    (PROBLEM + "\nYou may print the numbers in any order.", "several_right_answers"),
    (PROBLEM + "\nPrint the two numbers in an arbitrary order.", "several_right_answers"),
    (PROBLEM + "\n\nNote\n\n[3, 4] is also a correct answer.", "several_right_answers"),
    (PROBLEM + "\nCount how many ways there are; there are many ways to reach a cell.", None),
    (PROBLEM + "\nThe flights are listed in arbitrary order.", None),
    (PROBLEM + "\nPrint YES or NO. You can print each letter in any case (upper or lower).", "any_letter_case"),
    (PROBLEM + "\nYou can output each of the letters in any register.", "any_letter_case"),
    (PROBLEM + '\nYou can print each character either upper- or lowercase ("YeS" and "yes" are valid).', "any_letter_case"),
    (PROBLEM + '\nThe strings "yEs" and "yes" will be recognized as a positive answer.', "any_letter_case"),
    (PROBLEM.replace("One integer.", "One integer, any positive value of x that fits."), "several_right_answers"),
    (PROBLEM + "\n\nNote\n\nIn the third test any string without y in those places will be valid.", "several_right_answers"),
    (PROBLEM + "\n\nNote\n\nSome (not all) possible answers are shown.", "several_right_answers"),
    (PROBLEM.replace("Input", "There are never any ties.\n\nInput", 1), None),
    (PROBLEM.replace("One integer.", "One integer, the sum modulo 109 + 7."), "damaged_formula"),
    (PROBLEM.replace("One integer.", "One integer, the sum modulo 10^9 + 7."), None),
    (PROBLEM + "\nConstraints: 1 <= n <= 105.", "broken_exponent"),
    (PROBLEM + "\nConstraints: 1 ≤ n ≤ 2·105 and -109 <= a_i <= 109.", "broken_exponent"),
    (PROBLEM + "\nConstraints: n up to 1018, error <= 10-6.", "broken_exponent"),
    (PROBLEM + "\nConstraints: 1 <= n <= 10^5 and -10^9 <= a_i <= 10^9 and n <= 1000.", None),
    (PROBLEM + "\nThere are 105 items in the shop.", None),
    (PROBLEM + "\nThe string consists of lowercase letters.", None),
    (PROBLEM + "\nThe absolute or relative error must not exceed 10^{-6}.", "needs_numeric_tolerance"),
    # Bounds given in words, before the examples.
    (PROBLEM.replace("Two integers a and b.", "Two integers. The length doesn't exceed 105."), "broken_exponent"),
    (PROBLEM.replace("Two integers a and b.", "A string of 1 to 106 letters."), "broken_exponent"),
    (PROBLEM.replace("Two integers a and b.", "Two integers, strictly less than 230."), "broken_exponent"),
    (PROBLEM.replace("Two integers a and b.", "Two integers (0 ≤ a, b ≤ 264 - 1)."), "broken_exponent"),
    (PROBLEM.replace("Two integers a and b.", "Two integers (1 ≤ n < 10100000)."), "broken_exponent"),
    (PROBLEM.replace("Two integers a and b.", "Two integers up to a googol, 10100."), "broken_exponent"),
    (PROBLEM.replace("Two integers a and b.", "Two integers (1 ≤ n ≤ 10100 000)."), "broken_exponent"),
    (PROBLEM.replace("Two integers a and b.", "Two integers (1 ≤ n ≤ 100000), such as 10100."), None),
    (PROBLEM.replace("Two integers a and b.", "Two integers, at most 250, one of them 1,105 or 105.5."), None),
    (PROBLEM.replace("One integer.", "One integer modulo 998 244 353."), None),
    (PROBLEM + "\n\nNote\n\nTheir sum is 105.", None),
])
def test_statement_rules(problem, expected):
    assert reason(problem) == expected


def test_benchmark_problem_id_exclusion_drops_by_contest_index_and_id():
    t_cf = task(words("p", 50), i=1)
    t_cf["provenance"] = {"cf_contest_id": 1995, "cf_index": "B1"}
    t_keep = task(words("q", 50), i=2)
    t_keep["provenance"] = {"cf_contest_id": 100, "cf_index": "A"}
    kept, removed = topup.screen_rows([t_cf, t_keep], lambda s: False, benchmark_ids=frozenset({"1995B1"}))
    assert kept == [t_keep]
    assert removed == {"excluded_benchmark_id": 1}


def test_screens_on_the_tests():
    assert reason(tests=[case(i, i) for i in range(2, 6)]) == "fewer_than_5_tests"
    same = [{**case(i, i), "output": "1\n"} for i in range(2, 9)]
    assert reason(tests=same) == "free_reward_constant"
    echo = [{**case(i, i + 1), "output": f"{i} {i + 1}\n"} for i in range(2, 9)]
    assert reason(tests=echo) == "free_reward_trivial_program"
    total = [{**case(i, i + 1), "output": f"{2 * i + 1}\n"} for i in range(2, 9)]
    assert reason(tests=total) == "free_reward_trivial_program"
    long_float = [{**case(i, i), "output": f"{i}.1234567\n"} for i in range(2, 9)]
    assert reason(tests=long_float) == "needs_numeric_tolerance"
    huge = [{**case(i, i), "output": "7 " * stdio_check.MAX_OUTPUT_CHARS} for i in range(2, 9)]
    assert reason(tests=huge) == "unscorable_outputs"
    assert reason(tests=[{**case(i, i), "output": ""} for i in range(2, 9)]) == "unscorable_outputs"


def test_shown_examples_plus_one_constant_is_free():
    tests = [{"input": "2 3\n", "output": "7\n"}]
    tests += [{**case(i, 10 * i), "output": "0\n"} for i in range(20, 25)]
    assert reason(tests=tests) == "free_reward_after_examples"


def test_listed_rows_and_their_copies_are_dropped():
    first, copy = task(words("a", 50), i=0), task(words("a", 50), i=10)
    other = task(words("b", 50), i=20)
    kept, removed = topup.screen_rows([first, copy, other], lambda s: False, frozenset({first["id"]}))
    assert kept == [other]
    assert removed == {"excluded_after_reading": 1, "duplicate_in_candidates": 1}


def test_screen_drops_repeats_and_orders_by_rating():
    tasks = [task(words("a", 50), rating=0, i=0), task(words("b", 50), rating=1500, i=10),
             task(words("c", 50), rating=800, i=20), task(words("c", 50).upper(), rating=900, i=30),
             task(words("d", 50), rating=800, i=40), task(words("e", 50), i=40)]
    kept, removed = topup.screen_rows(tasks, lambda s: False)
    assert [t["id"][-2:] for t in kept] == ["20", "40", "10", "-0"]
    assert removed == {"duplicate_in_candidates": 2}


def test_heldout_rule_is_the_packs_rule():
    pack_admission = pytest.importorskip("pack_admission")
    source_index = pytest.importorskip("source_index")
    policy = json.loads(topup.OCR2_POLICY.read_text(encoding="utf-8"))
    pack, mine = pack_admission.heldout_selector(policy), topup.heldout_rule()
    texts = [f"problem {i}  with\nodd   spacing" for i in range(3000)]
    want = [pack("sha256:" + source_index.family_sha256(t)) for t in texts]
    assert [mine(t) for t in texts] == want and any(want)


def words(prefix: str, n: int) -> str:
    return " ".join(f"{prefix}{i}" for i in range(n))


def candidate(cid: str, statement: str, tests: list[tuple[str, str]]) -> dict:
    return {"id": cid, "statement": HEAD + statement + TAIL, "tests": [{"input": i, "output": o} for i, o in tests]}


def test_duplicates_by_statement_or_tests():
    long_tests = [(f"{i} 100000 200000 300000 400000", str(i)) for i in range(6)]
    short_tests = [(str(i), str(i * i)) for i in range(6)]
    candidates = [
        candidate("same_text", words("alpha", 60), [("1", "9")]),
        candidate("part_text", words("beta", 30) + " " + words("own", 60), [("2", "9")]),
        candidate("long_tests", words("gamma", 60), long_tests),
        candidate("short_tests", words("delta", 60), short_tests),
        candidate("two_short", words("eps", 60), [("1", "1"), ("2", "4")] + [(f"{i}", "x") for i in range(10, 20)]),
        candidate("new", words("zeta", 60), [("7 8 9", "24")]),
    ]
    rows = [
        ("aizu/r0", words("alpha", 60), []),
        ("codeforces/r1", words("beta", 30) + " " + words("other", 20), []),
        ("aizu/r2", words("q", 40), long_tests[:2]),
        ("atcoder/r3", words("r", 40), short_tests[:4]),
        ("aizu/r4", words("s", 40), [("1", "1"), ("2", "4")]),
    ]
    found, judges, _ = topup.find_duplicates(candidates, rows, held=lambda text: text.startswith("beta0 "))
    assert set(found) == {"same_text", "part_text", "long_tests", "short_tests"}
    assert found["long_tests"] == ["shared_tests"] and found["same_text"] == ["statement:key"]
    assert found["part_text"][-1] == "sft_heldout_family" and judges["part_text"] == {"codeforces"}
    assert judges["short_tests"] == {"atcoder"}


def write_source(tmp_path: Path, monkeypatch, rows: list[dict]) -> str:
    """A tiny pinned parquet with the code_contests columns the readers use."""
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    pairs = pa.struct([("input", pa.list_(pa.string())), ("output", pa.list_(pa.string()))])
    solutions = pa.struct([("language", pa.list_(pa.int64())), ("solution", pa.list_(pa.string()))])
    kinds = {"public_tests": pairs, "private_tests": pairs, "generated_tests": pairs, "solutions": solutions}
    table = pa.table({key: pa.array([r[key] for r in rows], kinds.get(key)) for key in rows[0]})
    name = "train-00000-of-00039-test.parquet"
    pq.write_table(table, tmp_path / name)
    pins = tmp_path / "pins.json"
    pins.write_text(json.dumps({"files": [{"file": name, "sha256": deepcoder.sha256_file(tmp_path / name)}]}))
    monkeypatch.setattr(topup, "PINS", pins)
    return name


def source_row(name: str, source: int = 2, **changed) -> dict:
    some = {"input": [str(i) for i in range(30)], "output": [str(i * i) for i in range(30)]}
    none = {"input": [], "output": []}
    return {"name": name, "description": f"statement of {name}", "source": source, "cf_rating": 900,
            "cf_contest_id": 12, "cf_index": "A", "input_file": "", "output_file": "", "difficulty": 7,
            "public_tests": {"input": ["a"], "output": ["b"]}, "private_tests": none, "generated_tests": some,
            "solutions": {"language": [2, 3, 1, 3], "solution": ["c++", "print(1)", "print 2", "print('```')"]}, **changed}


def test_reads_codeforces_rows_with_python3_references(tmp_path, monkeypatch):
    rows = [source_row("1_A. One"), source_row("aizu one", source=6), source_row("2_B. File", input_file="in.txt"),
            source_row("1_A. One", cf_rating=0, solutions={"language": [1], "solution": ["print 2"]},
                       private_tests=None)]
    file = write_source(tmp_path, monkeypatch, rows)
    counts = topup.collections.Counter()
    tasks = list(topup.codeforces_tasks(tmp_path, counts))
    assert counts == {"codeforces_rows": 3, "refused_by_v1_builder": 1}
    assert [t["id"] for t in tasks] == ["cc-codeforces-1_A__One", "cc-codeforces-1_A__One-2"]
    first, second = tasks
    assert len(first["tests"]) == stdio_check.MAX_TESTS and first["tests"][:2] == [
        {"input": "a", "output": "b"}, {"input": "0", "output": "0"}]
    assert first["provenance"]["tests_available"] == 31 and first["provenance"]["source_ordinal"] == 0
    assert first["provenance"]["file"] == file and second["provenance"]["source_ordinal"] == 3
    assert first["references"] == ["```python\nprint(1)\n```"] and second["references"] == []
    assert (first["rating"], second["rating"], first["licence_table_set"]) == (900, 0, topup.SET_ID)


def test_dedup_rows_cover_the_scored_tests_and_can_skip_a_judge(tmp_path, monkeypatch):
    rows = [source_row("one", source=6), source_row("two", private_tests=None)]
    file = write_source(tmp_path, monkeypatch, rows)
    counts: dict = {}
    read = list(topup.code_contests_rows(tmp_path, counts))
    assert [r[0] for r in read] == [f"aizu/{file}#0", f"codeforces/{file}#1"]
    assert read[0][2][0] == ("a", "b") and len(read[0][2]) == 1 + stdio_check.MAX_TESTS
    assert counts == {"files": 1, "rows": 2, "tests": 42}
    assert [r[0] for r in topup.code_contests_rows(tmp_path, {}, frozenset({"codeforces"}))] == [f"aizu/{file}#0"]
    topup.PINS.write_text(json.dumps({"files": [{"file": file, "sha256": "0" * 64}]}))
    with pytest.raises(ValueError, match="pin"):
        list(topup.code_contests_rows(tmp_path, {}))


def fake_score(task, completion):
    if completion == deepcoder.WRONG:
        return {"reward": 0, "reason": "wrong answer on a test"}
    ok = "good" in completion
    return {"reward": int(ok), "reason": "all tests passed" if ok else completion}


def test_check_task_tries_each_reference():
    task, why = topup.check_task({"id": "a", "references": ["error on a test", "good"]}, fake_score)
    assert task == {"id": "a"} and why is None
    assert topup.check_task({"id": "a", "references": ["error on a test"]}, fake_score) == (None, "error on a test")


@pytest.mark.parametrize("references", [["good", "wrong answer on a test"], ["wrong answer on a test", "good"]])
def test_references_that_disagree_drop_the_task(references):
    assert topup.check_task({"id": "a", "references": references}, fake_score) == (None, "references disagree")


def test_a_reference_that_only_fails_to_run_does_not_drop_the_task():
    task, why = topup.check_task({"id": "a", "references": ["good", "timeout on a test"]}, fake_score)
    assert task == {"id": "a"} and why is None


def test_check_task_rejects_unstable_and_trivial():
    calls = []

    def flaky(task, completion):
        calls.append(completion)
        return {"reward": int(len(calls) == 1), "reason": "x"}

    assert topup.check_task({"id": "a", "references": ["r"]}, flaky) == (None, "reference not stable")
    assert topup.check_task({"id": "a", "references": ["r"]}, lambda t, c: {"reward": 1, "reason": "ok"})[0] is None


def test_reference_must_pass_with_time_to_spare():
    limits = []

    def timed(task, completion):
        limits.append(task["time_limit_s"])
        return fake_score(task, completion)

    task, _ = topup.check_task({"id": "a", "time_limit_s": 4, "references": ["good"]}, timed)
    assert limits == [2.0, 2.0, 4] and task["time_limit_s"] == 4


def test_docker_failure_stops_the_run():
    with pytest.raises(RuntimeError, match="Docker failed"):
        topup.check_task({"id": "a", "references": ["r"]}, lambda t, c: {"reward": 0, "reason": "runner exited with 125"})
    with pytest.raises(RuntimeError, match="runner failed"):
        topup.select([{"id": str(i), "references": ["r"]} for i in range(30)], 0, 2,
                     lambda t, c: {"reward": 0, "reason": "runner exited with 1"}, progress=lambda s: None)


def test_select_takes_the_first_passing_in_order():
    candidates = [{"id": str(i), "references": ["bad" if i % 3 == 0 else "good"]} for i in range(100)]
    kept, counts = topup.select(candidates, 10, 4, fake_score, progress=lambda s: None)
    assert [t["id"] for t in kept] == [str(i) for i in range(100) if i % 3][:10]
    assert counts["kept"] == 10 and counts["checked"] == 15 and counts["skipped"] == {"bad": 5}


def test_scores_a_real_program(monkeypatch):
    if not sys.platform.startswith("linux"):
        pytest.skip("the local runner is used on Linux only here")
    monkeypatch.setattr(stdio_check, "RUNNER_KIND", "local_unisolated")  # trusted fixture code
    wrong, broken = "```python\nprint(0)\n```", "```python\nraise SystemExit(1)\n```"
    assert topup.check_task(task(references=[wrong, FENCED]), stdio_check.score) == (None, "references disagree")
    kept, why = topup.check_task(task(references=[broken, FENCED]), stdio_check.score)
    assert why is None and "references" not in kept


def verify_inputs(tmp_path: Path, skipped=("codeforces",), screened="a", **changed) -> list[str]:
    work = tmp_path / "audit"
    work.mkdir()
    tasks = [task(i=i, references=["good"]) for i in range(3)]
    deduped = topup.write_jsonl(tmp_path / "deduped.jsonl", tasks)
    clean = work / f"{topup.SET_ID}.clean.jsonl"
    clean_sha = topup.write_jsonl(clean, tasks)
    record = {"set": topup.SET_ID, "ok": True, "scope": "full set", "set_sha256": deepcoder.FINGERPRINT_SHA256,
              "rows_canary": 0, "rows_in": 3, "rows_flagged": 0, "rows_kept": 3,
              "checks": {"clean_file_flags_0": True}, "inputs": [{"sha256": deduped}],
              "clean": [{"name": clean.name, "sha256": clean_sha}], **changed}
    (work / "record.json").write_text(json.dumps(record))
    (tmp_path / "screen.json").write_text(json.dumps({"candidates_sha256": screened}))
    (tmp_path / "dedup.json").write_text(json.dumps({"candidates_sha256": "a", "deduped_sha256": deduped,
                                                     "compared_without_judges": list(skipped)}))
    return ["verify", "--record", str(work / "record.json"), "--target", "2", "--workers", "2",
            "--screen-report", str(tmp_path / "screen.json"), "--dedup-report", str(tmp_path / "dedup.json"),
            "--out-dir", str(tmp_path / "out"), "--manifest", str(tmp_path / "m.json")]


@pytest.fixture
def pinned_docker(monkeypatch):
    monkeypatch.setattr(stdio_check, "RUNNER_KIND", "docker")
    monkeypatch.setattr(stdio_check, "IMAGE", "python@sha256:" + "0" * 64)
    monkeypatch.setattr(stdio_check, "score", fake_score)


def test_verify_then_build_give_the_same_bytes(tmp_path, monkeypatch, pinned_docker):
    assert topup.main(verify_inputs(tmp_path)) == 0
    manifest = json.loads((tmp_path / "m.json").read_text())
    ids = tmp_path / "out" / f"{topup.NAME}.ids.txt"
    assert manifest["tasks"] == 2 and ids.read_text().count("\n") == 2 and manifest["status"].startswith("proposed")
    assert manifest["ids_file_sha256"] == hashlib.sha256(ids.read_bytes()).hexdigest()
    assert "cc-codeforces-" not in (tmp_path / "m.json").read_text()  # the manifest holds no task id
    assert manifest["selected"]["contest_ids"] == {"min": 100, "max": 101, "tasks_without_one": 0}
    packed = topup.read_jsonl(tmp_path / "out" / f"{topup.NAME}.tasks.jsonl")
    pool = topup.read_jsonl(tmp_path / "out" / f"{topup.NAME}.pool.jsonl")
    assert all("references" not in t for t in packed)
    assert pool == [{"id": t["id"], "text": t["statement"]} for t in packed]
    monkeypatch.setattr(topup, "codeforces_tasks", lambda folder, counts: iter([task(i=i) for i in (2, 1, 0)]))
    rebuild = ["build", "--code-contests", "x", "--ids", str(ids), "--manifest", str(tmp_path / "m.json"),
               "--out-dir", str(tmp_path / "again")]
    assert topup.main(rebuild) == 0
    lines = ids.read_text().splitlines()
    ids.write_text("\n".join(reversed(lines)) + "\n")
    with pytest.raises(ValueError, match="id file"):
        topup.main(rebuild)
    ids.write_text("cc-codeforces-2\n")
    with pytest.raises(ValueError, match="id list|id file"):
        topup.main(rebuild)
    del manifest["ids_file_sha256"]  # the id file check cannot be skipped by leaving the field out
    (tmp_path / "m.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="no ids_file_sha256"):
        topup.main(rebuild)


def test_verify_refuses_a_dedup_that_left_out_pool_judges(tmp_path, pinned_docker):
    with pytest.raises(ValueError, match="left out"):
        topup.main(verify_inputs(tmp_path, skipped=("codeforces", "aizu")))


def test_verify_refuses_reports_of_two_different_runs(tmp_path, pinned_docker):
    with pytest.raises(ValueError, match="screened file"):
        topup.main(verify_inputs(tmp_path, screened="b"))


def test_the_read_exclusions_are_sorted_code_contests_ids():
    ids = topup.READ_LIST.read_text().split()
    assert ids == sorted(set(ids)) and all(i.startswith("cc-codeforces-") for i in ids)


def test_dedup_refuses_an_unknown_judge(tmp_path):
    (tmp_path / "c.jsonl").write_text("")
    with pytest.raises(ValueError, match="unknown judge"):
        topup.main(["dedup", "--candidates", str(tmp_path / "c.jsonl"), "--code-contests", "x", "--skip-judge", "cf",
                    "--out", str(tmp_path / "o"), "--report", str(tmp_path / "r")])


@parametrize("changed", [{"ok": False}, {"scope": "partial"}, {"rows_canary": 1}, {"set_sha256": "0" * 64},
                         {"checks": {}}, {"inputs": [{"sha256": "0" * 64}]}])
def test_verify_needs_a_clean_full_decontamination_record(tmp_path, pinned_docker, changed):
    with pytest.raises(ValueError):
        topup.main(verify_inputs(tmp_path, **changed))


def test_verify_needs_the_pinned_docker_runner(tmp_path, monkeypatch, pinned_docker):
    monkeypatch.setattr(stdio_check, "IMAGE", "python:3.12-slim")
    with pytest.raises(ValueError, match="digest"):
        topup.main(verify_inputs(tmp_path))


def test_verify_reports_a_missed_target(tmp_path, pinned_docker):
    args = verify_inputs(tmp_path)
    args[args.index("--target") + 1] = "50"
    assert topup.main(args) == 1
    assert not (tmp_path / "m.json").exists()


def test_verify_without_decontamination_uses_the_deduplicated_file(tmp_path, pinned_docker):
    args = verify_inputs(tmp_path)
    i = args.index("--record")
    args[i:i + 2] = ["--deduped", str(tmp_path / "deduped.jsonl")]
    assert topup.main(args) == 0
    manifest = json.loads((tmp_path / "m.json").read_text())
    assert manifest["tasks"] == 2 and "no decontamination" in manifest["decontam"]["skipped"]


def test_verify_wants_exactly_one_of_record_and_deduped(tmp_path, pinned_docker):
    args = verify_inputs(tmp_path)
    with pytest.raises(ValueError, match="exactly one"):
        topup.main(args + ["--deduped", str(tmp_path / "deduped.jsonl")])
    i = args.index("--record")
    with pytest.raises(ValueError, match="exactly one"):
        topup.main(args[:i] + args[i + 2:])


def test_verify_refuses_a_deduped_file_that_changed(tmp_path, pinned_docker):
    args = verify_inputs(tmp_path)
    i = args.index("--record")
    other = tmp_path / "other.jsonl"
    other.write_text("{}\n")
    args[i:i + 2] = ["--deduped", str(other)]
    with pytest.raises(ValueError, match="does not match the deduplication report"):
        topup.main(args)
