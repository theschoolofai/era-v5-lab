"""Tests for the DeepCoder adapter. Inline fixtures are for testing only."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_deepcoder as deepcoder  # noqa: E402
import stdio_check  # noqa: E402

parametrize = pytest.mark.parametrize


def fixture_row() -> dict:
    return {
        "problem": "Solve the following coding problem using the programming language Python. Print the sum.",
        "solutions": ["```python\na, b = map(int, input().split())\nprint(a + b)\n```"],
        "tests": json.dumps([
            {"type": "stdin_stdout", "input": "2 3\n", "output": "5\n"},
            {"type": "stdin_stdout", "input": "4 -1\n", "output": "3\n"},
        ]),
    }


def test_converts_to_stdio_task_with_pinned_source():
    task = deepcoder.convert_row(fixture_row(), 42)
    assert task["id"].endswith("/42")
    assert task["licence_table_set"] == "rl-code-deepcoder"
    assert f"@{deepcoder.REVISION}/primeintellect/" in task["source"]
    assert task["tests"] == [
        {"input": "2 3\n", "output": "5\n"},
        {"input": "4 -1\n", "output": "3\n"},
    ]


@parametrize("tests", [
    "",
    "[]",
    '[{"type": "function_call", "input": "1", "output": "2"}]',
    '[{"type": "stdin_stdout", "input": "1", "output": 2}]',
    json.dumps([{"type": "stdin_stdout", "input": "1", "output": "2"}] * (stdio_check.MAX_TESTS + 1)),
])
def test_skips_unsupported_or_incomplete_cases(tests):
    assert deepcoder.convert_row({**fixture_row(), "tests": tests}, 0) is None


def test_skips_non_python_problem():
    row = fixture_row()
    row["problem"] = row["problem"].replace("Python", "Java")
    assert deepcoder.convert_row(row, 0) is None


def test_skips_problem_with_only_blank_expected_outputs():
    row = fixture_row()
    cases = json.loads(row["tests"])
    for case in cases:
        case["output"] = " \n"
    row["tests"] = json.dumps(cases)
    assert deepcoder.convert_row(row, 0) is None


def test_skips_unfenced_python_reference():
    row = fixture_row()
    row["solutions"] = ["a, b = map(int, input().split())\nprint(a + b)"]
    assert deepcoder.convert_row(row, 0) is None


def test_docker_verifier_scores_correct_and_wrong_python(monkeypatch):
    if not shutil.which("docker") or subprocess.run(
        ["docker", "image", "inspect", stdio_check.IMAGE], capture_output=True
    ).returncode:
        pytest.skip("Docker with the Python sandbox image is required")
    monkeypatch.setattr(stdio_check, "RUNNER_KIND", "docker")
    task = deepcoder.convert_row(fixture_row(), 0)
    correct = stdio_check.score(task, task["reference"])
    wrong = stdio_check.score(task, deepcoder.WRONG)
    subtraction = "```python\na, b = map(int, input().split())\nprint(a - b)\n```"
    wrong_value = stdio_check.score(task, subtraction)
    assert (correct["reward"], correct["passed"], correct["total"]) == (1, 2, 2)
    assert (wrong["reward"], wrong["reason"]) == (0, "wrong answer on a test")
    assert (wrong_value["reward"], wrong_value["reason"]) == (0, "wrong answer on a test")


def test_task_id_and_source_carry_the_shard_name():
    row = {"problem": "Solve it using the programming language python.",
           "tests": json.dumps([{"type": "stdin_stdout", "input": "1\n", "output": "2\n"}]),
           "solutions": ["```python\nprint(2)\n```"]}
    task = deepcoder.convert_row(row, 7, "train-00003-of-00005.parquet")
    assert task["id"] == "deepcoder/primeintellect/train-00003-of-00005/7"
    assert task["source"].endswith("/primeintellect/train-00003-of-00005.parquet#7")


def test_every_primeintellect_shard_is_pinned_by_sha256():
    assert sorted(deepcoder.SHARD_SHA256S) == [f"train-0000{i}-of-00005.parquet" for i in range(5)]
    assert all(len(h) == 64 for h in deepcoder.SHARD_SHA256S.values())
    assert deepcoder.SHARD_SHA256S[deepcoder.SHARD] == deepcoder.SHARD_SHA256


def test_repeated_problem_text_keeps_one_copy():
    a = {"id": "x/1", "statement": "Add  two\nnumbers"}
    b = {"id": "y/9", "statement": "Add two numbers"}
    c = {"id": "y/10", "statement": "Subtract"}
    assert [t["id"] for t in deepcoder.dedupe_by_statement([a, b, c])] == ["x/1", "y/10"]


def candidate_row(index: int) -> dict:
    return {
        "id": f"deepcoder/primeintellect/train-00000-of-00005/{index}",
        "kind": "stdio",
        "statement": f"Print {index + 1}.",
        "tests": [{"input": f"{index} 1\n", "output": f"{index + 1}\n"}],
        "reference": f"```python\nprint({index + 1})\n```",
        "time_limit_s": 4,
        "source": f"{deepcoder.DATASET}@{deepcoder.REVISION}/primeintellect/{deepcoder.SHARD}#{index}",
        "licence": "MIT",
        "generator": "none (human competition problems and execution tests)",
        "licence_table_set": deepcoder.SET_ID,
    }


def write_candidates(path: Path, rows: list[dict]) -> Path:
    deepcoder.write_tasks(path, rows)
    return path


def install_sleep_scorer(monkeypatch, delays: dict[int, float], skipped: set[int]) -> dict:
    """Fake Docker scorer: gold passes unless the task is in `skipped`, WRONG scores 0, and calls overlap."""
    lock = threading.Lock()
    state = {"active": 0, "peak": 0}

    def score(task, completion):
        index = int(task["id"].rsplit("/", 1)[1])
        with lock:
            state["active"] += 1
            state["peak"] = max(state["peak"], state["active"])
        try:
            time.sleep(delays.get(index, 0.0))
            if completion == deepcoder.WRONG:
                return {"task_id": task["id"], "reward": 0, "passed": 0, "total": 1,
                        "reason": "wrong answer on a test"}
            if index in skipped:
                return {"task_id": task["id"], "reward": 0, "passed": 0, "total": 1,
                        "reason": "timeout on a test"}
            return {"task_id": task["id"], "reward": 1, "passed": 1, "total": 1,
                    "reason": "all tests passed"}
        finally:
            with lock:
                state["active"] -= 1

    monkeypatch.setattr(stdio_check, "RUNNER_KIND", "docker")
    monkeypatch.setattr(stdio_check, "score", score)
    return state


def test_parallel_workers_match_sequential_bytes_and_keep_input_order(monkeypatch, tmp_path):
    candidates = write_candidates(tmp_path / "candidates.jsonl", [candidate_row(i) for i in range(5)])
    # Earlier tasks sleep longer than later ones, so completion order differs from input order.
    state = install_sleep_scorer(monkeypatch, {0: 0.12, 1: 0.01, 2: 0.06, 3: 0.01, 4: 0.03}, skipped={1, 3})
    seq, par = tmp_path / "seq", tmp_path / "par"
    seq.mkdir()
    par.mkdir()

    deepcoder.verify_without_decontamination(candidates, seq / "tasks.jsonl", seq / "manifest.json", workers=1)
    assert state["peak"] == 1
    deepcoder.verify_without_decontamination(candidates, par / "tasks.jsonl", par / "manifest.json", workers=4)
    assert state["peak"] > 1

    assert (seq / "tasks.jsonl").read_bytes() == (par / "tasks.jsonl").read_bytes()
    assert (seq / "manifest.json").read_bytes() == (par / "manifest.json").read_bytes()
    assert deepcoder.sha256_file(seq / "tasks.jsonl") == deepcoder.sha256_file(par / "tasks.jsonl")
    assert deepcoder.sha256_file(seq / "manifest.json") == deepcoder.sha256_file(par / "manifest.json")

    manifest = json.loads((par / "manifest.json").read_text(encoding="utf-8"))
    assert [row["id"].rsplit("/", 1)[1] for row in manifest["verified_tasks"]] == ["0", "2", "4"]
    assert [row["id"].rsplit("/", 1)[1] for row in manifest["skipped_after_scoring"]] == ["1", "3"]
    assert manifest["shards"] == sorted(deepcoder.SHARD_SHA256S)
    assert manifest["shard_sha256s"] == deepcoder.SHARD_SHA256S


def write_decontamination_record(tmp_path: Path, rows: list[dict]) -> Path:
    clean_path = write_candidates(tmp_path / "clean.jsonl", rows)
    record = {
        "set": deepcoder.SET_ID,
        "ok": True,
        "scope": "full set",
        "set_sha256": deepcoder.FINGERPRINT_SHA256,
        "checks": {"clean_file_flags_0": True},
        "rows_in": len(rows) + 2,
        "rows_flagged": 1,
        "rows_canary": 0,
        "rows_kept": len(rows),
        "inputs": [{"sha256": "a" * 64}],
        "clean": [{"name": clean_path.name, "sha256": deepcoder.sha256_file(clean_path)}],
    }
    record_path = tmp_path / "clean.record.json"
    record_path.write_text(json.dumps(record), encoding="utf-8")
    return record_path


def test_validate_parallel_workers_match_sequential_and_fix_the_shard_list(monkeypatch, tmp_path):
    rows = [candidate_row(i) for i in range(4)]
    record_path = write_decontamination_record(tmp_path, rows)
    install_sleep_scorer(monkeypatch, {0: 0.1, 1: 0.01, 2: 0.05, 3: 0.01}, skipped={2})
    seq, par = tmp_path / "seq", tmp_path / "par"
    seq.mkdir()
    par.mkdir()

    deepcoder.validate(record_path, seq / "tasks.jsonl", seq / "manifest.json", workers=1)
    deepcoder.validate(record_path, par / "tasks.jsonl", par / "manifest.json", workers=4)

    assert (seq / "tasks.jsonl").read_bytes() == (par / "tasks.jsonl").read_bytes()
    assert (seq / "manifest.json").read_bytes() == (par / "manifest.json").read_bytes()
    assert deepcoder.sha256_file(seq / "tasks.jsonl") == deepcoder.sha256_file(par / "tasks.jsonl")
    assert deepcoder.sha256_file(seq / "manifest.json") == deepcoder.sha256_file(par / "manifest.json")

    manifest = json.loads((par / "manifest.json").read_text(encoding="utf-8"))
    assert "shard" not in manifest and "shard_sha256" not in manifest
    assert manifest["shards"] == sorted(deepcoder.SHARD_SHA256S)
    assert manifest["shard_sha256s"] == deepcoder.SHARD_SHA256S
    assert [row["id"].rsplit("/", 1)[1] for row in manifest["verified_tasks"]] == ["0", "1", "3"]


@pytest.mark.parametrize("workers", [1, 4])
def test_runner_exit_still_raises_runtime_error(monkeypatch, tmp_path, workers):
    candidates = write_candidates(tmp_path / "candidates.jsonl", [candidate_row(0)])
    monkeypatch.setattr(stdio_check, "RUNNER_KIND", "docker")
    monkeypatch.setattr(stdio_check, "score", lambda task, completion: {
        "task_id": task["id"], "reward": 0, "passed": 0, "total": 1, "reason": "runner exited with 125"})
    with pytest.raises(RuntimeError, match="Docker runner failed for .*: runner exited with 125"):
        deepcoder.verify_without_decontamination(candidates, tmp_path / "tasks.jsonl",
                                                 tmp_path / "manifest.json", workers=workers)


@pytest.mark.parametrize("workers", [1, 4])
def test_negative_control_failure_still_raises_runtime_error(monkeypatch, tmp_path, workers):
    candidates = write_candidates(tmp_path / "candidates.jsonl", [candidate_row(0)])
    monkeypatch.setattr(stdio_check, "RUNNER_KIND", "docker")
    monkeypatch.setattr(stdio_check, "score", lambda task, completion: {
        "task_id": task["id"], "reward": 1, "passed": 1, "total": 1, "reason": "all tests passed"})
    with pytest.raises(RuntimeError, match="negative control failed for .*: all tests passed"):
        deepcoder.verify_without_decontamination(candidates, tmp_path / "tasks.jsonl",
                                                 tmp_path / "manifest.json", workers=workers)


def test_parallel_workers_report_the_first_failure_in_input_order(monkeypatch, tmp_path):
    candidates = write_candidates(tmp_path / "candidates.jsonl", [candidate_row(i) for i in range(3)])

    def score(task, completion):
        index = int(task["id"].rsplit("/", 1)[1])
        if index == 0:
            time.sleep(0.1)
            return {"task_id": task["id"], "reward": 0, "passed": 0, "total": 1, "reason": "runner exited with 1"}
        return {"task_id": task["id"], "reward": 0, "passed": 0, "total": 1, "reason": "runner exited with 2"}

    monkeypatch.setattr(stdio_check, "RUNNER_KIND", "docker")
    monkeypatch.setattr(stdio_check, "score", score)
    with pytest.raises(RuntimeError, match="train-00000-of-00005/0: runner exited with 1"):
        deepcoder.verify_without_decontamination(candidates, tmp_path / "tasks.jsonl",
                                                 tmp_path / "manifest.json", workers=4)


@pytest.mark.parametrize("workers", [0, -1, -8])
def test_workers_must_be_positive(tmp_path, workers):
    with pytest.raises(ValueError, match="workers must be at least 1"):
        deepcoder._score_clean(tmp_path / "unused.jsonl", workers=workers)


def verify_argv(tmp_path: Path, *extra: str) -> list[str]:
    return [
        "build_deepcoder.py", "verify",
        "--candidates", str(tmp_path / "candidates.jsonl"),
        "--out", str(tmp_path / "tasks.jsonl"),
        "--manifest", str(tmp_path / "manifest.json"),
        *extra,
    ]


def test_cli_workers_default_and_explicit(tmp_path):
    parser = deepcoder._parser()
    assert parser.parse_args(verify_argv(tmp_path)[1:]).workers == 1
    assert parser.parse_args(verify_argv(tmp_path, "--workers", "4")[1:]).workers == 4


def test_parallel_timeout_is_retried_sequentially_preserving_order(monkeypatch, tmp_path):
    candidates = tmp_path / "candidates.jsonl"
    rows = [
        {
            "id": f"dc-retry-{i}",
            "prompt": f"Solve {i}",
            "tests": [{"input": f"{i}\n", "output": f"{i}\n"}],
            "reference": f"print({i})",
        }
        for i in range(4)
    ]
    candidates.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    attempts: dict[str, int] = {}
    lock = threading.Lock()

    def flaky_timeout_score(task, code):
        if code == deepcoder.WRONG:
            return {"reward": 0, "reason": "wrong answer on a test", "total": 1}
        with lock:
            attempts[task["id"]] = attempts.get(task["id"], 0) + 1
            n = attempts[task["id"]]
        if task["id"] == "dc-retry-1" and n == 1:
            return {"reward": 0, "reason": "timeout on a test", "total": 1}
        if task["id"] == "dc-retry-2":
            return {"reward": 0, "reason": "wrong answer on a test", "total": 1}
        return {"reward": 1, "reason": "all tests passed", "total": 1}

    monkeypatch.setattr(deepcoder.stdio_check, "RUNNER_KIND", "docker")
    monkeypatch.setattr(deepcoder.stdio_check, "score", flaky_timeout_score)

    out = tmp_path / "tasks.jsonl"
    man = tmp_path / "manifest.json"
    deepcoder.verify_without_decontamination(candidates, out, man, workers=4)
    manifest = json.loads(man.read_text(encoding="utf-8"))
    assert [t["id"] for t in manifest["verified_tasks"]] == ["dc-retry-0", "dc-retry-1", "dc-retry-3"]
    assert manifest["skipped_after_scoring"] == [{"id": "dc-retry-2", "reason": "wrong answer on a test"}]
    assert attempts["dc-retry-1"] == 2
    assert attempts["dc-retry-2"] == 1


def test_cli_forwards_workers_to_both_verify_paths(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(deepcoder, "verify_without_decontamination",
                        lambda candidates, output, manifest_path, *, workers=1: seen.update(workers=workers))
    monkeypatch.setattr(sys, "argv", verify_argv(tmp_path, "--workers", "3"))
    deepcoder.main()
    assert seen["workers"] == 3

    seen.clear()
    monkeypatch.setattr(deepcoder, "validate",
                        lambda record_path, output, manifest_path, *, workers=1: seen.update(workers=workers))
    monkeypatch.setattr(sys, "argv", [
        "build_deepcoder.py", "verify", "--record", str(tmp_path / "record.json"),
        "--out", str(tmp_path / "tasks.jsonl"), "--manifest", str(tmp_path / "manifest.json"),
        "--workers", "2"])
    deepcoder.main()
    assert seen["workers"] == 2


def test_cli_rejects_nonpositive_workers(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", verify_argv(tmp_path, "--workers", "0"))
    with pytest.raises(SystemExit):
        deepcoder.main()
    with pytest.raises(SystemExit):
        deepcoder._parser().parse_args(["prepare", "--shard", "s", "--out", "o", "--workers", "2"])
