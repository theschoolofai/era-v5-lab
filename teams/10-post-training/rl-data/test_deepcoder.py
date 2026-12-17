"""Tests for the DeepCoder adapter. Inline fixtures are for testing only."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys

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


def test_prepare_reads_the_pinned_shards_and_dedupes(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq
    good = {"problem": "Solve it using the programming language python.", "tests": json.dumps([{"type": "stdin_stdout", "input": "1\n", "output": "1\n"}]),
            "solutions": ["```python\nprint(input())\n```"]}
    shard = tmp_path / "train-00001-of-00005.parquet"
    pq.write_table(pa.Table.from_pylist([good, good, {**good, "problem": "Use Rust."}]), shard)
    monkeypatch.setitem(deepcoder.SHARD_SHA256S, shard.name, deepcoder.sha256_file(shard))
    out = tmp_path / "c.jsonl"
    deepcoder.prepare([shard], 0, out)
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(rows) == 1 and rows[0]["source"].endswith("/primeintellect/train-00001-of-00005.parquet#0")
    monkeypatch.setitem(deepcoder.SHARD_SHA256S, shard.name, "0" * 64)
    with pytest.raises(ValueError, match="not a pinned"):
        deepcoder.prepare([shard], 0, out)


def test_verify_manifest_lists_only_the_shards_the_candidates_come_from(tmp_path, monkeypatch):
    prefix = f"{deepcoder.DATASET}@{deepcoder.REVISION}/primeintellect/"
    cands = tmp_path / "c.jsonl"
    task = {"id": "deepcoder/primeintellect/train-00002-of-00005/3", "source": prefix + "train-00002-of-00005.parquet#3", "reference": "x"}
    cands.write_text(json.dumps(task) + "\n", encoding="utf-8")
    monkeypatch.setattr(deepcoder, "_score_clean", lambda path: ([{"id": task["id"]}], [{"id": task["id"], "correct": 1, "wrong": 0, "tests": 1}], []))
    deepcoder.verify_without_decontamination(cands, tmp_path / "o.jsonl", tmp_path / "m.json")
    man = json.loads((tmp_path / "m.json").read_text())
    assert man["shards"] == ["train-00002-of-00005.parquet"] and list(man["shard_sha256s"]) == man["shards"]
    for bad in (prefix + "train-00009-of-00005.parquet#1", "other/dataset@abc/primeintellect/train-00002-of-00005.parquet#1", None):
        cands.write_text(json.dumps({**task, "source": bad}) + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match="not a pinned"):
            deepcoder.verify_without_decontamination(cands, tmp_path / "o.jsonl", tmp_path / "m.json")
