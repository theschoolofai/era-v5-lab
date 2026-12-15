"""CPU tests for rescore.py and fetch_sources.py on made-up records and a made-up source file.

No network, no Docker, no benchmark item and no model completion: the checker here is a stand-in that calls a
completion correct when it ends with the task's answer.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent.parent
MANIFEST_SHA = "ab" * 32
OTHER_SHA = "cd" * 32


def load(name: str):
    spec = importlib.util.spec_from_file_location(f"r1_rescore_{name}", HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rescore = load("rescore")
fetch_sources = load("fetch_sources")


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def ends_with_answer(task: dict, completion: str) -> dict:
    ok = completion.endswith(task["answer"])
    return {"task_id": task["id"], "reward": int(ok), "reason": "correct" if ok else "wrong answer"}


PROMPTS = {
    "toy-00": SimpleNamespace(checker="toy", task_id="t0", task={"id": "t0", "answer": "4"}),
    "toy-01": SimpleNamespace(checker="toy", task_id="t1", task={"id": "t1", "answer": "9"}),
    "slow-00": SimpleNamespace(checker="slow", task_id="s0", task={"id": "s0", "answer": "1"}),
}
FNS = {"toy": ends_with_answer, "slow": None}
WHY = {"slow": "switched off in this test"}


def record(slot: str, completion: str, success: int | None, reason: str | None, label: str = "1k") -> dict:
    return {"slot": slot, "task_id": PROMPTS[slot].task_id, "requested_effort": label, "ran": True,
            "manifest_sha256": MANIFEST_SHA, "completion": completion, "completion_sha256": sha(completion),
            "functional": {"checker": PROMPTS[slot].checker, "success": success, "reason": reason}}


def not_run(slot: str, label: str) -> dict:
    return {"slot": slot, "task_id": PROMPTS[slot].task_id, "requested_effort": label, "ran": False,
            "manifest_sha256": MANIFEST_SHA, "unsupported_reason": "made-up: the context is too small"}


def run(records: list[dict]) -> dict[str, dict]:
    return {o["checker"]: o for o in rescore.rescore(records, MANIFEST_SHA, PROMPTS, FNS, WHY, "toy.jsonl")}


def test_records_with_the_same_verdict_and_reason_are_counted_as_same():
    out = run([record("toy-00", "two and two is 4", 1, "correct"),
               record("toy-01", "I think 8", 0, "wrong answer", label="4k")])["toy"]

    assert (out["ran"], out["checked"], out["same"]) == (2, 2, 2)
    assert (out["stored_correct"], out["recomputed_correct"]) == (1, 1)
    assert out["different"] == [] and out["not_checked"] == [] and out["completion_hash_bad"] == 0
    assert out["reasons"] == {"correct": 1, "wrong answer": 1}
    assert (out["file"], out["manifest"]) == ("toy.jsonl", MANIFEST_SHA[:8])


def test_a_changed_verdict_is_reported_as_different_with_both_results():
    out = run([record("toy-00", "it is 5", 1, "correct", label="16k"),
               record("toy-01", "it is 9", 1, "correct")])["toy"]

    assert (out["checked"], out["same"]) == (2, 1)
    assert (out["stored_correct"], out["recomputed_correct"]) == (2, 1)
    assert out["different"] == [{"slot": "toy-00", "label": "16k", "stored": {"success": 1, "reason": "correct"},
                                 "mine": {"success": 0, "reason": "wrong answer"}}]


def test_the_same_verdict_with_another_reason_is_different():
    out = run([record("toy-00", "it is 5", 0, "no answer found")])["toy"]

    assert out["same"] == 0 and len(out["different"]) == 1
    assert (out["stored_correct"], out["recomputed_correct"]) == (0, 0)


def test_a_completion_that_does_not_match_its_recorded_hash_is_counted():
    edited = {**record("toy-00", "it is 4", 1, "correct"), "completion": "it was 4"}

    out = run([edited, record("toy-01", "it is 9", 1, "correct")])["toy"]

    assert out["completion_hash_bad"] == 1
    assert (out["ran"], out["same"]) == (2, 2)   # the edited text is still scored; the count says it was edited


def test_a_record_with_no_stored_verdict_is_listed_as_not_checked():
    out = run([record("toy-00", "it is 4", None, None)])["toy"]

    assert (out["ran"], out["checked"], out["same"]) == (1, 0, 0)
    assert out["not_checked"] == [{"slot": "toy-00", "label": "1k", "stored": {"success": None, "reason": None},
                                   "mine": {"success": 1, "reason": "correct"}}]


def test_a_checker_that_is_switched_off_is_reported_as_skipped_and_scores_nothing():
    out = run([record("slow-00", "it is 1", 1, "correct")])["slow"]

    assert (out["ran"], out["checked"], out["same"]) == (1, 0, 0)
    assert out["skipped"] == "switched off in this test"


def test_records_with_no_completion_are_not_scored_and_are_counted_as_not_run_by_label():
    records = [record("toy-00", "it is 4", 1, "correct"), not_run("toy-00", "64k"), not_run("toy-01", "64k"),
               not_run("toy-01", "16k")]

    assert run(records)["toy"]["ran"] == 1
    assert rescore.record_counts(records, "toy.jsonl") == {"file": "toy.jsonl", "records": 4, "ran": 1,
                                                          "not_run": {"64k": 2, "16k": 1}}


def test_a_record_written_against_another_manifest_version_stops_the_run():
    other = {**record("toy-00", "it is 4", 1, "correct"), "manifest_sha256": OTHER_SHA}

    with pytest.raises(AssertionError):
        run([other])


# --- fetch_sources ---------------------------------------------------------------------------------------

GOOD = b"made-up source file\n"
LINK = "https://example.invalid/made-up"


def jobs(content: bytes = GOOD) -> dict:
    return {("toy_source", "data/rows.txt"): (hashlib.sha256(content).hexdigest(), LINK)}


def test_a_downloaded_file_whose_sha256_differs_from_the_pin_is_refused(tmp_path, capsys):
    def wrong_bytes(link: str, out: Path) -> None:
        out.write_bytes(b"something else\n")

    bad = fetch_sources.fetch(jobs(), tmp_path, download=wrong_bytes)

    assert bad == 1
    assert capsys.readouterr().out.startswith("BAD toy_source data/rows.txt")


def test_a_file_that_could_not_be_downloaded_is_refused(tmp_path, capsys):
    bad = fetch_sources.fetch(jobs(), tmp_path, download=lambda link, out: None)

    assert bad == 1
    assert capsys.readouterr().out == "BAD toy_source data/rows.txt 0\n"


def test_a_file_already_present_with_the_pinned_sha256_is_not_downloaded_again(tmp_path, capsys):
    (tmp_path / "toy_source" / "data").mkdir(parents=True)
    (tmp_path / "toy_source" / "data" / "rows.txt").write_bytes(GOOD)
    calls = []

    bad = fetch_sources.fetch(jobs(), tmp_path, download=lambda link, out: calls.append(link))

    assert bad == 0 and calls == []
    assert capsys.readouterr().out == f"ok  toy_source data/rows.txt {len(GOOD)}\n"


def test_a_present_file_that_differs_is_downloaded_from_its_link_and_then_accepted(tmp_path):
    (tmp_path / "toy_source" / "data").mkdir(parents=True)
    (tmp_path / "toy_source" / "data" / "rows.txt").write_bytes(b"stale\n")
    calls = []

    def right_bytes(link: str, out: Path) -> None:
        calls.append(link)
        out.write_bytes(GOOD)

    assert fetch_sources.fetch(jobs(), tmp_path, download=right_bytes) == 0
    assert calls == [LINK]


def write_tree(tree: Path, manifest_sha: str, slots: list[dict]) -> Path:
    path = tree / fetch_sources.MANIFEST
    path.parent.mkdir(parents=True)
    sources = {"toy_hub": {"dataset": "made-up/set", "revision": "r1"},
               "code_contests": {"dataset": "made-up/code", "revision": "r2"},
               "api_bank": {"dataset": "made-up api-bank/", "revision": "r3"}}
    path.write_text(json.dumps({"manifest_sha256": manifest_sha, "sources": sources, "slots": slots}),
                    encoding="utf-8")
    return tree


def write_records(folder: Path, rows: list[dict]) -> Path:
    (folder / "stageB").mkdir(parents=True)
    (folder / "stageB" / "effort_stageB.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows),
                                                           encoding="utf-8")
    return folder


SLOTS = [
    {"slot": "general-00", "source": "toy_hub", "file": "data/a.parquet", "file_sha256": "11"},
    {"slot": "code-00", "source": "code_contests", "file": "c.parquet", "file_sha256": "22"},
    {"slot": "tool-00", "source": "api_bank", "file": "lv1/x.jsonl", "file_sha256": "33",
     "doc_files": {"apis/x.py": "44"}},
    {"slot": "general-01", "source": "toy_hub", "file": "data/never_ran.parquet", "file_sha256": "55"},
]


def row(slot: str, category: str, ran: bool = True, manifest_sha: str = MANIFEST_SHA) -> dict:
    return {"slot": slot, "category": category, "ran": ran, "manifest_sha256": manifest_sha}


def test_only_files_of_slots_that_ran_are_listed_with_their_pin_and_link(tmp_path):
    tree = write_tree(tmp_path / "tree", MANIFEST_SHA, SLOTS)
    records = write_records(tmp_path / "records", [
        row("general-00", "general"), row("code-00", "code"), row("tool-00", "tool_agentic"),
        row("general-01", "general", ran=False), row("indic-00", "indic")])

    got = fetch_sources.needed(records, [tree])

    assert got == {
        ("toy_hub", "data/a.parquet"): ("11", "https://huggingface.co/datasets/made-up/set/resolve/r1/data/a.parquet"),
        ("code_contests", "c.parquet"): ("22", "https://huggingface.co/datasets/made-up/code/resolve/r2/data/c.parquet"),
        ("api_bank", "lv1/x.jsonl"): ("33", "https://raw.githubusercontent.com/AlibabaResearch/DAMO-ConvAI/r3/api-bank/lv1/x.jsonl"),
        ("api_bank", "apis/x.py"): ("44", "https://raw.githubusercontent.com/AlibabaResearch/DAMO-ConvAI/r3/api-bank/apis/x.py"),
    }


def test_a_record_whose_manifest_version_has_no_tree_stops_with_a_message(tmp_path):
    tree = write_tree(tmp_path / "tree", MANIFEST_SHA, SLOTS)
    records = write_records(tmp_path / "records", [row("general-00", "general", manifest_sha=OTHER_SHA)])

    with pytest.raises(SystemExit, match="no TREE given for manifest cdcdcdcd"):
        fetch_sources.needed(records, [tree])
