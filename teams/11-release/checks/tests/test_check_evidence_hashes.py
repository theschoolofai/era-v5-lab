"""Tests for check_evidence_hashes.py. They need no git and no network: classify() takes the lookups as functions.

Run: python -m pytest teams/11-release/checks/tests -q
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from check_evidence_hashes import cells, classify, find_hashes  # noqa: E402

MAIN = {"aaaa1111", "1234567"}
HEADS = {1097: "bbbb2222cccc", 959: "dddd4444"}
COMMITS = {1097: ["eeee3333", "bbbb2222cccc"], 959: ["ffff5555", "dddd4444"]}
MERGES = {1097: "9999aaaa0000"}


def run(value, prs, digits=False):
    return classify(value, prs,
                    on_main=lambda v: v in MAIN,
                    pr_head=lambda pr: HEADS.get(pr),
                    pr_commits=lambda pr: COMMITS.get(pr, []),
                    pr_merge=lambda pr: MERGES.get(pr),
                    digits=digits)


def test_cells_split_a_table_row():
    assert cells("| a | b `c` |") == [" a ", " b `c` "]


def test_cells_keep_a_plain_line_whole():
    assert cells("merged at `abc1234`") == ["merged at `abc1234`"]


def test_find_hashes_reads_the_pull_request_of_the_same_cell_only():
    text = "| #959 | merged in [#1097](https://github.com/o/r/pull/1097) (`bbbb2222`) |"
    assert list(find_hashes(text)) == [(1, "bbbb2222", [1097], False)]


def test_find_hashes_skips_file_hashes_versions_and_short_codes():
    text = ("sha256 `e6b93a93` and set_sha256 `2826a3b8` and version `38dd3739` "
            "and `abc12` and `abcdef12`")
    assert [value for _, value, _, _ in find_hashes(text)] == ["abcdef12"]


def test_find_hashes_keeps_all_digit_codes_and_marks_them():
    assert list(find_hashes("at `1234567` and `abcdef12`")) == [(1, "1234567", [], True), (1, "abcdef12", [], False)]


def test_find_hashes_gives_the_line_number():
    text = "first line\n\n| row | `aaaa1111` |"
    assert list(find_hashes(text)) == [(3, "aaaa1111", [], False)]


def test_a_commit_on_main_passes():
    assert run("aaaa1111", []) == ("main", "")


def test_the_head_of_an_open_named_pull_request_passes():
    assert run("dddd4444", [959]) == ("pr-head", "#959")


def test_the_head_of_a_merged_pull_request_not_on_main_names_the_merge_commit():
    # A squash merge leaves the old head off main, so the head alone is not enough (TSAI review of #1100).
    result, detail = run("bbbb2222", [1097])
    assert result == "pr-merged"
    assert "`9999aaaa`" in detail


def test_an_old_commit_of_a_merged_pull_request_names_the_merge_commit():
    result, detail = run("eeee3333", [1097])
    assert result == "pr-old"
    assert "`9999aaaa`" in detail


def test_an_old_commit_of_an_open_pull_request_names_the_head():
    result, detail = run("ffff5555", [959])
    assert result == "pr-old"
    assert "`dddd4444`" in detail


def test_the_head_of_a_pull_request_that_the_cell_does_not_name_fails():
    assert run("bbbb2222", [959])[0] == "unknown"


def test_an_all_digit_commit_on_main_passes():
    assert run("1234567", [], digits=True) == ("main", "")


def test_an_all_digit_code_that_is_no_commit_is_skipped_not_an_error():
    assert run("20261130", [], digits=True)[0] == "skipped"


def test_a_hash_with_no_pull_request_and_not_on_main_fails():
    result, detail = run("12ab34cd", [])
    assert result == "unknown"
    assert "names no pull request" in detail


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
    print(f"{len(tests)} tests passed")
