"""Tests for ocr2_questions.py and the opencodereasoning_2 adapter's question rejoin. Fixture rows are hand-written; no real data."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

HERE = Path(__file__).resolve().parent


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


convert = _load("g10_convert_ocr2q", "convert.py")
oq = _load("g10_ocr2_questions_test", "ocr2_questions.py")
SHA = "a" * 40
REVISIONS = {repo: SHA for repo in oq.SOURCES}


def _parquet(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)


@pytest.fixture
def root(tmp_path, monkeypatch):
    """A small local copy of the four source repos, in the same layout as on the Hub."""
    r = tmp_path / "local"
    _parquet(r / "BAAI/TACO/ALL/train-00000-of-00002.parquet", [
        {"question": "Count brackets.", "source": "codechef", "difficulty": "EASY"},
        {"question": "Sum the array.", "source": "aizu", "difficulty": "MEDIUM"}])
    _parquet(r / "BAAI/TACO/ALL/train-00001-of-00002.parquet", [
        {"question": "Shortest path.", "source": "atcoder", "difficulty": "HARD"}])
    _parquet(r / "BAAI/TACO/ALL/test-00000-of-00001.parquet", [
        {"question": "Test question.", "source": "codeforces", "difficulty": "VERY_HARD"}])
    (r / "codeparrot/apps").mkdir(parents=True)
    (r / "codeparrot/apps/train.jsonl").write_text("\n".join(json.dumps(x) for x in [
        {"question": "Apps train 0", "difficulty": "introductory", "url": "https://www.codewars.com/kata/x"},
        {"question": "Apps train 1", "difficulty": "interview", "url": "https://open.kattis.com/problems/y"}]) + "\n")
    (r / "codeparrot/apps/test.jsonl").write_text(json.dumps(
        {"question": "Apps test 0", "difficulty": "competition", "url": "https://atcoder.jp/contests/abc/tasks/1"}) + "\n")
    _parquet(r / "deepmind/code_contests/data/train-00000-of-00001-aaaa.parquet", [
        {"description": "CC desc 0", "source": 2, "difficulty": 7, "cf_rating": 1300},
        {"description": "CC desc 1", "source": 1, "difficulty": 2, "cf_rating": 0},
        {"description": "", "source": 2, "difficulty": 1, "cf_rating": 800}])
    _parquet(r / "deepmind/code_contests/data/valid-00000-of-00001-bbbb.parquet", [
        {"description": "CC valid 0", "source": 5, "difficulty": 3, "cf_rating": 900}])
    _parquet(r / "open-r1/codeforces/data/train-00000-of-00001.parquet", [
        {"description": "Statement.", "input_format": "n", "output_format": "x", "note": "Hint.", "rating": 1500,
         "examples": [{"input": "1", "output": "2"}, {"input": "3", "output": "4"}]},
        {"description": "Bare.", "input_format": None, "output_format": None, "note": None, "rating": 800, "examples": None}])
    monkeypatch.setenv("G10_LOCAL_ROOT", str(r))
    return r


SMALL = {
    "BAAI/TACO": {"train": ("glob:ALL/train-", 3)},
    "codeparrot/apps": {"train": ("train.jsonl", 2)},
    "deepmind/code_contests": {"train": ("glob:data/train-", 3)},
    "open-r1/codeforces": {"train": ("glob:data/train-", 2)},
}
# the same layout with the benchmark splits the fixture also holds on disk
WITH_TEST_SPLITS = {
    "BAAI/TACO": {**SMALL["BAAI/TACO"], "test": ("ALL/test-00000-of-00001.parquet", 1)},
    "codeparrot/apps": {**SMALL["codeparrot/apps"], "test": ("test.jsonl", 1)},
    "deepmind/code_contests": {**SMALL["deepmind/code_contests"], "valid": ("glob:data/valid-", 1)},
    "open-r1/codeforces": SMALL["open-r1/codeforces"],
}
NO_ROWS = lambda: iter([])      # an OCR2 side with no rows: the agreement table exists and every split in it is unused


def _build_measured(out, sources=SMALL):
    """Build `out` measured against OCR2 rows that agree with every source row that has a question and a field to check, so each split
    reaches the floor (a real build measures the pinned OpenCodeReasoning-2 shards instead)."""
    probe = out.with_name(out.name + ".probe")
    oq.build(probe, REVISIONS, sources=sources, convert=convert, ocr2_rows_fn=NO_ROWS)
    rows = []
    for key, (question, platform, difficulties) in oq.Questions.load(probe).entries.items():
        if question is not None and (platform or any(difficulties)):
            dataset, split, index = key.rsplit("|", 2)
            rows.append({"dataset": dataset, "split": split, "index": index, "source": platform, "difficulty": difficulties[0]})
    return oq.build(out, REVISIONS, sources=sources, convert=convert, ocr2_rows_fn=lambda: iter(rows))


@pytest.fixture
def lookup(root, tmp_path):
    out = tmp_path / "q.jsonl.gz"
    _build_measured(out)
    return out


def ocr2_row(dataset, split, index, source, difficulty, **extra):
    return {"dataset": dataset, "split": split, "index": str(index), "source": source, "difficulty": difficulty,
            "question": "-", "r1_generation": "<think>\nreason\n</think>\n\nanswer", **extra}


# ---- the source recipes -----------------------------------------------------------------------------------------------------------------

def test_host_platform():
    assert oq.host_platform("https://www.codewars.com/kata/x") == "codewars"
    assert oq.host_platform("https://open.kattis.com/problems/y") == "kattis"
    assert oq.host_platform("https://atcoder.jp/contests/a") == "atcoder"
    assert oq.host_platform("https://codeforces.com/problemset/problem/1/A") == "codeforces"
    assert oq.host_platform("") == ""


def test_codeforces_question_follows_the_readme_recipe():
    row = {"description": "D", "input_format": "I", "output_format": "O", "note": "N",
           "examples": [{"input": "1", "output": "2"}, {"input": "3", "output": "4"}]}
    assert oq.codeforces_question(row) == "D\n\nInput\n\nI\n\nOutput\n\nO\n\nExamples\n\nInput\n\n1\n\nOutput\n\n2\n\nInput\n\n3\n\nOutput\n\n4\n\nNote\n\nN"
    assert oq.codeforces_question({"description": "D", "input_format": None, "output_format": "", "note": None, "examples": None}) == "D"
    assert oq.codeforces_question({"description": ""}) is None


def test_code_contests_accepts_the_rating_or_the_enum():
    q, platform, accepted = oq.entry_of("code_contests", {"description": "d", "source": 1, "difficulty": 2, "cf_rating": 0})
    assert (q, platform, accepted) == ("d", "codechef", ["0", "2"])
    assert oq.entry_of("code_contests", {"description": "", "source": 2, "difficulty": 1, "cf_rating": 800})[0] is None


# ---- building the lookup ----------------------------------------------------------------------------------------------------------------

def test_build_reads_every_source_split_in_file_order(lookup):
    q = oq.Questions.load(lookup)
    assert q.entries["taco|train|0"][0] == "Count brackets."
    assert q.entries["taco|train|2"][0] == "Shortest path."          # the second file continues the count
    assert q.entries["apps|train|1"][1:] == ("kattis", ["interview"])
    assert q.entries["code_contests|train|0"][1:] == ("codeforces", ["1300", "7"])
    assert not [k for k in q.entries if k.rsplit("|", 1)[0] in oq.EXCLUDED_SPLITS]     # no benchmark question is read into the lookup
    assert q.entries["open-r1/codeforces|train|0"][0].startswith("Statement.\n\nInput\n\nn")
    assert q.meta["counts"]["taco|train"] == 3 and q.meta["revisions"]["BAAI/TACO"] == SHA


def test_build_refuses_a_wrong_row_count(root, tmp_path):
    wrong = {**SMALL, "BAAI/TACO": {"train": ("glob:ALL/train-", 4)}}
    with pytest.raises(SystemExit, match="expected 4"):
        oq.build(tmp_path / "q.gz", REVISIONS, sources=wrong, convert=convert, ocr2_rows_fn=NO_ROWS)


def test_build_refuses_an_unpinned_source(root, tmp_path):
    with pytest.raises(SystemExit, match="no pinned revision"):
        oq.build(tmp_path / "q.gz", {"BAAI/TACO": SHA}, sources=SMALL, convert=convert)
    with pytest.raises(convert.UnpinnedSourceError):
        oq.build(tmp_path / "q.gz", {**REVISIONS, "BAAI/TACO": "main"}, sources=SMALL, convert=convert, ocr2_rows_fn=NO_ROWS)


def test_build_refuses_to_run_without_the_ocr2_pin(root, tmp_path):
    """Without nvidia/OpenCodeReasoning-2 pinned there is no agreement table and so no 99.5% floor: no lookup is written."""
    out = tmp_path / "q.gz"
    with pytest.raises(SystemExit, match="no pinned revision for nvidia/OpenCodeReasoning-2"):
        oq.build(out, REVISIONS, sources=SMALL, convert=convert)
    assert not out.exists()


def test_the_default_sources_read_no_benchmark_split():
    by_repo = {v: k for k, v in oq.REPO.items()}
    read = {f"{by_repo[repo]}|{split}" for repo, splits in oq.SOURCES.items() for split in splits}
    assert read == {"taco|train", "apps|train", "code_contests|train", "open-r1/codeforces|train"}
    assert set(oq.EXCLUDED_SPLITS) == {"taco|test", "apps|test", "code_contests|valid"}


def test_build_refuses_a_source_table_that_names_a_benchmark_split(root, tmp_path):
    with pytest.raises(SystemExit, match="never train"):
        oq.build(tmp_path / "q.gz", REVISIONS, sources=WITH_TEST_SPLITS, convert=convert, ocr2_rows_fn=NO_ROWS)


def test_load_refuses_a_changed_body(lookup, tmp_path):
    import gzip
    with gzip.open(lookup, "rt", encoding="utf-8") as f:
        text = f.read()
    bad = tmp_path / "bad.gz"
    with gzip.open(bad, "wt", encoding="utf-8") as f:
        f.write(text.replace("Count brackets.", "Count something else."))
    with pytest.raises(ValueError, match="does not match the sha256"):
        oq.Questions.load(bad)


def test_the_build_is_deterministic(root, tmp_path):
    a, b = tmp_path / "a.gz", tmp_path / "b.gz"
    _build_measured(a)
    _build_measured(b)
    assert a.read_bytes() == b.read_bytes()


# ---- the per-row checks ----------------------------------------------------------------------------------------------------------------

def test_a_row_with_matching_platform_and_difficulty_gets_its_question(lookup):
    q = oq.Questions.load(lookup)
    assert q.question_for(ocr2_row("taco", "train", 1, "aizu", "MEDIUM")) == "Sum the array."
    assert q.question_for(ocr2_row("apps", "train", 0, "codewars", "introductory")) == "Apps train 0"
    assert q.question_for(ocr2_row("code_contests", "train", 0, "codeforces", "1300")).startswith("CC desc 0")
    assert q.question_for(ocr2_row("code_contests", "train", 1, "codechef", "2")) == "CC desc 1"
    assert q.question_for(ocr2_row("open-r1/codeforces", "train", 1, "codeforces", "800")) == "Bare."


def test_a_row_is_refused_on_each_kind_of_disagreement(lookup):
    q = oq.Questions.load(lookup)
    with pytest.raises(oq.Mismatch, match="platform"):
        q.question_for(ocr2_row("taco", "train", 1, "codechef", "MEDIUM"))
    with pytest.raises(oq.Mismatch, match="difficulty"):
        q.question_for(ocr2_row("taco", "train", 1, "aizu", "EASY"))
    with pytest.raises(oq.Mismatch, match="no source question"):
        q.question_for(ocr2_row("taco", "train", 99, "aizu", "MEDIUM"))
    with pytest.raises(oq.Mismatch, match="split is unused"):         # a split the agreement table does not hold
        q.question_for(ocr2_row("taco", "valid", 0, "aizu", "MEDIUM"))
    with pytest.raises(oq.Mismatch, match="empty"):
        q.question_for(ocr2_row("code_contests", "train", 2, "codeforces", "800"))


def test_the_rejoin_does_not_use_question_id(lookup):
    q = oq.Questions.load(lookup)
    a = q.question_for(ocr2_row("taco", "train", 0, "codechef", "EASY", question_id="0" * 32))
    b = q.question_for(ocr2_row("taco", "train", 0, "codechef", "EASY", question_id="f" * 32))
    assert a == b == "Count brackets."


def test_a_mapping_that_fails_in_bulk_stops_the_run(lookup):
    q = oq.Questions.load(lookup)
    shifted = ocr2_row("taco", "train", 0, "aizu", "MEDIUM")           # the question at index 0 is a codechef EASY one
    for _ in range(oq.GATE_MIN_ROWS - 1):
        with pytest.raises(oq.Mismatch):
            q.question_for(shifted)
    with pytest.raises(oq.MappingError, match="over 0.5%"):
        q.question_for(shifted)


def test_a_single_refused_row_does_not_stop_the_run(lookup):
    q = oq.Questions.load(lookup)
    good, bad = ocr2_row("taco", "train", 0, "codechef", "EASY"), ocr2_row("taco", "train", 0, "aizu", "EASY")
    for i in range(300):
        if i == 150:
            with pytest.raises(oq.Mismatch):
                q.question_for(bad)
        else:
            q.question_for(good)
    assert q.refused["taco|train"] == 1 and q.checked["taco|train"] == 300


def test_two_refused_rows_in_the_first_two_hundred_stop_the_run(lookup):
    q = oq.Questions.load(lookup)
    good, bad = ocr2_row("taco", "train", 0, "codechef", "EASY"), ocr2_row("taco", "train", 0, "aizu", "EASY")
    for i in range(oq.GATE_MIN_ROWS - 2):
        if i == 10:
            with pytest.raises(oq.Mismatch):
                q.question_for(bad)
        else:
            q.question_for(good)
    with pytest.raises(oq.Mismatch):
        q.question_for(bad)
    with pytest.raises(oq.MappingError):                  # the 200th row: 2 refused of 200 is 1%, over the 0.5% a 99.5% floor allows
        q.question_for(bad)


# ---- agreement with OpenCodeReasoning-2, split by split ---------------------------------------------------------------------------------

def _ocr2_rows(good: int, bad: int, dataset="taco", split="train"):
    rows = [{"dataset": dataset, "split": split, "index": "0", "source": "codechef", "difficulty": "EASY"}] * good
    return rows + [{"dataset": dataset, "split": split, "index": "0", "source": "aizu", "difficulty": "EASY"}] * bad


def test_measure_agreement_counts_rows_and_applies_the_floor(lookup):
    entries = oq.Questions.load(lookup).entries
    a = oq.measure_agreement(entries, _ocr2_rows(995, 5))
    assert a["taco|train"] == {"rows": 1000, "agree": 995, "rate": 0.995, "usable": True}
    b = oq.measure_agreement(entries, _ocr2_rows(994, 6))
    assert b["taco|train"]["usable"] is False and b["taco|train"]["rate"] == 0.994


def test_a_row_without_a_source_question_or_a_checkable_field_does_not_agree(lookup):
    entries = dict(oq.Questions.load(lookup).entries)
    entries["taco|train|0"] = (None, "codechef", ["EASY"])          # no question
    entries["taco|train|1"] = ("q", "", [""])                         # nothing to check
    rows = [{"dataset": "taco", "split": "train", "index": str(i), "source": "codechef", "difficulty": "EASY"} for i in (0, 2, 99)]
    rows.insert(1, {"dataset": "taco", "split": "train", "index": "1", "source": "", "difficulty": ""})   # equal to the empty source fields
    # index 0 has no question, 1 has nothing to check, 2 is a different platform and difficulty, 99 does not exist
    assert oq.measure_agreement(entries, rows)["taco|train"] == {"rows": 4, "agree": 0, "rate": 0.0, "usable": False}
    assert oq.measure_agreement({"taco|train|1": ("q", "", [""])}, rows[1:2])["taco|train"]["usable"] is False


def test_build_records_the_agreement_and_an_unusable_split_is_refused(root, tmp_path):
    out = tmp_path / "q.gz"
    rows = _ocr2_rows(10, 0) + _ocr2_rows(0, 10, "apps", "train") + [
        {"dataset": "apps", "split": "train", "index": "0", "source": "codewars", "difficulty": "introductory"}]
    info = oq.build(out, REVISIONS, sources=SMALL, convert=convert, ocr2_rows_fn=lambda: iter(rows))
    assert info["agreement"]["taco|train"]["usable"] is True and info["agreement"]["apps|train"]["usable"] is False
    q = oq.Questions.load(out)
    assert q.meta["agreement"] == info["agreement"] and q.meta["floor"] == 0.995
    assert q.question_for(ocr2_row("taco", "train", 0, "codechef", "EASY")) == "Count brackets."
    with pytest.raises(oq.Mismatch, match="split is unused"):
        q.question_for(ocr2_row("apps", "train", 0, "codewars", "introductory"))      # the row itself would agree, the split is unused


def test_build_measures_agreement_over_every_ocr2_shard_in_parallel(root, tmp_path):
    cols = ["dataset", "split", "index", "source", "difficulty", "question"]
    def shard(path, rows):
        _parquet(root / "nvidia/OpenCodeReasoning-2" / path, [{**r, "question": "-"} for r in rows])
    ok = {"dataset": "taco", "split": "train", "index": "0", "source": "codechef", "difficulty": "EASY"}
    bad = {**ok, "source": "aizu"}
    shard("train/python/train-00000-of-00002.parquet", [ok] * 3 + [bad])
    shard("train/python/train-00001-of-00002.parquet", [ok] * 4)
    shard("train/cpp/train-00000-of-00001.parquet", [ok, {**ok, "dataset": "apps", "source": "codewars", "difficulty": "introductory"}])
    assert all(c in cols for c in oq.OCR2_COLUMNS)
    seen = []
    info = oq.build(tmp_path / "q.gz", {**REVISIONS, oq.OCR2_REPO: SHA}, sources=SMALL, convert=convert, log=seen.append)
    assert info["agreement"]["taco|train"] == {"rows": 9, "agree": 8, "rate": 0.888889, "usable": False}
    assert info["agreement"]["apps|train"]["usable"] is True and seen[-1] == f"{oq.OCR2_REPO}: 3/3 shards"
    assert oq.Questions.load(tmp_path / "q.gz").meta["revisions"][oq.OCR2_REPO] == SHA


def test_a_lookup_without_an_agreement_table_is_refused(tmp_path):
    path = tmp_path / "unmeasured.gz"
    oq.write_lookup(path, {"taco|train|0": ("q", "codechef", ["EASY"])}, REVISIONS, {"taco|train": 1})
    with pytest.raises(ValueError, match="no agreement table"):
        oq.Questions.load(path)
    q = oq.Questions.load(path, unmeasured_ok=True)                   # tests of the per-row checks only
    assert q.usable is None and q.question_for(ocr2_row("taco", "train", 0, "codechef", "EASY")) == "q"


def test_benchmark_split_rows_are_refused_even_from_an_old_lookup_and_never_trip_the_gate(tmp_path):
    """A lookup built before EXCLUDED_SPLITS may still hold the test questions with a usable agreement row: they are still refused."""
    path = tmp_path / "old.gz"
    entries = {"taco|test|0": ("Test question.", "codeforces", ["VERY_HARD"]), "apps|test|0": ("Apps test 0", "atcoder", ["competition"]),
               "code_contests|valid|0": ("CC valid 0", "atcoder", ["3", "900"])}
    agreement = {b: {"rows": 1, "agree": 1, "rate": 1.0, "usable": True} for b in ("taco|test", "apps|test", "code_contests|valid")}
    oq.write_lookup(path, entries, REVISIONS, {b: 1 for b in agreement}, agreement)
    q = oq.Questions.load(path)
    rows = [ocr2_row("taco", "test", 0, "codeforces", "VERY_HARD"), ocr2_row("apps", "test", 0, "atcoder", "competition"),
            ocr2_row("code_contests", "valid", 0, "atcoder", "900")]
    for _ in range(oq.GATE_MIN_ROWS + 5):
        for row in rows:
            with pytest.raises(oq.Excluded, match="eval firewall"):
                q.question_for(row)
    assert q.excluded == {b: oq.GATE_MIN_ROWS + 5 for b in agreement} and q.checked == {} and q.refused == {}


def test_agreement_leaves_benchmark_split_rows_out(lookup):
    entries = oq.Questions.load(lookup).entries
    rows = _ocr2_rows(3, 0) + [{"dataset": "apps", "split": "test", "index": "0", "source": "atcoder", "difficulty": "competition"}]
    assert set(oq.measure_agreement(entries, rows)) == {"taco|train"}


def test_a_row_with_nothing_to_check_is_refused(lookup, tmp_path):
    entries = {"taco|train|0": ("q", "", [""])}
    path = tmp_path / "n.gz"
    oq.write_lookup(path, entries, REVISIONS, {"taco|train": 1})
    with pytest.raises(oq.Mismatch, match="no field to check"):
        oq.Questions.load(path, unmeasured_ok=True).question_for(ocr2_row("taco", "train", 0, "", ""))


# ---- the adapter -----------------------------------------------------------------------------------------------------------------------

def test_without_the_lookup_the_adapter_still_skips_withheld_questions(monkeypatch):
    monkeypatch.delenv("G10_OCR2_QUESTIONS", raising=False)
    with pytest.raises(convert.Skip, match="withheld upstream"):
        convert.opencodereasoning_2(ocr2_row("taco", "train", 0, "codechef", "EASY"))


def test_with_the_lookup_the_adapter_builds_the_pair(lookup, monkeypatch):
    monkeypatch.setenv("G10_OCR2_QUESTIONS", str(lookup))
    monkeypatch.setattr(convert, "_OCR2_LOOKUP", None)
    messages = convert.opencodereasoning_2(ocr2_row("taco", "train", 0, "codechef", "EASY"))
    assert messages == [{"role": "user", "content": "Count brackets."},
                        {"role": "assistant", "think": "reason", "content": "answer"}]


def test_the_adapter_turns_a_refusal_into_a_counted_skip(lookup, monkeypatch):
    monkeypatch.setenv("G10_OCR2_QUESTIONS", str(lookup))
    monkeypatch.setattr(convert, "_OCR2_LOOKUP", None)
    with pytest.raises(convert.Skip, match="question rejoin refused: difficulty differs"):
        convert.opencodereasoning_2(ocr2_row("taco", "train", 0, "codechef", "HARD"))


def test_the_adapter_lets_a_mapping_failure_stop_the_run(lookup, monkeypatch):
    monkeypatch.setenv("G10_OCR2_QUESTIONS", str(lookup))
    monkeypatch.setattr(convert, "_OCR2_LOOKUP", None)
    row = ocr2_row("taco", "train", 0, "aizu", "MEDIUM")
    with pytest.raises(RuntimeError, match="the source revision, split or row order is wrong"):
        for _ in range(oq.GATE_MIN_ROWS + 5):
            try:
                convert.opencodereasoning_2(row)
            except convert.Skip:
                pass


def test_the_adapter_counts_a_benchmark_split_row_as_a_skip(lookup, monkeypatch):
    monkeypatch.setenv("G10_OCR2_QUESTIONS", str(lookup))
    monkeypatch.setattr(convert, "_OCR2_LOOKUP", None)
    with pytest.raises(convert.Skip, match="question rejoin refused: eval firewall"):
        convert.opencodereasoning_2(ocr2_row("taco", "test", 0, "codeforces", "VERY_HARD"))


def test_the_adapter_refuses_a_lookup_built_without_the_ocr2_pin(tmp_path, monkeypatch):
    path = tmp_path / "unmeasured.gz"
    oq.write_lookup(path, {"taco|train|0": ("q", "codechef", ["EASY"])}, REVISIONS, {"taco|train": 1})
    monkeypatch.setenv("G10_OCR2_QUESTIONS", str(path))
    monkeypatch.setattr(convert, "_OCR2_LOOKUP", None)
    with pytest.raises(ValueError, match="no agreement table"):
        convert.opencodereasoning_2(ocr2_row("taco", "train", 0, "codechef", "EASY"))


def test_a_question_that_is_present_is_left_alone(monkeypatch):
    monkeypatch.delenv("G10_OCR2_QUESTIONS", raising=False)
    row = {**ocr2_row("taco", "train", 0, "codechef", "EASY"), "question": "Real question."}
    assert convert.opencodereasoning_2(row)[0]["content"] == "Real question."
