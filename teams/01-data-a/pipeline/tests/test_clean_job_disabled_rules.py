"""The clean job's rule reports do not count a rule the cleaner switches off as a live rule.

  python -m pytest teams/01-data-a/pipeline/tests/test_clean_job_disabled_rules.py -q      (from the repository root)

Cleaner v1.5 (the cleaner clean.json pins) switches six rules off by decision: DISABLED_RULES in spec_v1_5/clean.py,
whose _run skips them. On main 33f1b039 the job's applicable_rules() still lists them for their packs, so each part's
report counts every document of the pack as not_reached by them, rule_counts.csv shows those counts, and
rule_examples.csv gives each one a "never fired" row, which a reader cannot tell from a live rule that never fired.

The tests run the real job functions (process_part, write_aggregate) with the pinned v1.5 cleaner on made-up parts of
the four packs below: one per switched-off group (code, math, Bengali), and en-dclm, which has none of them in scope.
"""
import csv
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import clean_job as job
from conftest import PIPELINE

SETTINGS = json.loads((PIPELINE / "clean.json").read_text(encoding="utf-8"))
CLEAN = PIPELINE.parents[2] / SETTINGS["clean"]
OFF = {"code-python": ["DA-A4-002", "DA-A6-001"], "math-finemath": ["DA-B4-001", "DA-D3-005", "DA-D6-001"],
       "ind-bn-fw2": ["DB-C5-007"], "en-dclm": []}
LANG = {"code-python": "code", "math-finemath": "en", "ind-bn-fw2": "ben_Beng", "en-dclm": "en"}
TEXTS = {"code-python": ["def area(r):\n    return 3.14159 * r * r\n", "print('hello')\n", "x = [i * i for i in range(10)]\n"],
         "math-finemath": ["The area of a circle of radius r is pi r^2.\n", "Let x + 2 = 5. Then x = 3.\n", "A prime has two divisors.\n"],
         "ind-bn-fw2": ["বাংলা একটি ভাষা।\n", "আজ আকাশ পরিষ্কার।\n", "আমি বই পড়ি।\n"],
         "en-dclm": ["Area of a circle.\n", "The river runs to the sea.\n", "Water boils at 100 degrees.\n"]}


@pytest.fixture
def v15(monkeypatch):
    """The job with the pinned cleaner (clean.json), put back as it was afterwards (other tests load spec v1.1)."""
    monkeypatch.setattr(job, "clean", job.clean)
    return job.load_clean(CLEAN, SETTINGS["clean_sha256"])


def clean_part(tmp_path, pack):
    """Write a made-up part of `pack`, clean it with process_part and return its report."""
    rows = [dict(doc_id=f"{pack}-d{i}", text=t, pack_id=pack, lang_label=LANG[pack], url="") for i, t in enumerate(TEXTS[pack])]
    source = tmp_path / "input" / "train" / pack / "part-00000.parquet"
    source.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), source)
    shard = dict(path=f"train/{pack}/part-00000.parquet", pack_id=pack, split="train", rows=len(rows), sha256=job.digest(source))
    return job.process_part(source, shard, tmp_path / "out", 2, audit_samples=5)


def test_the_pinned_cleaner_switches_off_these_rules(v15):
    assert sorted(v15.DISABLED_RULES) == sorted(r for rules in OFF.values() for r in rules)
    for pack, rules in OFF.items():
        assert sorted(r for r in v15.DISABLED_RULES if pack in v15.SCOPE[r]) == rules, pack


@pytest.mark.parametrize("pack", sorted(OFF))
def test_a_part_report_counts_only_the_live_rules_and_names_the_switched_off_ones(v15, tmp_path, pack):
    report = clean_part(tmp_path, pack)
    scoped = [r for r in v15._RULE if pack in v15.SCOPE[r]]
    live = [r for r in scoped if r not in v15.DISABLED_RULES]
    counted_off = {r: report["rule_counts"][r] for r in OFF[pack] if r in report["rule_counts"]}
    assert not counted_off, f"switched-off rules counted as live: {counted_off}"
    assert list(report["rule_counts"]) == live
    assert report.get("disabled_rules", []) == OFF[pack]
    if not OFF[pack]:
        assert "disabled_rules" not in report   # a pack with none in scope has the report it always had
    for rid in live:                            # the live rules are counted as before
        counts = report["rule_counts"][rid]
        assert counts["eligible_by_pack"] == 3 and counts["invocations"] + counts["not_reached"] == 3, rid


def test_the_job_files_name_the_switched_off_rules_and_count_them_nowhere(v15, tmp_path):
    reports = [clean_part(tmp_path, pack) for pack in sorted(OFF)]
    out = tmp_path / "out"
    summary = job.write_aggregate(out, reports, {"sample": "made up"}, len(reports), audit_samples=5)
    off = sorted(v15.DISABLED_RULES)
    with (out / "rule_counts.csv").open(encoding="utf-8") as f:
        counted = {row["rule_id"]: row for row in csv.DictReader(f)}
    shown_off = {r: counted[r]["not_reached"] for r in off if r in counted}
    assert not shown_off, f"rule_counts.csv rows of switched-off rules (not_reached): {shown_off}"
    assert list(counted) == [r for r in v15._RULE if r not in v15.DISABLED_RULES]   # every other rule keeps its row
    with (out / "rule_examples.csv").open(encoding="utf-8") as f:
        examples = {(row["pack_id"], row["rule_id"]) for row in csv.DictReader(f)}
    assert not {(p, r) for p, r in examples if r in off}, "rule_examples.csv rows of switched-off rules"
    assert {p for p, _ in examples} == set(OFF)   # every pack still has its live rules' rows
    assert summary["disabled_rules"] == off
    assert json.loads((out / "job_summary.json").read_text(encoding="utf-8"))["disabled_rules"] == off
