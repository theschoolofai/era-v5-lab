"""Compare two clean job folders of the same input, one by main's clean_job.py and one by this branch's.

    python -I compare_runs.py <main job folder> <branch job folder>

The checks (exit 1 if any fails):
  - every cleaned part has the same sha256 (the branch changes reports only, never a document);
  - each part report is the same, once the switched-off rules' rule_counts entries (main) and "disabled_rules" (branch) are
    set aside, and "seconds";
  - main's reports count every row of a part as not_reached by each switched-off rule of its pack;
  - rule_counts.csv: main's rows that the branch lacks are exactly the switched-off rules' rows; every other row is the same;
  - rule_examples.csv: main's rows that the branch lacks are exactly rows of switched-off rules; the branch adds none;
  - job_summary.json: the branch names the switched-off rules under disabled_rules; the totals are the same.
IDs and counts only: no document text is read.
"""
import csv
import json
import sys
from pathlib import Path


def rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.reader(f))


def main(old, new):
    checks = {}
    summary_old = json.loads((old / "job_summary.json").read_text(encoding="utf-8"))
    summary_new = json.loads((new / "job_summary.json").read_text(encoding="utf-8"))
    off = summary_new.get("disabled_rules", [])
    checks["job_summary.json names the switched-off rules"] = len(off) == 6 and "disabled_rules" not in summary_old
    keys = ("completed_parts", "expected_parts", "input_rows", "output_rows", "actions", "errors")
    checks["job_summary.json totals are the same"] = all(summary_old[k] == summary_new[k] for k in keys)

    parts_old = {p["part"]: p for p in json.loads((old / "cleaned_manifest.json").read_text(encoding="utf-8"))["parts"]}
    parts_new = {p["part"]: p for p in json.loads((new / "cleaned_manifest.json").read_text(encoding="utf-8"))["parts"]}
    checks["every cleaned part has the same sha256"] = parts_old.keys() == parts_new.keys() and all(
        parts_old[p]["output_sha256"] == parts_new[p]["output_sha256"] for p in parts_old)

    same, not_reached, named = True, True, True
    for part in parts_old:
        a = json.loads((old / "reports" / (part + ".json")).read_text(encoding="utf-8"))
        b = json.loads((new / "reports" / (part + ".json")).read_text(encoding="utf-8"))
        mine = [r for r in a["rule_counts"] if r in off]
        not_reached &= all(a["rule_counts"][r]["not_reached"] == a["input_rows"] and a["rule_counts"][r]["invocations"] == 0
                           for r in mine)
        named &= b.get("disabled_rules", []) == sorted(mine)
        a = dict(a, rule_counts={r: c for r, c in a["rule_counts"].items() if r not in off}, seconds=None)
        b = dict({k: v for k, v in b.items() if k != "disabled_rules"}, seconds=None)
        same &= a == b
        print(f"{part}: switched-off rules in main's report {mine or 'none'}")
    checks["each part report is the same, the switched-off rules aside"] = same
    checks["main counts every row as not_reached by each switched-off rule of the pack"] = not_reached
    checks["each branch report names its pack's switched-off rules"] = named

    a, b = rows(old / "rule_counts.csv"), rows(new / "rule_counts.csv")
    only_old = [r for r in a if r not in b]
    checks["rule_counts.csv: main's extra rows are the switched-off rules' rows"] = sorted(r[0] for r in only_old) == off
    checks["rule_counts.csv: the branch adds no row"] = all(r in a for r in b)
    print("rule_counts.csv rows only in main:", only_old)

    a, b = rows(old / "rule_examples.csv"), rows(new / "rule_examples.csv")
    only_old = [r for r in a if r not in b]
    checks["rule_examples.csv: main's extra rows are rows of switched-off rules"] = bool(only_old) and all(r[1] in off for r in only_old)
    checks["rule_examples.csv: the branch adds no row"] = all(r in a for r in b)
    print("rule_examples.csv rows only in main:", [r[:3] for r in only_old])

    for name, ok in checks.items():
        print(("PASS " if ok else "FAIL ") + name)
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2])))
