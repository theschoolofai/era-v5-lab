"""CPU tests for fixtures_team1.py, on a small made-up sample v0 and stand-in cleaners (no pack files).

    python3 -I -B -m pytest -q -p no:cacheprovider teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/test_fixtures_team1.py
"""
import csv
import importlib.util
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
spec = importlib.util.spec_from_file_location("fixtures_team1", HERE / "fixtures_team1.py")
fx = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fx)
from test_c1_controls import DOCS, GREEK, MAN, RDQ, RSQ, SCHOOL, THETA, ZWJ, sample  # noqa: E402
from test_candidate_rules import shown_as  # noqa: E402

NNBSP, O, C = chr(0x202F), fx.OPEN, fx.CLOSE
WITH_NNBSP = dict(DOCS, **{"en-dclm": DOCS["en-dclm"] + [("a4", "it is 10" + NNBSP + "000 m long")]})
DROP_C1 = '''
import re

C1 = re.compile("[" + chr(0x80) + "-" + chr(0x9F) + "]")


def clean(doc):
    return ("drop", doc["text"]) if C1.search(doc["text"]) else ("keep", doc["text"])
'''


def built(tmp_path, docs=WITH_NNBSP):
    clean_py, root = sample(tmp_path, docs)
    Path(clean_py).write_text(DROP_C1, encoding="utf-8")
    fixtures, sheet = tmp_path / "fixtures.json", tmp_path / "sheet.csv"
    assert fx.main(["build", clean_py, root, str(fixtures), str(sheet)]) == 0
    return clean_py, root, fixtures, sheet


def read_sheet(sheet):
    with open(sheet, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def test_build_writes_the_sheet_and_a_fixtures_file_with_no_text(tmp_path):
    _, _, fixtures, sheet = built(tmp_path)
    raw = fixtures.read_text(encoding="utf-8")
    rows = json.loads(raw)["rows"]
    got = [(r["rule"], r["pack"], r["doc_id"], r["start"] is None) for r in rows]
    assert got == [("C1R", "en-dclm", "a1", False), ("C1R", "en-nemotroncc", "b1", False),
                   ("C1R", "en-nemotroncc", "b1", True), ("C1R", "math-finemath", "c1", False),
                   ("C1R2", "en-dclm", "a1", False), ("C1R2", "en-nemotroncc", "b1", True),
                   ("C1R2", "math-finemath", "c1", False), ("NNBSP", "en-dclm", "a4", False),
                   ("C1R", "math-finemath", "c1", False)]
    assert [r["row"] for r in rows] == [f"R{i:03d}" for i in range(1, 10)]
    for _, text in [t for docs in WITH_NNBSP.values() for t in docs]:
        assert text not in raw
    assert GREEK not in raw and all(r["label"] is None for r in rows)
    s = {r["row"]: r for r in read_sheet(sheet)}
    assert s["R001"]["after"].count(O + RDQ + C) == 1 and "<009D>" + C in s["R001"]["before"]
    assert s["R003"]["change"] == "v1.3 action drop -> keep"
    assert s["R003"]["after"] == s["R006"]["after"] == "a " + O + RDQ + C + " " + GREEK + " b"
    assert s["R005"]["after"].count(O + RSQ + C) == 1 and s["R005"]["change"] == "cp1252, no C1 control"
    assert s["R007"]["after"].count(O + THETA + C) == 1
    assert "10" + O + "<202F>" + C + "000" in s["R008"]["before"] and "10" + O + " " + C + "000" in s["R008"]["after"]
    assert all(r["label"] == "" and r["note"] == "" for r in s.values())


def test_build_stops_on_a_document_that_holds_a_marker(tmp_path):
    docs = dict(WITH_NNBSP, **{"en-dclm": WITH_NNBSP["en-dclm"] + [("a5", O + " " + shown_as(RDQ, "cp1252"))]})
    with pytest.raises(ValueError, match="en-dclm/a5"):
        built(tmp_path, docs)


def test_view_marks_the_change_and_keeps_the_start_of_the_document():
    text = "abcdefghij" * 50
    assert fx.view(text, 100, 101) == text[40:100] + O + "a" + C + text[101:161]
    assert fx.view(text, 5, 6, head=10) == text[:5] + O + "f" + C + text[6:66]
    gap = " " + chr(0x2026) + " "
    assert fx.view(text, 450, 451, head=10) == text[:10] + gap + text[390:450] + O + "a" + C + text[451:]


def test_check_passes_as_built_and_fails_on_a_changed_document(tmp_path, capsys):
    clean_py, root, fixtures, _ = built(tmp_path)
    assert fx.main(["check", clean_py, root, str(fixtures)]) == 0
    assert "FAIL" not in capsys.readouterr().out
    changed = dict(WITH_NNBSP, **{"en-nemotroncc": [("b1", "a " + RDQ + " " + GREEK + " b")]})
    sample(tmp_path, changed)
    Path(clean_py).write_text(DROP_C1, encoding="utf-8")
    assert fx.main(["check", clean_py, root, str(fixtures)]) == 1
    failed = [line for line in capsys.readouterr().out.splitlines() if line.startswith("FAIL")]
    assert [line.split()[1] for line in failed] == ["R002", "R003", "R006"]


def test_labels_are_copied_checked_and_counted(tmp_path):
    _, _, fixtures, sheet = built(tmp_path)
    rows = read_sheet(sheet)
    rows[0]["label"], rows[1]["label"], rows[1]["note"] = "right", " Harm ", "a note stays in the sheet"
    with open(sheet, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fx.COLUMNS)
        w.writeheader()
        w.writerows(rows)
    assert fx.main(["labels", str(fixtures), str(sheet)]) == 0
    raw = fixtures.read_text(encoding="utf-8")
    spec = json.loads(raw)
    assert [r["label"] for r in spec["rows"]][:3] == ["right", "harm", None]
    assert spec["meta"]["labels"] == {"right": 1, "harm": 1, "not read": 7}
    assert "a note" not in raw
    rows[2]["label"] = "maybe"
    with open(sheet, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fx.COLUMNS)
        w.writeheader()
        w.writerows(rows)
    with pytest.raises(ValueError, match="R003"):
        fx.labels(spec, sheet)


def test_build_adds_a_row_for_each_restored_joiner(tmp_path):
    clean_py, root, fixtures, sheet = built(tmp_path)
    row = json.loads(fixtures.read_text(encoding="utf-8"))["rows"][-1]
    assert row["change"] == "cp1252, with a C1 control, ZWJ restored"
    assert row["end"] - row["start"] == 3 and row["out_end"] - row["out_start"] == 1
    assert (row["v13_action"], row["rule_then_v13_action"]) == ("drop", "drop")
    s = read_sheet(sheet)[-1]
    assert (s["row"], s["rule"], s["doc_id"]) == ("R009", "C1R", "c1")
    assert MAN + O + shown_as(ZWJ, "cp1252").replace(chr(0x8D), "<008D>") + C + SCHOOL in s["before"]
    assert MAN + O + "<200D>" + C + SCHOOL in s["after"]
    assert json.loads(fixtures.read_text(encoding="utf-8"))["meta"]["by_rule_and_pack"]["C1R math-finemath ZWJ"] == 1
    assert fx.main(["check", clean_py, root, str(fixtures)]) == 0


def write_sheet_rows(path, rows):
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:   # csv's own CRLF and quoting, as the tool exports
        w = csv.DictWriter(fh, fx.COLUMNS)
        w.writeheader()
        w.writerows(rows)


def test_labels_come_from_partial_sheets_and_other_rows_keep_theirs(tmp_path):
    _, _, fixtures, sheet = built(tmp_path)
    rows = read_sheet(sheet)
    rows[0]["label"], rows[8]["label"] = "right", "unsure"
    first, second = tmp_path / "first.csv", tmp_path / "second.csv"
    write_sheet_rows(first, rows[:4])
    write_sheet_rows(second, rows[4:])
    assert b"\r\n" in first.read_bytes() and first.read_bytes().startswith(b"\xef\xbb\xbf")
    assert fx.main(["labels", str(fixtures), str(first), str(second)]) == 0
    spec = json.loads(fixtures.read_text(encoding="utf-8"))
    assert [r["label"] for r in spec["rows"]] == ["right"] + [None] * 7 + ["unsure"]
    assert spec["meta"]["labels"] == {"right": 1, "not read": 7, "unsure": 1}
    rows[0]["label"] = "harm"
    write_sheet_rows(first, rows[:4])
    assert fx.main(["labels", str(fixtures), str(first)]) == 0
    spec = json.loads(fixtures.read_text(encoding="utf-8"))
    assert [r["label"] for r in spec["rows"]] == ["harm"] + [None] * 7 + ["unsure"]


def test_labels_refuse_a_row_on_two_sheets_or_not_in_the_fixtures_and_copy_nothing(tmp_path):
    _, _, fixtures, sheet = built(tmp_path)
    rows = read_sheet(sheet)
    rows[0]["label"] = "right"
    first, second = tmp_path / "first.csv", tmp_path / "second.csv"
    write_sheet_rows(first, rows[:2])
    write_sheet_rows(second, rows[1:3])
    spec = json.loads(fixtures.read_text(encoding="utf-8"))
    with pytest.raises(ValueError, match="R002: on two sheets"):
        fx.labels(spec, [first, second])
    write_sheet_rows(second, [dict(rows[2], row="R999")])
    with pytest.raises(ValueError, match="R999"):
        fx.labels(spec, [first, second])
    assert all(r["label"] is None for r in spec["rows"])


def test_shown_marks_invisible_characters():
    text = "a" + chr(0xA0) + "b\nc" + chr(0x200D) + chr(0x85) + " d"
    assert fx.shown(text) == "a<00A0>b" + chr(0x23CE) + "c<200D><0085> d"
