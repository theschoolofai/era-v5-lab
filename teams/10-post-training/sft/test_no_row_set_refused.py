"""A set that can give no row is refused, not published empty.

- convert.py refuses sft-code-opencodereasoning-2 from the Hub (--hf-file) without the question lookup (G10_OCR2_QUESTIONS), before
  reading a row: the Hub copy stores every question as '-', so every row would be read and skipped. Joined rows (--input, run_ocr2.py)
  carry their questions and are not affected.
- sft_v1_records.py full ends FAILED when the conversion keeps no row: reconcile refuses an empty PARTS.json, so the set fails where it
  ran, with its skip reasons, instead of exiting 0 and leaving the run without a receipt at the end.
- The OCR-2 lookup's sha256 is part of that set's run identity (another lookup is a new namespace) and of its record; other sets do not change."""
import json
import sys

import pytest

import convert
from test_full_resume import FakeRoute, args, env, ns, rec  # noqa: F401  (env is a fixture)

OCR2 = "sft-code-opencodereasoning-2"


def run_main(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["convert.py", "--set", OCR2, *argv])
    with pytest.raises(SystemExit) as exc:
        convert.main()
    return str(exc.value)


def test_ocr2_from_the_hub_without_the_question_lookup_is_refused_before_reading(monkeypatch, tmp_path):
    monkeypatch.delenv("G10_OCR2_QUESTIONS", raising=False)
    monkeypatch.setattr(convert, "hf_file_rows", lambda *a: pytest.fail("no row may be read"))
    monkeypatch.setattr(convert, "licence_row", lambda s: pytest.fail("refused before anything else"))
    why = run_main(monkeypatch, "--hf-file", "10", "--out", str(tmp_path / "x"), "--no-length-gate")
    assert "G10_OCR2_QUESTIONS" in why and "refused before reading" in why


def test_ocr2_with_the_lookup_or_from_joined_rows_is_not_refused_by_it(monkeypatch, tmp_path):
    stop = RuntimeError("past the check")

    def licence_row(s):
        raise stop

    monkeypatch.setattr(convert, "licence_row", licence_row)
    monkeypatch.setenv("G10_OCR2_QUESTIONS", str(tmp_path / "lookup.jsonl.gz"))
    monkeypatch.setattr(sys, "argv", ["convert.py", "--set", OCR2, "--hf-file", "10", "--out", str(tmp_path / "x"), "--no-length-gate"])
    with pytest.raises(RuntimeError, match="past the check"):
        convert.main()
    monkeypatch.delenv("G10_OCR2_QUESTIONS")
    (tmp_path / "joined.jsonl").write_text("", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["convert.py", "--set", OCR2, "--input", str(tmp_path / "joined.jsonl"), "--out", str(tmp_path / "y"), "--no-length-gate"])
    with pytest.raises(RuntimeError, match="past the check"):
        convert.main()


def test_a_full_run_that_keeps_no_row_fails_and_publishes_nothing(env, monkeypatch, capsys):
    monkeypatch.setenv("FAKE_ROWS", "0")
    assert rec.cmd_full(args(env)) == 1
    [folder] = ns(env)
    status = json.loads((folder / "RUN_STATUS.json").read_text())
    assert status["status"] == "FAILED" and status["complete"] is False and status["reason"].startswith("no rows")
    assert not (folder / "set.PARTS.json").exists() and not (folder.parent / "CURRENT").exists()
    summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert summary["ok"] is False and summary["rows_out"] == 0 and summary["reason"].startswith("no rows")
    assert (env / "rec" / "set.full.record.json").is_file()          # the counts are still recorded
    assert json.loads((env / "out" / ".quota" / "QUOTA.json").read_text())["reserved"] == {}   # its budget is released: nothing is held


def test_a_full_run_with_rows_is_unchanged(env):
    assert rec.cmd_full(args(env)) == 0
    [folder] = ns(env)
    assert json.loads((folder / "RUN_STATUS.json").read_text())["complete"] is True


def test_the_ocr2_lookup_is_part_of_that_sets_identity_only(tmp_path, monkeypatch):
    one, two = tmp_path / "one.gz", tmp_path / "two.gz"
    one.write_bytes(b"lookup one")
    two.write_bytes(b"lookup two")
    ident = lambda s: rec.run_identity(args(tmp_path, set=s), FakeRoute())
    monkeypatch.setenv("G10_OCR2_QUESTIONS", str(one))
    a, other = ident(OCR2), ident("sft-dolly-15k")
    assert a["ocr2_questions_sha256"] == rec.sha256_file(one) and "ocr2_questions_sha256" not in other
    monkeypatch.setenv("G10_OCR2_QUESTIONS", str(two))
    assert ident(OCR2)["ocr2_questions_sha256"] != a["ocr2_questions_sha256"] and ident("sft-dolly-15k") == other
    monkeypatch.delenv("G10_OCR2_QUESTIONS")
    assert ident(OCR2)["ocr2_questions_sha256"] is None


def test_the_record_of_ocr2_names_its_lookup(env, monkeypatch):
    f = env / "ocr2_questions.jsonl.gz"
    f.write_bytes(b"a lookup")
    monkeypatch.setenv("G10_OCR2_QUESTIONS", str(f))
    assert rec.cmd_full(args(env, set=OCR2)) == 0
    record = json.loads((env / "rec" / f"{OCR2}.full.record.json").read_text())
    assert record["ocr2_questions_sha256"] == rec.sha256_file(f)
