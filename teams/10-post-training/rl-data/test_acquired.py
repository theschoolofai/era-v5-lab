"""acquired.py: an RL builder input must be a file of the acquisition receipt (POST-011)."""
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "sft"))
import acquired  # noqa: E402
import acquisition  # noqa: E402

C = "9" * 40


def make(tmp_path):
    d = tmp_path / "root" / "org" / "ds"
    d.mkdir(parents=True)
    (d / "data.jsonl").write_text('{"q": 1}\n')
    rcpt = tmp_path / "acq.json"
    acquisition.make_for_tree(tmp_path / "root", {"org/ds": C}, rcpt)
    return d / "data.jsonl", rcpt


def test_a_receipted_file_passes_and_names_its_source(tmp_path, monkeypatch):
    f, rcpt = make(tmp_path)
    monkeypatch.setenv("ERA_ACQ_RECEIPT", str(rcpt))
    got = acquired.inputs([f])
    assert got["files"][0]["dataset"] == "org/ds" and got["files"][0]["commit"] == C and got["receipt_sha256"]


def test_a_changed_or_unlisted_file_is_refused(tmp_path, monkeypatch):
    f, rcpt = make(tmp_path)
    monkeypatch.setenv("ERA_ACQ_RECEIPT", str(rcpt))
    f.write_text('{"q": 2}\n')                                          # same length, other bytes
    with pytest.raises(SystemExit, match="not a file of the acquisition receipt"):
        acquired.inputs([f])
    other = tmp_path / "other.jsonl"
    other.write_text("x\n")
    with pytest.raises(SystemExit, match="not a file of the acquisition receipt"):
        acquired.inputs([other])


def test_production_requires_a_receipt_and_a_test_run_says_it_has_none(tmp_path, monkeypatch):
    f, _ = make(tmp_path)
    monkeypatch.delenv("ERA_ACQ_RECEIPT", raising=False)
    assert acquired.inputs([f])["receipt_sha256"] is None
    monkeypatch.setenv("ERA_REQUIRE_ACQ", "1")
    with pytest.raises(SystemExit, match="ERA_ACQ_RECEIPT is not set"):
        acquired.inputs([f])
