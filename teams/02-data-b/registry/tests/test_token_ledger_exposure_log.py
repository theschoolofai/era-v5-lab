"""token_ledger.py --exposure-log reads the ledger that is there, with the budget it was made with, and makes none.

A path with no ledger used to make a new empty one and report 0 processed (exit 0). A ledger made with its campaign allowance (campaign_authority.py
grant, e.g. 8.3T for pretrain) or with stage caps was opened with the 10T total and no stage caps, so ExposureRefused ended the report in a traceback."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1])); sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import token_ledger as tl
from exposure_ledger import ExposureLedger
from test_token_ledger import commit, ev


def report(tmp_path, log):
    store = tmp_path / "s"
    if not store.exists():
        commit(store, "p1", [("a-1", "en-x", "en", 1000, 10, "train")])
    return tl.main(["--store", str(store), "--exposure-log", str(log), "--json-out", str(tmp_path / "o.json")])


def test_a_path_with_no_ledger_is_refused_and_no_ledger_is_made(tmp_path, capsys):
    ExposureLedger(tmp_path / "exposure" / "e.jsonl", cap=10**13).record(**ev("u1"))
    typo = tmp_path / "exposre" / "e.jsonl"
    assert report(tmp_path, typo) == 2
    assert "no exposure ledger" in capsys.readouterr().err
    assert not typo.parent.exists()


def test_a_ledger_made_with_its_campaign_allowance_is_read(tmp_path, capsys):
    ExposureLedger(tmp_path / "e.jsonl", 8_300_000_000_000, None, "axiom-10t-v1").record(**ev("u1"))
    assert report(tmp_path, tmp_path / "e.jsonl") == 0
    assert "Processed learner exposure: 90 of 8,300,000,000,000" in capsys.readouterr().out


def test_a_ledger_made_with_stage_caps_is_read(tmp_path, capsys):
    ExposureLedger(tmp_path / "e.jsonl", 10**13, {"D1": 8_300_000_000_000}).record(**ev("u1"))
    assert report(tmp_path, tmp_path / "e.jsonl") == 0
    assert "Processed learner exposure: 90 of 10,000,000,000,000" in capsys.readouterr().out
