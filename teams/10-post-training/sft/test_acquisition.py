"""acquisition.py: a local copy counts only with a receipt of the pinned commit, its exact file list and hashes (POST-011)."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import acquisition as aq  # noqa: E402

C = "e" * 40


def tree(tmp_path):
    d = tmp_path / "org" / "repo"
    d.mkdir(parents=True)
    (d / "a.jsonl").write_text('{"x": 1}\n')
    return d


def test_make_and_verify_roundtrip_and_a_bad_commit_is_refused(tmp_path, capsys):
    tree(tmp_path)
    rec = aq.make(tmp_path, "org/repo", C, ["a.jsonl"], transform={"scrub": "v1"})
    out = tmp_path / "r.json"
    out.write_text(json.dumps(rec))
    assert aq.main(["verify", "--root", str(tmp_path), "--receipt", str(out)]) == 0
    with pytest.raises(SystemExit, match="40 lowercase hex"):
        aq.make(tmp_path, "org/repo", "main", ["a.jsonl"])
    assert rec["datasets"]["org/repo"]["transform"] == {"scrub": "v1"}          # a transformation is part of the receipt


def test_a_same_length_change_or_a_missing_file_fails_verification(tmp_path):
    d = tree(tmp_path)
    rec = aq.make(tmp_path, "org/repo", C, ["a.jsonl"])
    entry = rec["datasets"]["org/repo"]
    aq._VERIFIED.clear()
    (d / "a.jsonl").write_text('{"x": 2}\n')
    with pytest.raises(SystemExit, match="does not match"):
        aq.verify_file(tmp_path, "org/repo", "a.jsonl", entry)
    (d / "a.jsonl").unlink()
    with pytest.raises(SystemExit, match="never falls back"):
        aq.verify_file(tmp_path, "org/repo", "a.jsonl", entry)


def test_a_malformed_receipt_is_refused(tmp_path):
    p = tmp_path / "r.json"
    p.write_text(json.dumps({"schema": "other", "datasets": {}}))
    with pytest.raises(SystemExit, match="not an era-acquisition/1"):
        aq.load(p)
    p.write_text(json.dumps({"schema": aq.SCHEMA, "datasets": {"d": {"commit": C, "files": {"f": {"size": 1}}}}}))
    with pytest.raises(SystemExit, match="size and a sha256"):
        aq.load(p)
