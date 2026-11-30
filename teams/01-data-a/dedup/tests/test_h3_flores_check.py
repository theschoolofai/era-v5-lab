"""Unit tests for h3_flores_check.py, which fails when FLORES+ text is in an H3 input (G9's FLORES-200 fingerprints).

The input parts here hold made-up text, no FLORES+ text. Most tests stand in for decontam_check.py, so they check what
the wrapper does with its answers: the parts it reads, the exit codes, and outputs that hold IDs but no text. The last
test runs G9's real decontam_check.py on the made-up parts, with the FLORES-200 fingerprints, and expects nothing
flagged.

  python3 -B -m pytest dedup/tests/test_h3_flores_check.py
"""
import json
import sys
from pathlib import Path

import pytest

pa = pytest.importorskip("pyarrow")
import pyarrow.parquet as pq  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import h3_flores_check as fc  # noqa: E402

TEXT = ["A made-up line about rivers, hills and the long road between two small towns.",
        "Another made-up line, about a market that opens early on the first day of the week."]


def inputs(root, splits=("train", "heldout"), columns=("pack_id", "doc_id", "text")):
    """An inputs folder laid out as TSAI's cleaned output: <split>/<pack>/part-00000.parquet, two documents each."""
    for s in splits:
        d = root / "out/inp" / s / "en-x"
        d.mkdir(parents=True)
        cols = {"pack_id": ["en-x"] * 2, "doc_id": [f"{s}-1", f"{s}-2"], "text": TEXT}
        pq.write_table(pa.table({c: cols[c] for c in columns}), d / "part-00000.parquet")


def stand_in(flag=(), fail=False):
    """A decontam_check.py stand-in: document <split>-1 of each split in flag is flagged."""
    def run_part(path, fingerprints):
        if fail:
            return None, "decontam_check.py exit 1: ValueError: SHA256SUMS does not match"
        split = Path(path).parts[-3]
        hits = [{"doc_id": f"{split}-1", "flagged": True, "n_items": 1,
                 "hits": [{"item": "flores200:devtest:eng_Latn:7", "grams": 3, "item_grams": 20, "coverage": 0.15,
                           "offset": 4}]}] if split in flag else []
        return {"version": "v2", "set_sha256": "a" * 64, "scope": "PARTIAL: flores200", "docs": 2,
                "flagged": len(hits), "hits": hits}, None
    return run_part


def run(tmp_path, monkeypatch, *args, flag=(), fail=False):
    monkeypatch.setattr(fc, "REPO", tmp_path)
    monkeypatch.setattr(fc, "run_part", stand_in(flag, fail))
    code = fc.main([*args, "--out", "out/fc"])
    report = json.loads((tmp_path / "out/fc/flores_check.json").read_text(encoding="utf-8"))
    lines = (tmp_path / "out/fc/flores_check.jsonl").read_text(encoding="utf-8").splitlines()
    return code, report, [json.loads(x) for x in lines]


def test_clean_inputs_pass(tmp_path, monkeypatch):
    inputs(tmp_path)
    code, report, lines = run(tmp_path, monkeypatch, "--inputs", str(tmp_path / "out/inp"))
    assert code == 0 and report["status"] == "clean" and lines == []
    assert [(p["split"], p["part"], p["docs"], p["flagged"]) for p in report["parts"]] == \
        [("train", "en-x/part-00000.parquet", 2, 0), ("heldout", "en-x/part-00000.parquet", 2, 0)]
    assert all(len(p["sha256"]) == 64 for p in report["parts"]) and report["inputs"] == "out/inp"
    assert report["fingerprints"] == {"version": "v2", "set_sha256": "a" * 64, "scope": "PARTIAL: flores200"}
    assert report["docs"] == 4 and report["flagged"] == {"train": 0, "heldout": 0}


def test_a_flagged_train_document_fails_and_is_listed_without_text(tmp_path, monkeypatch):
    inputs(tmp_path)
    code, report, lines = run(tmp_path, monkeypatch, "--inputs", str(tmp_path / "out/inp"), flag=("train",))
    assert code == 1 and report["status"] == "flagged" and report["flagged"] == {"train": 1, "heldout": 0}
    assert [(x["split"], x["part"], x["doc_id"]) for x in lines] == [("train", "en-x/part-00000.parquet", "train-1")]
    assert lines[0]["hits"][0]["item"] == "flores200:devtest:eng_Latn:7"
    blob = (tmp_path / "out/fc/flores_check.json").read_text() + (tmp_path / "out/fc/flores_check.jsonl").read_text()
    assert "made-up line" not in blob


def test_a_flagged_heldout_document_is_reported_but_does_not_fail(tmp_path, monkeypatch):
    inputs(tmp_path)
    code, report, lines = run(tmp_path, monkeypatch, "--inputs", str(tmp_path / "out/inp"), flag=("heldout",))
    assert code == 0 and report["status"] == "heldout_flagged" and [x["doc_id"] for x in lines] == ["heldout-1"]


def test_the_config_names_the_inputs(tmp_path, monkeypatch):
    inputs(tmp_path, splits=("train",))
    cfg = tmp_path / "h3.json"
    cfg.write_text(json.dumps({"inputs": "out/inp"}), encoding="utf-8")
    code, report, _ = run(tmp_path, monkeypatch, "--config", str(cfg))
    assert code == 0 and [p["split"] for p in report["parts"]] == ["train"]


@pytest.mark.parametrize("case, message", [
    ("no_text", "no doc_id or text column"),
    ("no_folder", "no input folder"),
    ("decontam_fails", "SHA256SUMS does not match"),
])
def test_the_check_exits_2_when_it_cannot_run(tmp_path, monkeypatch, case, message):
    if case == "no_text":
        inputs(tmp_path, columns=("pack_id", "doc_id"))
    elif case == "decontam_fails":
        inputs(tmp_path)
    code, report, lines = run(tmp_path, monkeypatch, "--inputs", str(tmp_path / "out/inp"),
                              fail=case == "decontam_fails")
    assert code == 2 and report["status"] == "error" and lines == []
    assert any(message in e for e in report["errors"])
    assert str(tmp_path) not in json.dumps(report)                 # no local path in the outputs


def test_out_must_be_inside_out(tmp_path, monkeypatch):
    monkeypatch.setattr(fc, "REPO", tmp_path)
    with pytest.raises(SystemExit) as e:
        fc.main(["--inputs", str(tmp_path), "--out", "elsewhere"])
    assert e.value.code == 2


def test_g9s_decontam_check_finds_nothing_in_made_up_text(tmp_path, monkeypatch):
    if not (fc.DECONTAM.is_file() and (fc.FINGERPRINTS / fc.BENCHMARK).is_dir()):
        pytest.skip("G9's decontam_check.py or the FLORES-200 fingerprints are not in this checkout")
    inputs(tmp_path, splits=("train",))
    monkeypatch.setattr(fc, "REPO", tmp_path)
    assert fc.main(["--inputs", str(tmp_path / "out/inp"), "--out", "out/fc"]) == 0
    report = json.loads((tmp_path / "out/fc/flores_check.json").read_text(encoding="utf-8"))
    assert report["status"] == "clean" and report["parts"][0]["docs"] == 2
    assert report["fingerprints"]["scope"] == "PARTIAL: flores200" and len(report["fingerprints"]["set_sha256"]) == 64
