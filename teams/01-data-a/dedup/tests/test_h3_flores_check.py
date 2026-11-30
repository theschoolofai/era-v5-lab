"""Unit tests for h3_flores_check.py, which fails when FLORES+ text is in an H3 input (G9's FLORES-200 fingerprints),
unless the document and every item it matches are on the allow-list of documents TSAI has ruled on.

The input parts here hold made-up text, no FLORES+ text. Most tests stand in for decontam_check.py, so they check what
the wrapper does with its answers: the parts it reads, the allow-list, the exit codes, and outputs that hold IDs but no
text. The last test runs G9's real decontam_check.py on the made-up parts, with the FLORES-200 fingerprints, and
expects nothing flagged.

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


ITEM = "flores200:dev+devtest:devtest:eng_Latn:7"


def stand_in(flag=(), fail=False, items=(ITEM,), n_items=None):
    """A decontam_check.py stand-in: document <split>-1 of each split in flag is flagged, matching items."""
    def run_part(path, fingerprints):
        if fail:
            return None, "decontam_check.py exit 1: ValueError: SHA256SUMS does not match"
        split = Path(path).parts[-3]
        hits = [{"doc_id": f"{split}-1", "flagged": True, "n_items": n_items or len(items),
                 "hits": [{"item": i, "grams": 3, "item_grams": 20, "coverage": 0.15, "offset": 4} for i in items]}
                ] if split in flag else []
        return {"version": "v2", "set_sha256": "a" * 64, "scope": "PARTIAL: flores200", "docs": 2,
                "flagged": len(hits), "hits": hits}, None
    return run_part


def allow_file(tmp_path, rows, header="doc_id,item,part,g9_verdict,decision"):
    path = tmp_path / "allow.csv"
    path.write_text(header + "\n" + "".join(f"{d},{i},train/en-x/part-00000.parquet,translation-source,test\n"
                                            for d, i in rows), encoding="utf-8")
    return str(path)


def run(tmp_path, monkeypatch, *args, flag=(), fail=False, items=(ITEM,), n_items=None):
    monkeypatch.setattr(fc, "REPO", tmp_path)
    monkeypatch.setattr(fc, "run_part", stand_in(flag, fail, items, n_items))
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
    assert lines[0]["hits"][0]["item"] == ITEM and lines[0]["allowed"] is False
    blob = (tmp_path / "out/fc/flores_check.json").read_text() + (tmp_path / "out/fc/flores_check.jsonl").read_text()
    assert "made-up line" not in blob


def test_a_flagged_heldout_document_is_reported_but_does_not_fail(tmp_path, monkeypatch):
    inputs(tmp_path)
    code, report, lines = run(tmp_path, monkeypatch, "--inputs", str(tmp_path / "out/inp"), flag=("heldout",))
    assert code == 0 and report["status"] == "heldout_flagged" and [x["doc_id"] for x in lines] == ["heldout-1"]


def test_a_listed_document_is_allowed_and_still_listed(tmp_path, monkeypatch):
    inputs(tmp_path)
    allow = allow_file(tmp_path, [("train-1", ITEM)])
    code, report, lines = run(tmp_path, monkeypatch, "--inputs", str(tmp_path / "out/inp"), "--allow", allow,
                              flag=("train",))
    assert code == 0 and report["status"] == "allowed"
    assert report["flagged"] == {"train": 1, "heldout": 0} and report["allowed"] == {"train": 1, "heldout": 0}
    assert [(x["doc_id"], x["allowed"]) for x in lines] == [("train-1", True)]
    assert report["allow"]["entries"] == 1 and report["allow"]["unused"] == [] and len(report["allow"]["sha256"]) == 64
    assert report["parts"][0]["allowed"] == 1 and report["allow"]["file"] == "allow.csv"


@pytest.mark.parametrize("rows, items, n_items", [
    ([("train-1", "flores200:dev+devtest:dev:eng_Latn:9")], (ITEM,), None),   # another item of the same document
    ([("train-2", ITEM)], (ITEM,), None),                                       # another document, same item
    ([("train-1", ITEM)], (ITEM, "flores200:dev+devtest:dev:eng_Latn:9"), None),   # one of its two items is not listed
    ([("train-1", ITEM)], (ITEM,), 7),                          # decontam_check.py showed 1 of the document's 7 items
])
def test_only_a_listed_document_and_item_pass(tmp_path, monkeypatch, rows, items, n_items):
    inputs(tmp_path)
    code, report, lines = run(tmp_path, monkeypatch, "--inputs", str(tmp_path / "out/inp"), "--allow",
                              allow_file(tmp_path, rows), flag=("train",), items=items, n_items=n_items)
    assert code == 1 and report["status"] == "flagged" and [x["allowed"] for x in lines] == [False]


def test_unused_entries_are_reported(tmp_path, monkeypatch):
    inputs(tmp_path)
    allow = allow_file(tmp_path, [("gone-1", ITEM)])
    code, report, _ = run(tmp_path, monkeypatch, "--inputs", str(tmp_path / "out/inp"), "--allow", allow)
    assert code == 0 and report["status"] == "clean" and report["allow"]["unused"] == [f"gone-1 {ITEM}"]


def test_no_allow_checks_without_the_list(tmp_path, monkeypatch):
    inputs(tmp_path)
    allow = allow_file(tmp_path, [("train-1", ITEM)])
    code, report, lines = run(tmp_path, monkeypatch, "--inputs", str(tmp_path / "out/inp"), "--allow", allow,
                              "--no-allow", flag=("train",))
    assert code == 1 and report["allow"] is None and [x["allowed"] for x in lines] == [False]


@pytest.mark.parametrize("case", ["columns", "twice", "empty_item"])
def test_a_bad_allow_list_exits_2(tmp_path, monkeypatch, case):
    inputs(tmp_path)
    monkeypatch.setattr(fc, "REPO", tmp_path)
    allow = {"columns": allow_file(tmp_path, [("train-1", ITEM)], header="doc_id,item,part,verdict,decision"),
             "twice": allow_file(tmp_path, [("train-1", ITEM), ("train-1", ITEM)]),
             "empty_item": allow_file(tmp_path, [("train-1", "")])}[case]
    with pytest.raises(SystemExit) as e:
        fc.main(["--inputs", str(tmp_path / "out/inp"), "--allow", allow, "--out", "out/fc"])
    assert e.value.code == 2


def test_the_committed_allow_list_holds_the_three_pages_tsai_ruled_on():
    keys, info = fc.load_allow(fc.ALLOW)
    assert info["entries"] == 3 and {d for d, _ in keys} == {"5e57e2defd59212e", "eeaa4172ab3909a5",
                                                             "f03533d93252235a"}
    assert all(i.startswith("flores200:dev+devtest:") and ":eng_Latn:" in i for _, i in keys)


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
