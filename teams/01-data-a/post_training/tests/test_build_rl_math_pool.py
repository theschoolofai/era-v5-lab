"""Tests for build_rl_math_pool.py (no network, no fingerprint set: F2 and tokens are injected)."""
import hashlib, importlib.util, json, sys
from pathlib import Path

import pyarrow.parquet as pq
import pytest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("build_rl_math_pool", HERE.parent / "build_rl_math_pool.py")
B = importlib.util.module_from_spec(spec)
spec.loader.exec_module(B)
MV = B.load_module("math_verifier", B.VERIFIER)


def run(rows, f2=lambda t: False, drop=(), tok=lambda qs: [len(q.split()) for q in qs]):
    return B.build(iter(rows), f2, set(drop), MV, tok)


def test_clean_strips_zero_width_and_ghost_markers_only():
    assert B.clean("﻿Find​ x. [INST]<think></think>### Assistant:") == "Find x."


def test_clean_keeps_zwj_zwnj_and_does_not_apply_nfkc():
    s = "क्‍ष न‌ ﬁ １２"  # ZWJ, ZWNJ, the fi ligature, full-width digits
    assert B.clean(s) == s


def test_clean_applies_nfc():
    assert B.clean("caf\u0065\u0301") == "caf\u00e9"


def test_duplicates_are_dropped_after_case_and_space_folding_first_line_kept():
    kept, c = run([(0, "Find  X.", "1"), (1, "find x.", "2"), (2, "Find y.", "3")])
    assert [r["doc_id"] for r in kept] == ["omr_rl:0", "omr_rl:2"]
    assert c["duplicate"] == 1


def test_f2_hit_is_dropped_and_counted_and_sees_question_and_answer():
    seen = []
    kept, c = run([(0, "Q one", "7"), (1, "Q two", "8")], f2=lambda t: seen.append(t) or "two" in t)
    assert [r["doc_id"] for r in kept] == ["omr_rl:0"] and c["f2"] == 1
    assert seen[0] == "Q one\n\n7"


def test_drop_list_ids_are_removed():
    kept, c = run([(0, "Q a", "1"), (1, "Q b", "2")], drop={"omr_rl:1"})
    assert [r["doc_id"] for r in kept] == ["omr_rl:0"] and c["drop_list"] == 1


def test_a_duplicate_of_an_f2_row_counts_as_duplicate_not_f2():
    kept, c = run([(0, "Bench q", "1"), (1, "bench  q", "1")], f2=lambda t: True)
    assert kept == [] and c["f2"] == 1 and c["duplicate"] == 1


@pytest.mark.parametrize("answer,kind", [("32", "number"), (r"\frac{1}{2}", "number"), (r"\(\dfrac{3}{4}\)", "number"),
                                         ("-0.5", "number"), (r"\sqrt{2}", "symbolic"), ("x^2+1", "symbolic"),
                                         ("B", "guessable"), ("(c)", "guessable"), ("Yes", "guessable"),
                                         ("9" * 201, "too_long")])
def test_answer_type_uses_team10_parser(answer, kind):
    assert B.answer_type(answer, MV) == kind


def test_guessable_and_too_long_rows_are_not_written():
    kept, c = run([(0, "q0", "B"), (1, "q1", "9" * 300), (2, "q2", r"\pi"), (3, "q3", "12")])
    assert [(r["doc_id"], r["answer_type"]) for r in kept] == [("omr_rl:2", "symbolic"), ("omr_rl:3", "number")]
    assert (c["guessable"], c["too_long"], c["kept_symbolic"], c["kept_number"]) == (1, 1, 1, 1)


def test_rows_empty_after_cleaning_are_dropped():
    kept, c = run([(0, "​", "1"), (1, "q", "﻿")])
    assert kept == [] and c["empty_after_clean"] == 2


def test_every_read_row_is_counted_exactly_once():
    rows = [(0, "a", "1"), (1, "A", "1"), (2, "b", "B"), (3, "c", "2"), (4, "​", "1"), (5, "d", "x")]
    kept, c = run(rows, f2=lambda t: t.startswith("c"))
    dropped = c["empty_after_clean"] + c["duplicate"] + c["f2"] + c["drop_list"] + c["guessable"] + c["too_long"]
    assert c["read"] == 6 == dropped + c["kept_number"] + c["kept_symbolic"] == dropped + len(kept)


def test_two_writes_are_byte_identical_and_the_row_names_the_sha(tmp_path):
    kept, c = run([(0, "q0", "1"), (1, "q1", r"\sqrt{3}")])
    src = {**B.SOURCE, "input_sha256": "x"}
    s1 = B.write(kept, c, tmp_path / "a", src, {"f2_set_sha256": "s"})
    s2 = B.write(kept, c, tmp_path / "b", src, {"f2_set_sha256": "s"})
    a, b = (tmp_path / d / "rl_math_pool_v1.parquet" for d in "ab")
    assert a.read_bytes() == b.read_bytes()
    assert s1["parquet_sha256"] == s2["parquet_sha256"] == hashlib.sha256(a.read_bytes()).hexdigest()
    row = json.loads((tmp_path / "a" / "pack_table_row.json").read_text())
    assert all(row[k] not in (None, "") for k in ("hf_repo", "hf_revision", "license", "license_source", "generator",
                                                   "generator_license", "sha256", "language", "script", "lane"))
    assert row["rows"] == 2 and row["rows_number_answers"] == 1 and row["sha256"] == s1["parquet_sha256"]
    t = pq.read_table(a)
    assert t.column_names == ["doc_id", "pack_id", "question", "answer", "answer_type", "q_tokens", "source_line"]
    assert t.column("q_tokens").to_pylist() == [1, 1]


def test_main_refuses_an_input_whose_sha256_is_not_the_pin(tmp_path):
    f = tmp_path / "train.jsonl"
    f.write_text(json.dumps({"question": "q", "expected_answer": "1"}) + "\n")
    with pytest.raises(SystemExit, match="is not the pinned"):
        B.main(["--out", str(tmp_path / "o"), "--jsonl", str(f)])


def test_the_pinned_source_is_the_train_file_only():
    assert B.SOURCE["file"] == "train.jsonl" and "validation" not in json.dumps(B.SOURCE)


# --- the drop list and the F2 set are required (Data A lead's review of #914, TSAI 29 Nov) ---

def test_the_default_drop_list_is_the_committed_file_and_matches_its_pin():
    assert B.DROP_LIST["path"].is_file()
    assert hashlib.sha256(B.DROP_LIST["path"].read_bytes()).hexdigest() == B.DROP_LIST["sha256"]
    ids, sha = B.load_drop_list(B.DROP_LIST["path"])
    assert sha == B.DROP_LIST["sha256"] and len(ids) > 0


def test_a_missing_drop_list_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="the drop list is required"):
        B.load_drop_list(tmp_path / "nope.json")


def test_a_drop_list_that_is_not_the_pinned_file_is_refused(tmp_path):
    f = tmp_path / "drop.json"
    f.write_text(json.dumps({"pools": {"omr_rl": {"by_benchmark": {"math_test": {"doc_ids": ["omr_rl:1"]}}}}}))
    with pytest.raises(SystemExit, match="is not the pinned drop list"):
        B.load_drop_list(f)


def test_a_fingerprint_set_that_is_not_the_agreed_one_is_refused():
    B.check_f2_set(B.F2_SET_SHA256)
    with pytest.raises(SystemExit, match="is not the agreed"):
        B.check_f2_set("0" * 64)


def main_with_stand_ins(tmp_path, monkeypatch, set_sha256, argv_extra=(), lines=None):
    """main() with a pinned-looking input, tokenizer and fingerprint set (no network, no data)."""
    import types
    f = tmp_path / "train.jsonl"
    rows = lines or [{"question": "q", "expected_answer": "1"}]
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    tok = tmp_path / "tok.json"
    tok.write_text("{}")
    monkeypatch.setitem(B.SOURCE, "sha256", hashlib.sha256(f.read_bytes()).hexdigest())
    monkeypatch.setitem(B.TOKENIZER, "sha256", hashlib.sha256(tok.read_bytes()).hexdigest())
    monkeypatch.setitem(sys.modules, "tokenizers", types.SimpleNamespace(
        Tokenizer=types.SimpleNamespace(from_file=lambda p: types.SimpleNamespace(
            encode_batch=lambda qs, **k: [types.SimpleNamespace(ids=q.split()) for q in qs]))))
    real = B.load_module
    fake_fpset = types.SimpleNamespace(Fingerprints=lambda d, b: types.SimpleNamespace(set_sha256=set_sha256,
                                                                                      check=lambda t, n: (False,)))
    monkeypatch.setattr(B, "load_module", lambda name, path: fake_fpset if name == "fpset" else real(name, path))
    return B.main(["--out", str(tmp_path / "o"), "--jsonl", str(f), "--tokenizer", str(tok), *argv_extra])


def test_main_refuses_another_fingerprint_set(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="is not the agreed"):
        main_with_stand_ins(tmp_path, monkeypatch, "f" * 64)


def test_main_refuses_a_drop_list_other_than_the_pinned_one(tmp_path, monkeypatch):
    other = tmp_path / "drop.json"
    other.write_text(json.dumps({"pools": {"omr_rl": {"by_benchmark": {}}}}))
    with pytest.raises(SystemExit, match="is not the pinned drop list"):
        main_with_stand_ins(tmp_path, monkeypatch, B.F2_SET_SHA256, ["--drop-list", str(other)])
    with pytest.raises(SystemExit, match="the drop list is required"):
        main_with_stand_ins(tmp_path, monkeypatch, B.F2_SET_SHA256, ["--drop-list", str(tmp_path / "missing.json")])


def test_main_with_the_defaults_builds_and_records_both_pins(tmp_path, monkeypatch):
    assert main_with_stand_ins(tmp_path, monkeypatch, B.F2_SET_SHA256) == 0
    s = json.loads((tmp_path / "o" / "summary.json").read_text())
    assert s["drop_list_sha256"] == B.DROP_LIST["sha256"] and s["f2_set_sha256"] == B.F2_SET_SHA256


def test_the_audit_projection_is_question_blank_line_answer_with_the_same_doc_ids(tmp_path):
    kept, c = run([(0, "Find x.", "7"), (1, "Find y.", "1/2")])
    s = B.write(kept, c, tmp_path, dict(B.SOURCE), {"f2_set_sha256": B.F2_SET_SHA256})
    t = pq.read_table(tmp_path / "rl_math_pool_v1_text.parquet").to_pylist()
    assert t == [{"doc_id": "omr_rl:0", "text": "Find x.\n\n7"}, {"doc_id": "omr_rl:1", "text": "Find y.\n\n1/2"}]
    assert s["audit_text_parquet_sha256"] == hashlib.sha256((tmp_path / "rl_math_pool_v1_text.parquet").read_bytes()).hexdigest()
    pool = pq.read_table(tmp_path / "rl_math_pool_v1.parquet").column("doc_id").to_pylist()
    assert pool == [r["doc_id"] for r in t]


def test_main_drops_a_doc_id_on_the_committed_list(tmp_path, monkeypatch):
    ids, _ = B.load_drop_list(B.DROP_LIST["path"])
    first = min(int(i.split(":")[1]) for i in ids)  # line 5 of train.jsonl in the committed list
    lines = [{"question": f"Find {n}.", "expected_answer": str(n)} for n in range(first + 2)]
    assert main_with_stand_ins(tmp_path, monkeypatch, B.F2_SET_SHA256, lines=lines) == 0
    kept = pq.read_table(tmp_path / "o" / "rl_math_pool_v1.parquet").column("doc_id").to_pylist()
    assert f"omr_rl:{first}" not in kept and len(kept) == first + 1
    assert json.loads((tmp_path / "o" / "summary.json").read_text())["counts"]["drop_list"] == 1


# --- the v3 drop list (Team 9's set in review, #909; TSAI / Team 9 29 Nov) ---

def test_the_default_v3_drop_list_is_the_committed_file_and_matches_its_pins():
    ids, sha = B.load_v3_drop_list(B.DROP_LIST_V3["path"])
    assert sha == B.DROP_LIST_V3["sha256"] and len(ids) > 0
    d = json.loads(B.DROP_LIST_V3["path"].read_text())
    assert d["fingerprints"]["set_sha256"] == B.DROP_LIST_V3["set_sha256"] and d["flagged"] == len(ids)


def test_a_missing_or_other_v3_drop_list_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="the v3 drop list is required"):
        B.load_v3_drop_list(tmp_path / "nope.json")
    f = tmp_path / "v3.json"
    f.write_text(json.dumps({"fingerprints": {"set_sha256": B.DROP_LIST_V3["set_sha256"]}, "flagged_docs": []}))
    with pytest.raises(SystemExit, match="is not the pinned v3 drop list"):
        B.load_v3_drop_list(f)


def test_v3_ids_are_dropped_and_counted_on_their_own():
    kept, c = B.build(iter([(0, "Q a", "1"), (1, "Q b", "2"), (2, "Q c", "3")]), lambda t: False, {"omr_rl:0"}, MV,
                      lambda qs: [1] * len(qs), drop_v3={"omr_rl:1"})
    assert [r["doc_id"] for r in kept] == ["omr_rl:2"] and (c["drop_list"], c["drop_list_v3"]) == (1, 1)


def test_main_drops_a_doc_id_on_the_v3_list(tmp_path, monkeypatch):
    ids, _ = B.load_v3_drop_list(B.DROP_LIST_V3["path"])
    kaggle, _ = B.load_drop_list(B.DROP_LIST["path"])
    first = min(int(i.split(":")[1]) for i in ids if i not in kaggle)
    lines = [{"question": f"Find {n} apples.", "expected_answer": str(n)} for n in range(first + 1)]
    assert main_with_stand_ins(tmp_path, monkeypatch, B.F2_SET_SHA256, lines=lines) == 0
    kept = pq.read_table(tmp_path / "o" / "rl_math_pool_v1.parquet").column("doc_id").to_pylist()
    assert f"omr_rl:{first}" not in kept
    s = json.loads((tmp_path / "o" / "summary.json").read_text())
    assert s["counts"]["drop_list_v3"] >= 1 and s["drop_list_v3_sha256"] == B.DROP_LIST_V3["sha256"]


def test_a_v3_drop_list_made_with_another_set_is_refused(tmp_path, monkeypatch):
    f = tmp_path / "v3.json"
    f.write_text(json.dumps({"fingerprints": {"set_sha256": "0" * 64}, "flagged_docs": [{"doc_id": "omr_rl:1"}]}))
    monkeypatch.setitem(B.DROP_LIST_V3, "sha256", hashlib.sha256(f.read_bytes()).hexdigest())
    with pytest.raises(SystemExit, match="not v3"):
        B.load_v3_drop_list(f)
