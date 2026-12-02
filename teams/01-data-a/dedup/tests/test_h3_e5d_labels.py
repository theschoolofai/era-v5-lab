"""Unit tests for h3_e5d_labels.py, which scores E5d's readers' answer files against the key of h3_e5d_sheets.py and
applies E5d's decision rules (frozen 30 Nov).

The key, the answers, the notes and the reader names here are made up; there is no document text. Everything runs
in-process with the repository root pointed at a temporary folder.

  python3 -B -m pytest dedup/tests/test_h3_e5d_labels.py
"""
import csv
import hashlib
import json
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pa = pytest.importorskip("pyarrow")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import h3_e5d_labels as labels  # noqa: E402
import view_e5d_sheets as viewer  # noqa: E402

KEY_COLUMNS = ["item", "source", "band", "bucket", "drawn_for", "expected", "control_source", "text_1_side",
               "coverage_labse", "qualifies_labse", "coverage_bge-m3", "qualifies_bge-m3"]
KEY = [  # a key as h3_e5d_sheets.py writes it, cut to the columns the scores read
    ["sa-en-001", "control", "control", "control", "", "no", "low_both_encoders:aa", "a", "", "", "", ""],
    ["sa-en-002", "control", "control", "control", "", "yes", "read_translation:bb", "b", "", "", "", ""],
    ["sa-en-003", "candidate", "0.60-1.00", "above", "labse", "", "", "a", "0.7", "true", "0.4", "false"],
    ["sa-en-004", "candidate", "0.45-0.60", "above", "labse", "", "", "b", "0.5", "false", "", ""],
    ["sa-en-005", "candidate", "0.30-0.45", "below", "bge-m3", "", "", "a", "", "", "0.35", "false"],
    ["sa-en-006", "candidate", "0.30-0.45", "below", "labse", "", "", "b", "0.33", "false", "", ""],
    ["sa-en-007", "control", "control", "control", "", "no", "read_not_translation:cc", "a", "", "", "", ""],
]
R1 = {"sa-en-001": "no", "sa-en-002": "yes", "sa-en-003": "yes", "sa-en-004": "yes", "sa-en-005": "no",
      "sa-en-006": "unsure", "sa-en-007": "no"}
R2 = {"sa-en-001": "yes", "sa-en-002": "yes", "sa-en-003": "yes", "sa-en-004": "no", "sa-en-005": "no",
      "sa-en-006": "no", "sa-en-007": "no"}
STRATA = [{"pair": "sa-en", "bucket": "above", "band": "0.60-1.00", "available": 1, "drawn": 1},
          {"pair": "sa-en", "bucket": "above", "band": "0.45-0.60", "available": 2, "drawn": 1},
          {"pair": "sa-en", "bucket": "below", "band": "0.30-0.45", "available": 9, "drawn": 2}]
NONE = {"yes": 0, "no": 0, "split": 0, "unsure": 0, "missing": 0}


def sheets_out(tmp_path, monkeypatch, columns=KEY_COLUMNS, rows=KEY, status="complete", tamper=False, strata=STRATA):
    monkeypatch.setattr(labels, "REPO", tmp_path)
    out = tmp_path / "out" / "sh"
    (out / "key").mkdir(parents=True)
    path = out / "key" / "sa-en_key.csv"
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(columns)
        w.writerows(rows)
    digest = "0" * 64 if tamper else hashlib.sha256(path.read_bytes()).hexdigest()
    summary = {"status": status, "config": {"pairs": [["sa", "en"]]}, "readers": 2, "strata": strata,
               "outputs": {"key/sa-en_key.csv": digest}}
    (out / "e5d_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (tmp_path / "out" / "lab").mkdir()
    readers_file(tmp_path)
    return out


def readers_file(tmp_path, rows=(("sa-en_reader1", "yes", "made up: no access to the key"),
                                 ("sa-en_reader2", "yes", "made up: no access to the key")),
                 header=("role", "blind", "basis")):
    """--readers: rule 8 per reader role; both readers blind unless the test says otherwise."""
    with open(tmp_path / "out" / "readers.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def answer_file(tmp_path, reader, answers, name="Jane_Doe", notes=None, bom=False):
    path = tmp_path / "out" / "lab" / f"sa-en-reader{reader}-{name}.csv"
    with open(path, "w", encoding="utf-8-sig" if bom else "utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["item", "translation", "note"])
        w.writerows([i, a, (notes or {}).get(i, "")] for i, a in answers.items())
    return path


def run(tmp_path, *extra):
    labels.main(["--sheets-out", "out/sh", "--labels", "out/lab", "--readers", "out/readers.csv", "--out", "out/sc",
                 *extra])
    return json.loads((tmp_path / "out/sc/e5d_scores.json").read_text(encoding="utf-8"))


def both(tmp_path, monkeypatch, r1=R1, r2=R2, **kw):
    sheets_out(tmp_path, monkeypatch)
    answer_file(tmp_path, 1, r1, **kw)
    answer_file(tmp_path, 2, r2, name="Raj_K")


def cut_key(n_bge):
    """A key with no controls: 11 candidates drawn for LaBSE and n_bge drawn for BGE-M3, both readers' answers, and
    the strata (every band read whole but the lowest, where each item stands for 3 pairs)."""
    lab = [(0.90, "yes", "yes"), (0.85, "yes", "yes"), (0.80, "yes", "yes"), (0.75, "yes", "no"),
           (0.70, "yes", "yes"), (0.65, "yes", "yes"), (0.60, "no", "no"), (0.55, "yes", "yes"),
           (0.40, "yes", "yes"), (0.35, "no", "no"), (0.32, "no", "no")]
    bge = [(0.95 - 0.05 * i, "yes", "yes") for i in range(n_bge)]
    rows, r1, r2 = [], {}, {}
    for k, (enc, (cov, a, b)) in enumerate([("labse", x) for x in lab] + [("bge-m3", x) for x in bge], 1):
        band, bucket = (("0.60-1.00", "above") if cov >= 0.6 else ("0.45-0.60", "above") if cov >= 0.45 else
                        ("0.30-0.45", "below"))
        c, q, i = f"{cov:.2f}", "true" if cov >= 0.6 else "false", f"sa-en-{k:03d}"
        rows.append([i, "candidate", band, bucket, enc, "", "", "a", c if enc == "labse" else "",
                     q if enc == "labse" else "", c if enc == "bge-m3" else "", q if enc == "bge-m3" else ""])
        r1[i], r2[i] = a, b
    strata = [{"pair": "sa-en", "bucket": "above", "band": "0.60-1.00", "available": 7 + n_bge, "drawn": 7 + n_bge},
              {"pair": "sa-en", "bucket": "above", "band": "0.45-0.60", "available": 1, "drawn": 1},
              {"pair": "sa-en", "bucket": "below", "band": "0.30-0.45", "available": 9, "drawn": 3}]
    return rows, r1, r2, strata


def test_consensus_rule():
    a = np.array([0, 1, 0, 2, 0, 3, 2], np.int8)
    b = np.array([0, 1, 1, 0, 3, 3, 2], np.int8)
    names = labels.CONSENSUS
    assert [names[c] for c in labels.consensus([a, b], 7)] == \
        ["yes", "no", "split", "unsure", "missing", "missing", "unsure"]
    assert [names[c] for c in labels.consensus([a], 7)] == ["yes", "no", "yes", "unsure", "yes", "missing", "unsure"]
    assert [names[c] for c in labels.consensus([], 2)] == ["missing", "missing"]


def test_agreement_and_kappa_by_hand():
    a = np.array([0, 0, 1, 1, 2, 3], np.int8)
    b = np.array([0, 1, 1, 1, 1, 0], np.int8)
    g = labels.agreement(a, b)                                    # 5 answered by both, 3 agree; pe = (2+8+0)/25
    assert (g["items_both_answered"], g["agree"], g["agreement"], g["kappa"]) == (5, 3, 0.6, 0.3333)
    assert (g["yes_or_no_both"], g["yes_or_no_agree"]) == (4, 3)
    same = labels.agreement(np.array([1, 1], np.int8), np.array([1, 1], np.int8))
    assert same["agreement"] == 1.0 and same["kappa"] is None   # one category only: kappa is undefined
    assert labels.agreement(np.array([3], np.int8), np.array([0], np.int8))["agreement"] is None


def test_two_readers_consensus_agreement_and_controls(tmp_path, monkeypatch):
    both(tmp_path, monkeypatch)
    rep = run(tmp_path)
    p = rep["pairs"]["sa-en"]
    assert rep["status"] == "complete" and rep["missing"] == []
    assert p["readers_in"] == ["sa-en_reader1", "sa-en_reader2"]
    assert p["consensus_candidates"] == {"yes": 1, "no": 1, "split": 1, "unsure": 1, "missing": 0}
    assert p["consensus_controls"] == {"yes": 1, "no": 1, "split": 1, "unsure": 0, "missing": 0}
    assert p["split_items"] == ["sa-en-001", "sa-en-004"] and p["unsure_items"] == ["sa-en-006"]
    g = p["agreement"]["all_items"]                               # pe = (3*3 + 3*4 + 1*0) / 49, kappa 0.25
    assert (g["agree"], g["items_both_answered"], g["agreement"], g["kappa"]) == (4, 7, round(4 / 7, 4), 0.25)
    assert g["table"]["yes"] == {"yes": 2, "no": 1, "unsure": 0}
    assert g["table"]["unsure"] == {"yes": 0, "no": 1, "unsure": 0}
    yn = p["agreement"]["all_items_yes_or_no"]                    # sa-en-006 left out; pe = (3*3 + 3*3) / 36
    assert (yn["items_both_answered"], yn["agree"], yn["agreement"], yn["kappa"]) == (6, 4, 0.6667, 0.3333)
    cg = p["agreement"]["candidates"]                             # pe = (2*1 + 1*3 + 1*0) / 16
    assert (cg["items_both_answered"], cg["agree"], cg["kappa"]) == (4, 2, 0.2727)
    assert p["agreement"]["decides"] == "candidates"
    c1, c2 = p["controls_by_reader"]["sa-en_reader1"], p["controls_by_reader"]["sa-en_reader2"]
    assert c1["low_both_encoders"] == {"n": 1, "expected_yes": 0, "expected_no": 1, "right": 1, "wrong": 0,
                                       "unsure": 0, "blank": 0}
    assert c2["low_both_encoders"]["wrong"] == 1 and c2["read_translation"]["right"] == 1
    assert c2["read_not_translation"]["right"] == 1
    assert p["to_check"] == {"items": ["sa-en-001"],
                             "by_reader": {"sa-en_reader1": [], "sa-en_reader2": ["sa-en-001"]}}


@pytest.mark.parametrize("r1, r2, verdicts, contested, reason", [
    ({}, {}, ("pass", "pass", "pass"), [], None),             # reader 2's unread "yes" alone is within 1 wrong
    ({}, {"sa-en-007": "yes"}, ("pass", "pending", "pending"), [], "reader check pending"),
    ({"sa-en-007": "yes"}, {"sa-en-007": "yes", "sa-en-001": "no"}, ("pass", "pass", "pass"), ["sa-en-007"], None),
    ({}, {"sa-en-002": "no"}, ("pass", "fail", "fail"), [], "reader check failed (sa-en_reader2)"),
])
def test_reader_check(tmp_path, monkeypatch, r1, r2, verdicts, contested, reason):
    both(tmp_path, monkeypatch, r1={**R1, **r1}, r2={**R2, **r2})
    p = run(tmp_path)["pairs"]["sa-en"]
    ch = p["reader_check"]
    got = (ch["readers"]["sa-en_reader1"]["verdict"], ch["readers"]["sa-en_reader2"]["verdict"], ch["verdict"])
    assert got == verdicts and ch["contested"] == contested
    assert (ch["known_controls"], ch["known_translations"], ch["max_wrong"]) == (2, 1, 1)
    said = [x for x in p["outcome"]["reasons"] if x.startswith("reader check")]
    assert said == [] if reason is None else said[0].startswith(reason)


SWEEPS = {"labse": {"cut": 0.65, "at_cut": {"at_or_above": {"yes": 5}}, "drawn": 8, "consensus": {"yes": 6}}}


@pytest.mark.parametrize("all_items, candidates, reason", [
    (0.9, -0.05, "kappa on the candidates -0.05 below 0.6"),     # sa-en's case: all items pass, candidates do not
    (0.3, 0.7, None),                                            # the candidates decide
    (0.9, None, "kappa on the candidates undefined"),            # every candidate given one answer by both readers
])
def test_the_kappa_on_the_candidates_decides(all_items, candidates, reason):
    agree = {"all_items": {"kappa": all_items}, "all_items_yes_or_no": {"kappa": all_items},
             "candidates": {"kappa": candidates}}
    o = labels.decide("sa-en", {"verdict": "pass", "readers": {}}, agree, SWEEPS, set())
    assert o["reasons"] == ([] if reason is None else [reason]) and o["cut"] == 0.65
    removal = "proposed for removal at the cut, after the harm check is rerun at that cut and TSAI rules"
    assert o["decision"] == ("report-only" if reason else removal)


def test_strata_and_encoders_drawn_for(tmp_path, monkeypatch):
    both(tmp_path, monkeypatch)
    p = run(tmp_path)["pairs"]["sa-en"]
    st = {(x["bucket"], x["band"]): x for x in p["strata"]}
    assert [(x["bucket"], x["band"]) for x in p["strata"]] == \
        [("above", "0.60-1.00"), ("above", "0.45-0.60"), ("below", "0.30-0.45")]
    below = st[("below", "0.30-0.45")]
    assert (below["items"], below["drawn"], below["available"]) == (2, 2, 9)
    assert below["consensus"] == {"yes": 0, "no": 1, "split": 0, "unsure": 1, "missing": 0}
    assert p["by_encoder_drawn_for"]["labse"] == {"yes": 1, "no": 0, "split": 1, "unsure": 1, "missing": 0}
    assert p["by_encoder_drawn_for"]["bge-m3"] == {"yes": 0, "no": 1, "split": 0, "unsure": 0, "missing": 0}


def test_sweep_per_encoder_on_the_candidates_drawn_for_it(tmp_path, monkeypatch):
    both(tmp_path, monkeypatch)
    p = run(tmp_path)["pairs"]["sa-en"]
    lab, bge = p["sweep"]["labse"], p["sweep"]["bge-m3"]
    assert (lab["drawn"], bge["drawn"]) == (3, 1)                # sa-en-003's BGE-M3 score is not in BGE-M3's sweep
    cuts = {c["cut"]: c for c in lab["cuts"]}
    assert list(cuts) == [0.33, 0.5, 0.7]
    assert cuts[0.33]["at_or_above"] == {"yes": 1, "no": 0, "split": 1, "unsure": 1, "missing": 0}
    assert cuts[0.5]["at_or_above"]["unsure"] == 0 and cuts[0.5]["below"]["unsure"] == 1
    assert cuts[0.7]["at_or_above"] == {**NONE, "yes": 1} and cuts[0.7]["precision"] == 1.0
    assert [c["estimated_e5c_pairs_at_or_above"] for c in lab["cuts"]] == [7.5, 3.0, 1.0]   # weights 4.5, 2, 1
    assert lab["cut"] is None and lab["at_cut"] is None and lab["highest_no"] is None
    assert [c["cut"] for c in bge["cuts"]] == [0.35] and bge["cuts"][0]["precision"] == 0.0
    assert bge["highest_no"] == {"coverage": 0.35, "item": "sa-en-005"} and bge["cut"] is None
    assert p["qualifying"]["labse"] == {"consensus": {**NONE, "yes": 1}, "not_translations": []}


def test_sweep_puts_a_pair_with_no_coverage_below_every_cut():
    s = labels.sweep(np.array([0.7, np.nan, 0.4]), np.array([0, 0, 1], np.int8), np.ones(3), pa.array(["a", "b", "c"]))
    assert [c["cut"] for c in s["cuts"]] == [0.4, 0.7]
    assert s["cuts"][0]["at_or_above"] == {**NONE, "yes": 1, "no": 1} and s["cuts"][0]["below"] == {**NONE, "yes": 1}
    assert s["highest_no"] == {"coverage": 0.4, "item": "c"}


@pytest.mark.parametrize("n_bge, encoder, cut", [(5, "labse", 0.65), (6, "bge-m3", 0.7)])
def test_the_cut_and_the_encoder(tmp_path, monkeypatch, n_bge, encoder, cut):
    rows, r1, r2, strata = cut_key(n_bge)
    sheets_out(tmp_path, monkeypatch, rows=rows, strata=strata)
    answer_file(tmp_path, 1, r1)
    answer_file(tmp_path, 2, r2, name="Raj_K")
    p = run(tmp_path)["pairs"]["sa-en"]
    lab, bge = p["sweep"]["labse"], p["sweep"]["bge-m3"]
    assert lab["cut"] == 0.65                                    # 0.60 is a "no"; the split at 0.75 does not block
    assert lab["at_cut"]["at_or_above"] == {**NONE, "yes": 5, "split": 1}
    assert lab["at_cut"]["below"] == {**NONE, "yes": 2, "no": 3}
    assert lab["at_cut"]["estimated_e5c_pairs_at_or_above"] == 6.0
    assert lab["cuts"][0]["estimated_e5c_pairs_at_or_above"] == 17.0                    # 8 read whole, 3 x 3 below
    assert lab["highest_no"] == {"coverage": 0.6, "item": "sa-en-007"}
    assert bge["at_cut"]["at_or_above"]["yes"] == n_bge          # a tie at 5 keeps LaBSE; 6 picks BGE-M3
    assert p["reader_check"]["verdict"] == "not applicable" and p["agreement"]["candidates"]["kappa"] >= 0.6
    o = p["outcome"]
    assert (o["encoder"], o["cut"], o["reasons"]) == (encoder, cut, [])
    assert o["decision"].startswith("proposed for removal at the cut")
    assert p["qualifying"]["labse"]["not_translations"] == ["sa-en-007"]


def test_the_outcome_gives_every_reason(tmp_path, monkeypatch):
    both(tmp_path, monkeypatch)
    o = run(tmp_path)["pairs"]["sa-en"]["outcome"]
    assert (o["decision"], o["encoder"], o["cut"]) == ("report-only", "labse", None)
    assert o["reasons"] == ["kappa on the candidates 0.2727 below 0.6",
                            "too few translations to set a cut: no cut has 5 agreed translations and no agreed 'no' at "
                            "or above it (agreed translations drawn for labse 1, bge-m3 0)"]


def test_a_pair_with_removal_on_keeps_it_and_its_qualifying_no_is_listed(tmp_path, monkeypatch, capsys):
    both(tmp_path, monkeypatch, r1={**R1, "sa-en-003": "no"}, r2={**R2, "sa-en-003": "no"})
    p = run(tmp_path, "--removal-on", "sa-en")["pairs"]["sa-en"]
    assert p["qualifying"]["labse"]["not_translations"] == ["sa-en-003"]
    assert p["outcome"]["decision"] == "removal stays on, as TSAI ruled; E5d reports"
    assert "qualify at E5c's settings (labse) but not translations: sa-en-003" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="not a language pair of these sheets"):
        run(tmp_path, "--removal-on", "hi-en")


def test_items_file_has_answers_and_no_names_or_notes(tmp_path, monkeypatch, capsys):
    both(tmp_path, monkeypatch, notes={"sa-en-003": "same story as the other text"})
    run(tmp_path)
    shown = capsys.readouterr().out
    with open(tmp_path / "out/sc/e5d_items.csv", encoding="utf-8", newline="") as f:
        rows = {r["item"]: r for r in csv.DictReader(f)}
    r = rows["sa-en-001"]
    assert (r["reader1"], r["reader2"], r["consensus"], r["to_check"]) == ("no", "yes", "split", "true")
    assert (r["control_kind"], r["expected"], rows["sa-en-003"]["coverage_labse"]) == ("low_both_encoders", "no", "0.7")
    assert rows["sa-en-003"]["qualifies_labse"] == "true" and rows["sa-en-005"]["coverage_labse"] == ""
    blob = shown + (tmp_path / "out/sc/e5d_scores.json").read_text(encoding="utf-8") + \
        (tmp_path / "out/sc/e5d_items.csv").read_text(encoding="utf-8")
    assert "Jane" not in blob and "Raj" not in blob and "same story" not in blob
    with open(tmp_path / "out/sc/e5d_notes.csv", encoding="utf-8", newline="") as f:
        assert list(csv.DictReader(f)) == [{"item": "sa-en-003", "reader": "sa-en_reader1",
                                            "note": "same story as the other text"}]


def test_the_viewers_answer_files_are_read(tmp_path, monkeypatch):
    sheets_out(tmp_path, monkeypatch)
    lab = tmp_path / "out" / "lab"
    for k, answers, name in ((1, R1, "Jane_Doe"), (2, R2, "Raj_K")):   # one answer file per reader, by the viewer
        sheet = {"items": [{"item": i, "text_1": "", "text_2": ""} for i in answers],
                 "answers": {i: {"translation": "", "note": ""} for i in answers},
                 "out": viewer.labels_path(lab, "sa-en", k, name)}
        viewer.save(sheet, {i: {"translation": a, "note": "a, b\nc" if i == "sa-en-002" else ""}
                            for i, a in answers.items()})
    rep = run(tmp_path)
    assert rep["status"] == "complete"
    assert rep["pairs"]["sa-en"]["consensus_candidates"] == {"yes": 1, "no": 1, "split": 1, "unsure": 1, "missing": 0}


def test_a_sheet_is_not_read_until_every_reader_is_in(tmp_path, monkeypatch):
    sheets_out(tmp_path, monkeypatch)
    (tmp_path / "out/lab/sa-en-reader2-Raj_K.csv").write_text("item,answer\nsa-en-001,yes\n", encoding="utf-8")
    rep = run(tmp_path)                                           # reader 2's file would be refused if it were read
    p = rep["pairs"]["sa-en"]
    assert rep["status"] == "partial" and rep["missing"] == ["sa-en_reader1: no answer file"]
    assert p["readers_in"] == ["sa-en_reader2"] and p["outcome"]["decision"] == "waiting for readers: answers not read"
    assert "consensus_candidates" not in p and rep["inputs"]["answers_sha256"] == {}
    with open(tmp_path / "out/sc/e5d_items.csv", encoding="utf-8", newline="") as f:
        assert list(csv.reader(f)) == [["item", "pair"]]


def test_blank_and_absent_items_count_as_unanswered(tmp_path, monkeypatch):
    r1 = {**R1, "sa-en-006": ""}
    del r1["sa-en-007"]
    both(tmp_path, monkeypatch, r1=r1)
    rep = run(tmp_path)
    p = rep["pairs"]["sa-en"]
    assert p["answers"]["sa-en_reader1"] == {"yes": 3, "no": 2, "unsure": 0, "blank": 2, "rows_absent": 1}
    assert p["missing_items"] == ["sa-en-006", "sa-en-007"]
    assert rep["status"] == "partial" and rep["missing"] == ["sa-en_reader1: 2 items unanswered"]


def test_answers_are_trimmed_and_lowercased_and_a_bom_is_read(tmp_path, monkeypatch):
    both(tmp_path, monkeypatch, r1={i: f" {a.upper()} " for i, a in R1.items()}, bom=True)
    p = run(tmp_path)["pairs"]["sa-en"]
    assert p["consensus_candidates"] == {"yes": 1, "no": 1, "split": 1, "unsure": 1, "missing": 0}


def test_other_files_are_ignored_and_counted(tmp_path, monkeypatch):
    both(tmp_path, monkeypatch)
    lab = tmp_path / "out" / "lab"
    for name in ("readme.csv", "sa-en-reader1-Jane_Doe (1).csv", "sa-en-reader3-Someone.csv", "hi-en-reader1-X.csv"):
        (lab / name).write_text("item,translation,note\n", encoding="utf-8")
    rep = run(tmp_path)
    assert rep["answer_files_ignored"] == 4 and rep["status"] == "complete"


def test_a_key_without_buckets_is_scored_by_band(tmp_path, monkeypatch):
    sheets_out(tmp_path, monkeypatch, columns=[c for c in KEY_COLUMNS if c != "bucket"],
               rows=[r[:3] + r[4:] for r in KEY])
    answer_file(tmp_path, 1, R1)
    answer_file(tmp_path, 2, R2, name="Raj_K")
    p = run(tmp_path)["pairs"]["sa-en"]
    assert [(x["bucket"], x["band"], x["available"]) for x in p["strata"]] == \
        [("", "0.60-1.00", None), ("", "0.45-0.60", None), ("", "0.30-0.45", None)]
    assert p["sweep"]["labse"]["cuts"][0]["estimated_e5c_pairs_at_or_above"] is None   # no band counts to weight by


@pytest.mark.parametrize("case, message", [
    ("columns", "columns"),
    ("unknown", "not on the key"),
    ("twice", "every item must appear once"),
    ("answer", "not yes, no, unsure or empty"),
    ("two_files", "two answer files for sa-en_reader1"),
])
def test_bad_answer_files_are_refused_without_naming_the_reader(tmp_path, monkeypatch, case, message):
    sheets_out(tmp_path, monkeypatch)
    answer_file(tmp_path, 2, R2, name="Raj_K")
    lab = tmp_path / "out" / "lab"
    good = "item,translation,note\n" + "".join(f"{i},{a},\n" for i, a in R1.items())
    body = {"columns": "item,answer,note\nsa-en-001,yes,\n", "unknown": good + "sa-hi-001,yes,\n",
            "twice": good + "sa-en-001,no,\n", "answer": good.replace("sa-en-003,yes", "sa-en-003,maybe"),
            "two_files": good}[case]
    (lab / "sa-en-reader1-Jane_Doe.csv").write_text(body, encoding="utf-8")
    if case == "two_files":
        (lab / "sa-en-reader1-Jane_Doe_2.csv").write_text(good, encoding="utf-8")
    with pytest.raises(SystemExit, match=message) as e:
        run(tmp_path)
    assert "Jane" not in str(e.value) and "Raj" not in str(e.value)


def test_a_key_changed_since_the_sheets_were_made_is_refused(tmp_path, monkeypatch):
    sheets_out(tmp_path, monkeypatch, tamper=True)
    with pytest.raises(SystemExit, match="that e5d_summary.json recorded"):
        run(tmp_path)


def test_an_unfinished_sheets_run_is_refused(tmp_path, monkeypatch):
    sheets_out(tmp_path, monkeypatch, status="running")
    with pytest.raises(SystemExit, match="did not finish"):
        run(tmp_path)


def test_out_must_be_inside_out(tmp_path, monkeypatch):
    sheets_out(tmp_path, monkeypatch)
    with pytest.raises(SystemExit, match="inside out/"):
        labels.main(["--sheets-out", "out/sh", "--labels", "out/lab", "--readers", "out/readers.csv",
                     "--out", "elsewhere"])


NOT_BLIND = (("sa-en_reader1", "yes", "made up: no access to the key"),
             ("sa-en_reader2", "no", "made up: could get to the key"))


def test_a_reader_who_was_not_blind_is_left_out_of_the_kappa(tmp_path, monkeypatch, capsys):
    both(tmp_path, monkeypatch)
    all_blind = run(tmp_path)["pairs"]["sa-en"]
    assert all_blind["agreement"]["candidates"]["kappa"] is not None and all_blind["not_blind"]["readers"] == []
    log = capsys.readouterr().out
    assert "readers in: sa-en_reader1 (blind), sa-en_reader2 (blind)" in log and "not blind (rule 8)" not in log
    readers_file(tmp_path, NOT_BLIND)
    capsys.readouterr()
    rep = run(tmp_path)
    p = rep["pairs"]["sa-en"]
    assert p["blind"]["sa-en_reader2"] == {"blind": False, "basis": "made up: could get to the key"}
    assert p["not_blind"] == {"readers": ["sa-en_reader2"], "in_kappa": False, "left_out_of_kappa": ["sa-en_reader2"]}
    assert p["agreement"] is None                                 # one blind reader: no kappa
    assert "kappa on the candidates undefined: fewer than two blind readers (sa-en_reader2 not blind, left out " \
           "under rule 8)" in p["outcome"]["reasons"]
    assert p["consensus_candidates"] == all_blind["consensus_candidates"]   # rule 8 changes only the kappa
    assert p["reader_check"] == all_blind["reader_check"]
    assert rep["rules"]["count_non_blind"] is False and len(rep["inputs"]["readers_sha256"]) == 64
    log = capsys.readouterr().out
    assert "readers in: sa-en_reader1 (blind), sa-en_reader2 (not blind)" in log
    assert "not blind (rule 8): sa-en_reader2: left out of the kappa" in log


def test_count_non_blind_counts_them_and_says_so(tmp_path, monkeypatch, capsys):
    both(tmp_path, monkeypatch)
    all_blind = run(tmp_path)["pairs"]["sa-en"]
    readers_file(tmp_path, NOT_BLIND)
    capsys.readouterr()
    rep = run(tmp_path, "--count-non-blind")
    p = rep["pairs"]["sa-en"]
    assert p["agreement"] == all_blind["agreement"] and p["outcome"] == all_blind["outcome"]
    assert p["not_blind"] == {"readers": ["sa-en_reader2"], "in_kappa": True, "left_out_of_kappa": []}
    assert rep["rules"]["count_non_blind"] is True
    log = capsys.readouterr().out
    assert "readers in: sa-en_reader1 (blind), sa-en_reader2 (not blind)" in log
    assert "not blind (rule 8): sa-en_reader2: counted in the kappa (--count-non-blind)" in log


@pytest.mark.parametrize("rows, header, message", [
    ((("sa-en_reader1", "yes", "x"),), None, "missing: sa-en_reader2"),
    ((("sa-en_reader1", "yes", "x"), ("sa-en_reader2", "yes", "x"), ("sa-en_reader1", "no", "x")), None,
     "twice: sa-en_reader1"),
    ((("sa-en_reader1", "yes", "x"), ("sa-en_reader2", "yes", "x"), ("hi-en_reader1", "yes", "x")), None,
     "not a reader role of these sheets: hi-en_reader1"),
    ((("sa-en_reader1", "yes", "x"), ("sa-en_reader2", "maybe", "x")), None, "blind must be yes or no"),
    ((("sa-en_reader1", "yes", "x"), ("sa-en_reader2", "no", " ")), None, "needs a basis"),
    ((("sa-en_reader1", "yes"), ("sa-en_reader2", "yes")), ("role", "blind"), "columns"),
])
def test_a_bad_readers_file_is_refused(tmp_path, monkeypatch, rows, header, message):
    both(tmp_path, monkeypatch)
    readers_file(tmp_path, rows, header or ("role", "blind", "basis"))
    with pytest.raises(SystemExit, match=message):
        run(tmp_path)


def test_the_committed_readers_file_has_every_role_and_only_hi_en_reader_2_not_blind():
    blind, sha = labels.load_readers(Path(labels.__file__).resolve().parent / "h3_e5d_readers.csv",
                                     ["sa-en", "sa-hi", "hi-en"], 2)
    assert sorted(blind) == ["hi-en_reader1", "hi-en_reader2", "sa-en_reader1", "sa-en_reader2", "sa-hi_reader1",
                             "sa-hi_reader2"]
    assert [r for r, x in blind.items() if not x["blind"]] == ["hi-en_reader2"] and len(sha) == 64


def test_no_readers_file_is_refused(tmp_path, monkeypatch):
    both(tmp_path, monkeypatch)
    (tmp_path / "out" / "readers.csv").unlink()
    with pytest.raises(SystemExit, match="no such file"):
        run(tmp_path)
