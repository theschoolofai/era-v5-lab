"""Tests for the per-slice part of forgetting.py (checklist rule S6): Indic and non-Indic means, per-slice deltas, opt-in gate."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).parent))
import forgetting as fg  # noqa: E402
from test_forgetting import report, write  # noqa: E402

# A named decorator: pr-guard takes a dotted decorator line of a diff for an email address.
parametrize = pytest.mark.parametrize

LN2 = math.log(2)
G5_SCORING = Path(__file__).resolve().parents[3] / "05-architecture" / "harness" / "week2" / "scoring.py"
ALL = fg.NON_INDIC + fg.INDIC


def g5_scoring():
    spec = importlib.util.spec_from_file_location("g5_scoring_for_forgetting_test", G5_SCORING)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sliced(slices, bpb=None, **over):
    """A report whose forgetting block carries `slices`; bpb_all defaults to the plain mean (tests that need the
    byte-weighted pooled value pass it)."""
    r = report(bpb=bpb if bpb is not None else math.fsum(slices.values()) / max(len(slices), 1), **over)
    r["forgetting"]["slices"] = dict(slices)
    return r


# Held-out v1 shape: Indic holds about 73% of the bytes (Study 5). Byte counts are illustrative, not measured.
BYTES = {"en": 90_000, "code": 70_000, "math": 50_000, "sci": 60_000, **{k: 66_364 for k in fg.INDIC}}
BASE = {"en": 0.90, "code": 0.70, "math": 0.80, "sci": 0.85,
        **{k: 1.10 + 0.01 * i for i, k in enumerate(fg.INDIC)}}


def pooled(per_slice_bpb):
    """bits per byte of the whole file from per-slice bpb and bytes: sum(bits) / sum(bytes), in float64."""
    bits = math.fsum(per_slice_bpb[k] * BYTES[k] for k in per_slice_bpb)
    return bits / math.fsum(BYTES[k] for k in per_slice_bpb)


def trap(non_indic_rise=0.06, indic_drop=-0.02, rising=fg.NON_INDIC):
    after = {k: v + (non_indic_rise if k in rising else indic_drop if k in fg.INDIC else 0.0) for k, v in BASE.items()}
    return sliced(BASE, bpb=pooled(BASE)), sliced(after, bpb=pooled(after))


# ------------------------------------------------------------------ slice names come from G5

def test_slice_names_and_indic_mean_match_g5_scoring():
    sc = g5_scoring()
    assert fg.INDIC == sc.INDIC
    assert BYTES.keys() == set(ALL)
    # every name forgetting.py groups is one G5 source_slices accepts, and the Indic mean is G5's to the last bit
    indic = fg.compare(*trap())["per_slice"]["indic_mean_bpb"]
    g5 = sc.group_metrics({k: BASE[k] for k in ALL})
    assert indic["before"] == g5["val/groups/indic_mean_bpb"]


def test_g5_source_slices_accepts_exactly_our_names(tmp_path):
    sc = g5_scoring()
    for name, ok in [(n, True) for n in ALL] + [("english", False), ("hindi", False), ("web", False)]:
        doc = {"id": "d1", "text": "x"}
        src = tmp_path / f"{name}.jsonl"
        src.write_text(json.dumps({"id": "d1", "slice": name, "text_sha256": hashlib.sha256(b"x").hexdigest()}) + "\n")
        if ok:
            assert sc.source_slices(src, [doc]) == [name]
        else:
            with pytest.raises(ValueError, match="Unknown heldout slice"):
                sc.source_slices(src, [doc])


# ------------------------------------------------------------------ the cancellation trap (E9 / Study 5)

def test_pooled_bpb_hides_a_non_indic_rise_that_the_slice_and_group_gates_catch():
    b, a = trap()
    pooled_delta = a["forgetting"]["bpb_all"] - b["forgetting"]["bpb_all"]
    assert 0 < pooled_delta < 0.05   # 0.27 x 0.06 - 0.73 x 0.02 is about +0.0016: the pooled gate sees nothing
    off = fg.compare(b, a)
    assert off["forgetting"] is False and off["reasons"] == []
    assert off["per_slice"]["gate"] == {"set": False, "pass": None, "failures": []}
    assert off["per_slice"]["non_indic_mean_bpb"]["delta"] == pytest.approx(0.06)
    assert off["per_slice"]["indic_mean_bpb"]["delta"] == pytest.approx(-0.02)

    by_slice = fg.compare(b, a, max_slice_bpb_rise=0.05)
    assert by_slice["forgetting"] is True and by_slice["per_slice"]["gate"]["pass"] is False
    assert [(x["kind"], x["name"]) for x in by_slice["per_slice"]["gate"]["failures"]] == [
        ("slice", n) for n in fg.NON_INDIC]
    assert all(x["limit"] == 0.05 and x["delta"] == pytest.approx(0.06) for x in by_slice["per_slice"]["gate"]["failures"])

    by_group = fg.compare(b, a, max_group_bpb_rise=0.05)
    assert by_group["forgetting"] is True
    assert by_group["per_slice"]["gate"]["failures"] == [
        {"kind": "group", "name": "non_indic_mean_bpb", "delta": pytest.approx(0.06), "limit": 0.05}]
    assert "group non_indic_mean_bpb bits per byte rose by +0.0600 (per-group limit 0.05)" in by_group["reasons"]
    # the pooled part of the verdict is untouched
    assert by_group["bpb"]["rose_too_much"] is False


def test_two_rising_slices_fail_the_slice_gate_but_not_a_diluted_group_gate():
    b, a = trap(rising=("en", "code"))   # non-Indic mean rises 0.12 / 4 = 0.03
    assert fg.compare(b, a, max_group_bpb_rise=0.05)["forgetting"] is False
    r = fg.compare(b, a, max_slice_bpb_rise=0.05, max_group_bpb_rise=0.05)
    assert [x["name"] for x in r["per_slice"]["gate"]["failures"]] == ["en", "code"]


def test_an_indic_rise_hidden_by_a_non_indic_gain_is_caught_by_the_group_gate():
    after = {k: v + (0.07 if k in fg.INDIC else -0.20) for k, v in BASE.items()}
    b, a = sliced(BASE), sliced(after)
    r = fg.compare(b, a, max_group_bpb_rise=0.05)
    assert [x["name"] for x in r["per_slice"]["gate"]["failures"]] == ["indic_mean_bpb"]
    assert r["per_slice"]["worst_group"]["name"] == "indic_mean_bpb"


def test_numbers_equal_a_hand_computation_in_float64():
    b, a = trap()
    sb, sa = b["forgetting"]["slices"], a["forgetting"]["slices"]
    per = fg.compare(b, a)["per_slice"]
    for n in ALL:
        assert per["per_slice_delta_bpb"][n] == sa[n] - sb[n]
        assert per["slices"][n] == {"before": sb[n], "after": sa[n], "delta": sa[n] - sb[n], "at_limit": False,
                                    "group": "indic" if n in fg.INDIC else "non_indic"}
    for key, members in fg.GROUPS:
        mb, ma = math.fsum(sb[n] for n in members) / len(members), math.fsum(sa[n] for n in members) / len(members)
        assert per[key]["before"] == mb and per[key]["after"] == ma and per[key]["delta"] == ma - mb
        assert per[key]["slices"] == list(members) and per[key]["missing"] == []
    # the pooled delta is still the report's sum(bits) / sum(bytes) difference, not a mean of slices
    bits_b = math.fsum(sb[k] * BYTES[k] for k in ALL)
    bits_a = math.fsum(sa[k] * BYTES[k] for k in ALL)
    total = math.fsum(BYTES.values())
    assert fg.compare(b, a)["bpb"]["delta"] == bits_a / total - bits_b / total


def test_worst_slice_and_group_are_the_largest_rise():
    after = dict(BASE, code=BASE["code"] + 0.09, hi=BASE["hi"] + 0.03)
    per = fg.compare(sliced(BASE), sliced(after))["per_slice"]
    assert per["worst_slice"] == {"name": "code", "delta": pytest.approx(0.09)}
    assert per["worst_group"]["name"] == "non_indic_mean_bpb"
    assert per["worst_group"]["delta"] == pytest.approx(0.09 / 4)


# ------------------------------------------------------------------ backward compatibility

def test_without_slices_and_without_limits_the_result_has_no_new_key():
    r = fg.compare(report(), report(bpb=1.02))
    assert "per_slice" not in r
    assert set(r) == {"bpb", "benchmarks", "limits", "forgetting", "reasons"}
    assert set(r["limits"]) == {"max_bpb_rise", "sigmas", "min_drop", "at_limit_margin"}
    assert "Per-slice" not in fg.render_markdown(r)


@parametrize("after_bpb", [1.0, 1.06])
def test_slices_without_limits_add_a_block_and_change_nothing_else(after_bpb):
    b, a = report(), report(bpb=after_bpb)
    plain = fg.compare(b, a)
    rising = {k: BASE[k] + 0.3 for k in ALL}
    with_sl = fg.compare(sliced(BASE, bpb=1.0), sliced(rising, bpb=after_bpb))
    assert {k: v for k, v in with_sl.items() if k != "per_slice"} == plain
    md = fg.render_markdown(with_sl)
    assert "Per-slice gate: off, report only" in md and "| bits per byte, slice hi |" in md
    # every line of the old table and verdict is still there, in the same order
    new_lines = md.splitlines()
    idx = [new_lines.index(l) for l in fg.render_markdown(plain).splitlines() if l]
    assert idx == sorted(idx)


def test_limits_none_is_the_default():
    b, a = trap()
    assert fg.compare(b, a) == fg.compare(b, a, max_slice_bpb_rise=None, max_group_bpb_rise=None)


def test_comparison_does_not_change_its_inputs():
    b, a = trap()
    b0, a0 = copy.deepcopy(b), copy.deepcopy(a)
    fg.compare(b, a, max_slice_bpb_rise=0.05, max_group_bpb_rise=0.05)
    assert b == b0 and a == a0


# ------------------------------------------------------------------ edge cases

@parametrize("kw", [{"max_slice_bpb_rise": 0.05}, {"max_group_bpb_rise": 0.05}])
def test_a_limit_on_reports_without_slices_is_refused_not_passed(kw):
    with pytest.raises(fg.ReportError, match="before and after has no forgetting.slices"):
        fg.compare(report(), report(), **kw)
    with pytest.raises(fg.ReportError, match="after has no forgetting.slices"):
        fg.compare(sliced(BASE), report(), **kw)
    with pytest.raises(fg.ReportError, match="before has no forgetting.slices"):
        fg.compare(report(), sliced(BASE), **kw)
    empty_b, empty_a = report(), report()
    empty_b["forgetting"]["slices"] = empty_a["forgetting"]["slices"] = {}
    with pytest.raises(fg.ReportError, match="no forgetting.slices"):
        fg.compare(empty_b, empty_a, **kw)


def test_empty_slices_without_limits_add_nothing():
    b, a = report(), report()
    b["forgetting"]["slices"] = a["forgetting"]["slices"] = {}
    assert "per_slice" not in fg.compare(b, a)


def test_a_slice_on_one_side_only_is_listed_without_limits_and_refused_with_one():
    short = {k: v for k, v in BASE.items() if k != "ta"}
    r = fg.compare(sliced(BASE), sliced(short))
    per = r["per_slice"]
    assert per["unshared"] == ["ta"] and "ta" not in per["slices"]
    assert per["indic_mean_bpb"]["missing"] == ["ta"] and len(per["indic_mean_bpb"]["slices"]) == 10
    md = fg.render_markdown(r)
    assert "slices in only one report, not compared: ta" in md and "missing: ta" in md
    for kw in ({"max_slice_bpb_rise": 1.0}, {"max_group_bpb_rise": 1.0}):
        with pytest.raises(fg.ReportError, match=r"different slices \(ta\)"):
            fg.compare(sliced(BASE), sliced(short), **kw)


@parametrize("bad", [float("nan"), float("inf"), -0.1, "0.9", None, True])
def test_an_unusable_slice_value_is_skipped_without_limits_and_refused_with_one(bad):
    after = dict(BASE, code=bad)
    r = fg.compare(sliced(BASE, bpb=1.0), sliced(after, bpb=1.0))
    assert r["per_slice"]["skipped"] == {"before": [], "after": ["code"]}
    assert "code" in r["per_slice"]["unshared"]
    assert "after slices skipped (no usable bits per byte): code" in fg.render_markdown(r)
    with pytest.raises(fg.ReportError, match="after: forgetting.slices has no usable bits per byte for code"):
        fg.compare(sliced(BASE, bpb=1.0), sliced(after, bpb=1.0), max_slice_bpb_rise=0.05)


def test_slices_that_are_not_an_object_are_skipped_or_refused():
    b, a = sliced(BASE), report()
    a["forgetting"]["slices"] = [1.0, 2.0]
    assert fg.compare(b, a)["per_slice"]["skipped"]["after"] == ["(slices is not an object)"]
    with pytest.raises(fg.ReportError, match="after: forgetting.slices is not an object"):
        fg.compare(b, a, max_group_bpb_rise=0.05)


def test_slice_values_may_be_dicts_holding_bpb():
    b = sliced({k: {"bpb": v, "bytes": BYTES[k]} for k, v in BASE.items()}, bpb=1.0)
    a = sliced({k: {"bpb": v + 0.01} for k, v in BASE.items()}, bpb=1.0)
    per = fg.compare(b, a, max_slice_bpb_rise=0.05)["per_slice"]
    assert per["gate"]["pass"] is True and per["indic_mean_bpb"]["delta"] == pytest.approx(0.01)


def test_an_unknown_slice_is_compared_and_gated_but_in_no_group():
    b, a = sliced(dict(BASE, web=1.0)), sliced(dict(BASE, web=1.2))
    r = fg.compare(b, a, max_slice_bpb_rise=0.05)
    assert r["per_slice"]["slices"]["web"]["group"] is None
    assert list(r["per_slice"]["slices"])[-1] == "web"
    assert r["per_slice"]["non_indic_mean_bpb"]["slices"] == list(fg.NON_INDIC)
    assert [x["name"] for x in r["per_slice"]["gate"]["failures"]] == ["web"]


def test_a_report_with_no_indic_slices_has_no_indic_mean():
    only = {k: BASE[k] for k in fg.NON_INDIC}
    r = fg.compare(sliced(only), sliced({k: v + 0.1 for k, v in only.items()}), max_group_bpb_rise=0.05)
    per = r["per_slice"]
    assert per["indic_mean_bpb"] is None and per["worst_group"]["name"] == "non_indic_mean_bpb"
    assert [x["name"] for x in per["gate"]["failures"]] == ["non_indic_mean_bpb"]
    assert "Note: no indic_mean_bpb" in fg.render_markdown(r)


def test_a_rise_exactly_at_a_limit_passes_and_just_over_fails():
    # 1.25 - 1.0 is exactly 0.25 in binary floating point
    b, a = sliced({"en": 1.0, "hi": 1.0}), sliced({"en": 1.25, "hi": 1.25})
    assert fg.compare(b, a, max_slice_bpb_rise=0.25, max_group_bpb_rise=0.25)["per_slice"]["gate"]["pass"] is True
    a2 = sliced({"en": 1.5, "hi": 1.0})
    r = fg.compare(b, a2, max_slice_bpb_rise=0.25, max_group_bpb_rise=0.25)
    assert [(x["kind"], x["name"]) for x in r["per_slice"]["gate"]["failures"]] == [
        ("slice", "en"), ("group", "non_indic_mean_bpb")]


@parametrize("lim", [float("nan"), float("inf"), "0.05"])
@parametrize("which", ["max_slice_bpb_rise", "max_group_bpb_rise"])
def test_a_non_finite_limit_is_refused(lim, which):
    b, a = trap()
    with pytest.raises(fg.ReportError, match=f"{which} must be a finite number"):
        fg.compare(b, a, **{which: lim})


def test_rows_near_a_set_limit_are_marked_and_only_then():
    after = dict(BASE, en=BASE["en"] + 0.045)
    b, a = sliced(BASE), sliced(after)
    unset = fg.compare(b, a)["per_slice"]
    assert not any(r["at_limit"] for r in unset["slices"].values())   # no limit set: nothing is near one
    assert not unset["non_indic_mean_bpb"]["at_limit"] and not unset["indic_mean_bpb"]["at_limit"]
    r = fg.compare(b, a, max_slice_bpb_rise=0.05, max_group_bpb_rise=0.02)
    assert r["per_slice"]["slices"]["en"]["at_limit"] and not r["per_slice"]["slices"]["code"]["at_limit"]
    assert r["per_slice"]["non_indic_mean_bpb"]["at_limit"]       # +0.01125 is within 0.01 of 0.02
    assert not r["per_slice"]["indic_mean_bpb"]["at_limit"]       # 0 is 0.02 away
    md = fg.render_markdown(r)
    assert "| bits per byte, slice en | 0.9000 | 0.9450 | +0.0450 (at the limit) |" in md
    assert "slice en, non_indic_mean_bpb." in md and r["forgetting"] is False


def test_markdown_states_the_gate_and_the_worst_rows():
    b, a = trap()
    md = fg.render_markdown(fg.compare(b, a, max_slice_bpb_rise=0.05, max_group_bpb_rise=0.05))
    assert "Per-slice gate: FAIL (a slice may rise by at most 0.05; a group mean may rise by at most 0.05)." in md
    assert "| bits per byte, non-Indic mean (4 slices) |" in md and "| bits per byte, Indic mean (11 slices) |" in md
    worst = max(fg.NON_INDIC, key=lambda n: a["forgetting"]["slices"][n] - b["forgetting"]["slices"][n])
    assert f"Worst slice: {worst} +0.0600. Worst group: non_indic_mean_bpb +0.0600." in md
    assert "slice code bits per byte rose by +0.0600 (per-slice limit 0.05)" in md
    ok = fg.render_markdown(fg.compare(b, b, max_group_bpb_rise=0.05))
    assert "Per-slice gate: pass (a group mean may rise by at most 0.05)." in ok and "No forgetting" in ok


# ------------------------------------------------------------------ CLI

def test_cli_gate_flags_set_the_exit_code_and_write_the_block(tmp_path, capsys):
    b, a = trap()
    pb, pa = write(tmp_path / "b.json", b), write(tmp_path / "a.json", a)
    out, js = tmp_path / "f.md", tmp_path / "f.json"
    assert fg.main(["--before", pb, "--after", pa, "--out", str(out), "--out-json", str(js)]) == 0
    assert json.loads(js.read_text())["per_slice"]["gate"]["set"] is False
    assert fg.main(["--before", pb, "--after", pa, "--out", str(out), "--out-json", str(js),
                    "--max-slice-bpb-rise", "0.05"]) == 1
    d = json.loads(js.read_text())
    assert d["per_slice"]["gate"]["pass"] is False and d["forgetting"] is True
    assert {x["name"] for x in d["per_slice"]["gate"]["failures"]} == set(fg.NON_INDIC)
    assert fg.main(["--before", pb, "--after", pa, "--out", str(out), "--max-group-bpb-rise", "0.07"]) == 0
    assert fg.main(["--before", pb, "--after", pa, "--out", str(out), "--max-group-bpb-rise", "nan"]) == 2
    assert "must be a finite number" in capsys.readouterr().err


def test_cli_without_flags_writes_the_same_json_for_old_reports(tmp_path):
    pb, pa = write(tmp_path / "b.json", report()), write(tmp_path / "a.json", report(bpb=1.03, arc=0.39))
    js = tmp_path / "f.json"
    assert fg.main(["--before", pb, "--after", pa, "--out", str(tmp_path / "f.md"), "--out-json", str(js)]) == 0
    assert json.loads(js.read_text()) == json.loads(json.dumps(fg.compare(report(), report(bpb=1.03, arc=0.39))))
    assert "per_slice" not in json.loads(js.read_text())


def test_cli_gate_on_reports_without_slices_is_exit_2(tmp_path, capsys):
    pb, pa = write(tmp_path / "b.json", report()), write(tmp_path / "a.json", report())
    out = tmp_path / "f.md"
    assert fg.main(["--before", pb, "--after", pa, "--out", str(out), "--max-slice-bpb-rise", "0.05"]) == 2
    assert "no forgetting.slices" in capsys.readouterr().err and not out.exists()


@parametrize("which", ["before", "after"])
def test_an_unusable_slice_on_either_side_is_refused_by_name_when_gated(which):
    bad = dict(BASE, hi=float("nan"))
    b, a = (bad, BASE) if which == "before" else (BASE, bad)
    with pytest.raises(fg.ReportError, match=f"{which}: forgetting.slices has no usable bits per byte for hi"):
        fg.compare(sliced(b, bpb=1.0), sliced(a, bpb=1.0), max_group_bpb_rise=0.05)


def test_a_zero_bits_per_byte_slice_is_a_valid_value():
    b, a = sliced(dict(BASE, sci=0.0)), sliced(dict(BASE, sci=0.0))
    per = fg.compare(b, a, max_slice_bpb_rise=0.05)["per_slice"]
    assert per["slices"]["sci"]["before"] == 0.0 and per["skipped"] == {"before": [], "after": []}
    assert per["gate"]["pass"] is True
