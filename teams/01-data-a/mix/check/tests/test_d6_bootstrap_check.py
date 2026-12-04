"""Tests for d6_bootstrap_check.py on synthetic runs with known answers (no real data needed).

    python -m pytest -p no:cacheprovider teams/01-data-a/mix/check/tests -q
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import d6_bootstrap_check as ck  # noqa: E402

ARMS = ["B0", "Cup", "Mup", "Sup", "Aup", "Eup", "Cdn", "E30C42"]
SEEDS = [1234, 1235]
H1_SLICES = ["en", "code", "math", "sci", "hi", "bn"]


def make_runs(tmp, effect=None, n_per=80, seed=0, seed_shift=0.0):
    """Synthetic runs. Every doc has bpb ~ base; `effect` = {(arm, slice): added bpb} applied to every doc."""
    rng = np.random.default_rng(seed)
    effect = effect or {}
    h1_ids = [f"d{s}{i}" for s in H1_SLICES for i in range(n_per)]
    h1_slice = [s for s in H1_SLICES for _ in range(n_per)]
    h1_bytes = rng.integers(200, 4000, len(h1_ids))
    base_h1 = rng.normal(1.2, 0.15, len(h1_ids))
    packs = [("p-en", "english"), ("p-code1", "code"), ("p-code2", "code"), ("p-cadj", "code-adjacent"),
             ("p-math", "math"), ("p-sci", "science"), ("p-hi", "indic")]
    h2 = [(p, l, f"{p}-{i}") for p, l in packs for i in range(n_per)]
    h2_bytes = rng.integers(200, 4000, len(h2))
    base_h2 = rng.normal(1.0, 0.15, len(h2))
    for a in ARMS:
        for s in SEEDS:
            d = Path(tmp) / a / f"s{s}"
            d.mkdir(parents=True)
            shift = seed_shift if s == 1235 else 0.0
            add1 = np.array([effect.get((a, sl), 0.0) for sl in h1_slice])
            noise1 = rng.normal(0, 0.002, len(h1_ids))
            pd.DataFrame({"doc_id": h1_ids, "slice": h1_slice,
                          "bits": (base_h1 + add1 + noise1 + shift) * h1_bytes, "bytes": h1_bytes,
                          "tokens": h1_bytes // 4}).to_csv(d / "h1_docs.csv", index=False)
            add2 = np.array([effect.get((a, l), 0.0) for _, l, _ in h2])
            noise2 = rng.normal(0, 0.002, len(h2))
            pd.DataFrame({"pack": [p for p, _, _ in h2], "lane": [l for _, l, _ in h2],
                          "shard_id": [p + "-v" for p, _, _ in h2], "doc_id": [i for _, _, i in h2],
                          "bits": (base_h2 + add2 + noise2 + shift) * h2_bytes, "bytes": h2_bytes,
                          "tokens": h2_bytes // 4}).to_csv(d / "h2_docs.csv.gz", index=False)
    return ck.load_runs(tmp, ARMS, SEEDS)


def deltas_for(tmp, n=2000, **kw):
    keys, H1, H2 = make_runs(tmp, **kw)
    rng = np.random.default_rng(1)
    pt = ck.h1_targets(H1, *H1.stratum_sums())
    bs = ck.h1_targets(H1, *H1.resampled_sums(rng, n))
    return keys, pt, bs


def test_bpb_is_sum_bits_over_sum_bytes(tmp_path):
    keys, H1, H2 = make_runs(tmp_path)
    pt = ck.h1_targets(H1, *H1.stratum_sums())
    df = pd.read_csv(tmp_path / "B0" / "s1234" / "h1_docs.csv")
    en = df[df.slice == "en"]
    assert pt["en"][keys.index(("B0", 1234))] == pytest.approx(en.bits.sum() / en.bytes.sum(), rel=1e-12)
    indic = df[df.slice.isin(["hi", "bn"])]
    assert pt["indic"][0] == pytest.approx(indic.bits.sum() / indic.bytes.sum(), rel=1e-12)
    per = [g.bits.sum() / g.bytes.sum() for _, g in indic.groupby("slice")]
    assert pt["indic_mean"][0] == pytest.approx(np.mean(per), rel=1e-12)


def test_planted_effect_is_found_and_others_are_not(tmp_path):
    keys, pt, bs = deltas_for(tmp_path, effect={("Mup", "math"): -0.03, ("Mup", "en"): 0.0})
    d_pt = ck.paired_deltas(pt["math"], keys, ARMS, SEEDS)
    d_bs = ck.paired_deltas(bs["math"], keys, ARMS, SEEDS)
    lo, hi = np.percentile(d_bs["Mup"], [2.5, 97.5])
    assert d_pt["Mup"] == pytest.approx(-0.03, abs=0.002)
    assert hi < 0
    d_en = ck.paired_deltas(bs["en"], keys, ARMS, SEEDS)["Mup"]
    lo, hi = np.percentile(d_en, [2.5, 97.5])
    assert lo < 0 < hi


def test_null_paired_interval_covers_zero_about_95_percent(tmp_path):
    """No arm effect: over repeated synthetic data sets, the paired interval of one arm covers 0 ~95%.

    (Within one data set the 7 arms share B0's runs, so their intervals are correlated; coverage has
    to be measured across data sets.)"""
    hits, reps = 0, 60
    for r in range(reps):
        keys, pt, bs = deltas_for(tmp_path / str(r), n=400, n_per=40, seed=100 + r)
        lo, hi = np.percentile(ck.paired_deltas(bs["code"], keys, ARMS, SEEDS)["Cup"], [2.5, 97.5])
        hits += lo <= 0 <= hi
    assert 0.85 <= hits / reps <= 1.0


def test_shared_seed_shift_cancels_in_paired_deltas(tmp_path):
    keys, pt, bs = deltas_for(tmp_path, seed_shift=0.2)
    d = ck.paired_deltas(pt["en"], keys, ARMS, SEEDS)
    assert all(abs(v) < 0.002 for v in d.values())
    assert ck.seed_range(pt["en"], keys, "B0", SEEDS) > 0.19


def test_bootstrap_coverage_of_a_ratio(tmp_path):
    """Coverage of the percentile interval for one stratum's ratio: about 95% over repeated samples."""
    rng = np.random.default_rng(7)
    true_bytes = rng.integers(200, 4000, 20000)
    true_bpb = rng.gamma(4, 0.3, 20000)
    truth = (true_bpb * true_bytes).sum() / true_bytes.sum()
    hits = 0
    for rep in range(150):
        ix = rng.choice(20000, 150, replace=False)
        b, y = true_bpb[ix] * true_bytes[ix], true_bytes[ix].astype(float)
        counts = rng.multinomial(150, np.full(150, 1 / 150), size=1000)
        est = (counts @ b) / (counts @ y)
        lo, hi = np.percentile(est, [2.5, 97.5])
        hits += lo <= truth <= hi
    assert 0.89 <= hits / 150 <= 0.99


def test_flag_rule():
    assert ck.flag(-0.03, -0.04, -0.02, 0.01) == "*"
    assert ck.flag(-0.005, -0.008, -0.002, 0.01) == "†"
    assert ck.flag(0.01, -0.001, 0.02, 0.001) == ""


def test_best_mix_matches_a_general_optimiser():
    from scipy.optimize import minimize
    rng = np.random.default_rng(3)
    lo = np.array([0.30, 0.10, 0.032, 0.051, 0.045])
    hi = np.array([0.651, 0.44, 0.10, 0.16, 0.14])
    for _ in range(40):
        c = rng.normal(-0.03, 0.03, 5)
        w = ck.best_mix(c, lo, hi, 0.92)
        assert w.sum() == pytest.approx(0.92, abs=1e-9)
        assert (w >= lo - 1e-12).all() and (w <= hi + 1e-12).all()
        f = lambda x: float(np.sum(c * np.log(x)))
        best = min((minimize(f, x0, method="SLSQP", bounds=list(zip(lo, hi)),
                             constraints=[{"type": "eq", "fun": lambda x: x.sum() - 0.92}])
                    for x0 in (np.full(5, 0.92 / 5).clip(lo, hi), (lo + hi) / 2 * 0.92 / ((lo + hi) / 2).sum())),
                   key=lambda r: r.fun)
        assert f(w) <= best.fun + 1e-7


def test_lack_of_fit_matches_hand_computation():
    X = np.array([[1, 0.0], [1, 0.0], [1, 1.0], [1, 1.0], [1, 2.0], [1, 2.0]])
    y = np.array([1.0, 1.2, 2.1, 1.9, 2.0, 2.2])
    groups = [np.array([0, 1]), np.array([2, 3]), np.array([4, 5])]
    F, d1, d2, p = ck.lack_of_fit(X, y, groups)
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    rss = ((y - X @ beta) ** 2).sum()
    pe = 0.02 + 0.02 + 0.02
    assert (d1, d2) == (1, 3)
    assert F == pytest.approx(((rss - pe) / 1) / (pe / 3))


def test_runs_with_different_documents_are_refused(tmp_path):
    make_runs(tmp_path)
    f = tmp_path / "Cup" / "s1234" / "h1_docs.csv"
    df = pd.read_csv(f)
    df.loc[0, "doc_id"] = "other"
    df.to_csv(f, index=False)
    with pytest.raises(ValueError, match="differ between runs"):
        ck.load_runs(tmp_path, ARMS, SEEDS)
