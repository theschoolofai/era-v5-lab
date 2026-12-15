"""Impossible mixture settings are refused when the loader is built, naming the setting (All-CAP register rows 15a and 34a).

Row 15a: a nan or inf lane weight silently collapses the mix. config.mix_tree skips a lane only when float(w) <= 0, and
nan <= 0 is False, so the lane total and every lane share become nan. The batches then come from the always-on entry and
whatever lane still has a number. A negative weight is dropped as if it were 0. share_check computes abs(share - nan) > bound,
which is always False, so even bounds.on_violation: error stays quiet.

Row 34a: impossible caps are accepted at construction and fail at batch 0. caps.max_source_passes 0 or -1,
caps.max_dataset_epochs 0 or nan, and a nan caps.prior_epochs all pass; the first next() raises CapReached. nan and inf
max_source_passes are refused only by accident (math.floor: "cannot convert float NaN to integer", OverflowError).

A weight of 0 stays allowed: it leaves the lane out, as before.
"""
from __future__ import annotations

import pytest

from dataio.mixture import loader as ml
from test_mixture_loader import LANES, _with_bounds, corpus  # noqa: F401  (corpus: fixture)

NAN, INF = float("nan"), float("inf")


# ---- row 15a: lane weights ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("w", [NAN, INF, -INF, -0.1], ids=["nan", "inf", "-inf", "negative"])
def test_a_non_finite_or_negative_lane_weight_is_refused_at_start(corpus, w):
    with pytest.raises(ValueError, match=r"weights\.lanes.*english"):
        ml.MixtureLoader(corpus.config(lanes=dict(LANES, english=w)))


def test_a_zero_lane_weight_still_leaves_the_lane_out(corpus):
    loader = ml.MixtureLoader(corpus.config(lanes=dict(LANES, english=0.0)))
    assert "english" not in loader.lane_target
    loader.next()


def test_a_nan_lane_target_counts_as_a_bounds_violation(corpus):
    """Second line of defence: if a nan target ever reaches share_check, the lane is reported, not passed."""
    cfg = corpus.config(rows=8, seq_len=256)
    loader = ml.MixtureLoader(_with_bounds(cfg, ml.MixtureLoader(cfg), 100, 100, on="error"))
    assert loader.share_check(0) == []                  # control: the fixture mix is inside its bounds
    loader.lane_target["english"] = NAN
    assert [b["name"] for b in loader.share_check(0) if b["kind"] == "lanes"] == ["english"]


# ---- row 34a: caps --------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("key", ["max_source_passes", "max_dataset_epochs"])
@pytest.mark.parametrize("v", [NAN, INF, 0, -1], ids=["nan", "inf", "zero", "negative"])
def test_an_impossible_cap_is_refused_at_start_naming_the_setting(corpus, key, v):
    with pytest.raises(ValueError, match=rf"caps\.{key}"):
        ml.MixtureLoader(corpus.config(caps={key: v}))


@pytest.mark.parametrize("v", [NAN, INF], ids=["nan", "inf"])
def test_a_non_finite_prior_epochs_is_refused_at_start(corpus, v):
    src = ml.MixtureLoader(corpus.config()).sources["en-web"]
    with pytest.raises(ValueError, match=r"caps\.prior_epochs"):
        ml.MixtureLoader(corpus.config(caps={"max_dataset_epochs": 4, "prior_epochs": {src: v}}))


def test_possible_caps_are_still_accepted(corpus):
    src = ml.MixtureLoader(corpus.config()).sources["en-web"]
    loader = ml.MixtureLoader(corpus.config(caps={"max_source_passes": 2, "max_dataset_epochs": 4,
                                                  "prior_epochs": {src: 0.5}}))
    loader.next()
    assert loader.cap_config["max_source_passes"] == 2.0 and loader.cap_config["max_dataset_epochs"] == 4.0
