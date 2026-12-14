"""A rollback restores an OLDER loader state: from there the stream must be exactly what an uninterrupted run gives
(Lab 7 section 7, the loader cursor; Team 7 stores and returns the loader state unchanged). CPU, synthetic corpus.

Covered elsewhere: a resume from the latest state in a fresh loader, and skips (test_mixture_loader.py,
test_mixture_trainer.py). Here: the state of an earlier commit restored into a loader that already ran past it, a second
rollback to a state saved after the first one (with its skips), and the same for the Trainer view with its counters.
"""
from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from dataio.mixture import loader as ml, to_trainer_rows
from test_mixture_loader import Corpus, Fixed


def saved(state):
    """A checkpoint's copy of the state: JSON round trip, as Team 7 stores it."""
    return json.loads(json.dumps(state))


@pytest.fixture
def corpus(tmp_path):
    return Corpus(tmp_path / "c")


def test_rollback_into_a_loader_that_ran_past_it(corpus):
    """Commits at batches 10 and 20, the loader runs on to 30, then the run rolls back to batch 10 in the same process:
    batches 10 to 29 are the uninterrupted run's again, and the state at 20 equals the one committed at 20 (the plan
    counters are rolled back, not added to)."""
    ref_loader = ml.MixtureLoader(corpus.config())
    ref = [ref_loader.next() for _ in range(30)]
    live, commits = ml.MixtureLoader(corpus.config()), {}
    for n in range(30):
        if n in (10, 20):
            commits[n] = saved(live.state_dict())
        assert torch.equal(live.next(), ref[n])
    live.load_state_dict(commits[10])
    for n in range(10, 20):
        assert torch.equal(live.next(), ref[n]), n
    assert saved(live.state_dict()) == commits[20]
    for n in range(20, 30):
        assert torch.equal(live.next(), ref[n]), n


def test_a_second_rollback_to_a_state_saved_after_the_first(corpus):
    """Roll back to 10 and skip the 3 batches that failed (10, 11, 12), commit at 15, run on, then roll back again to the
    commit at 15, in the same loader and in a fresh one: both continue at batch 15 with no skip left over."""
    ref_loader = ml.MixtureLoader(corpus.config())
    ref = [ref_loader.next() for _ in range(25)]
    live = ml.MixtureLoader(corpus.config())
    for _ in range(10):
        live.next()
    at10 = saved(live.state_dict())
    for _ in range(8):
        live.next()                                     # trained to 18, then something went wrong at 10 to 12
    live.load_state_dict(at10)
    live.add_skip(3)
    assert torch.equal(live.next(), ref[13]) and torch.equal(live.next(), ref[14])
    at15 = saved(live.state_dict())
    assert at15["position"] == 15 and at15["skip"] == []                 # the skips are spent, none carried forward
    for n in range(15, 20):
        assert torch.equal(live.next(), ref[n])
    fresh = ml.MixtureLoader(corpus.config())
    for loader in (live, fresh):
        loader.load_state_dict(at15)
        assert [torch.equal(loader.next(), ref[n]) for n in range(15, 20)] == [True] * 5


def test_trainer_view_rollback_restores_batches_and_counters(tmp_path):
    """The Trainer view (the production format): after a rollback into a view that ran past the commit, the rows are the
    uninterrupted run's and the cut counters at a later batch equal the uninterrupted run's counters there."""
    T, D = 16, 3
    c = Corpus(tmp_path / "c", rng=Fixed((2, 3, 4, 40)))   # short documents: rows are cut at T + 1 + D, so counters move
    cfg = lambda: c.config(stages=[{"from_batch": 0, "seq_len": T, "rows": 4, "mtp_depths": D}])
    glob = ml.MixtureLoader(cfg())
    whole = [to_trainer_rows(glob.global_batch(n), T, D)[0] for n in range(16)]
    ref = ml.MixtureLoader(cfg()).trainer()
    ref_counters = {}
    for n in range(16):
        assert np.array_equal(ref.next().tokens, whole[n])
        ref_counters[n + 1] = saved(ref.state_dict())["trainer"]["counters"]
    live = ml.MixtureLoader(cfg()).trainer()
    for n in range(12):
        if n == 5:
            at5 = saved(live.state_dict())
        live.next()
    live.load_state_dict(at5)
    for n in range(5, 16):
        assert np.array_equal(live.next().tokens, whole[n]), n
    assert saved(live.state_dict())["trainer"]["counters"] == ref_counters[16]
    assert ref_counters[16]["total"] != ref_counters[5]["total"]        # the counters did move between 5 and 16
