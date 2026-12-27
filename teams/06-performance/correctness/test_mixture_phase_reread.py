"""All-CAP row 28a: a new data phase re-reads the previous phase's documents before any unseen one.

A phase with new lane weights needs a new MixtureLoader. Each pack's stream restarts at epoch 0 over the same
documents, and caps.prior_epochs only lowers the cap: it does not move the stream. So phase 2 reads phase 1's
documents again first, while documents phase 1 never reached wait, and source_epochs reports about one epoch for a
pack whose distinct coverage is about half.

This file only records what the loader does today, with passing tests. It does not say what it should do: whether a
later phase should prefer unseen documents is TSAI's call (with Team 1), asked on the PR that added this file. If TSAI
wants unseen documents first, that change flips the second test below in the same PR. If the re-read is intended, the
composition log says "re-read" instead (row 28a, step 3). This is separate from the #1996 / #2267 freeze ruling,
which covers the frozen store, not the phase stream.
"""
from __future__ import annotations

import warnings

import pytest

from dataio.mixture import loader as ml
from test_mixture_loader import Corpus

PACK = "en-web"
PHASE2_LANES = {"code": 0.2, "code-adjacent": 0.1, "english": 0.5, "math": 0.1, "science": 0.1}   # more english


def _docs_started(loader, n_batches, pack):
    """Document ids of `pack` whose first piece is placed in batches 0..n_batches-1, in order."""
    i, out = loader.pack_ix[pack], []
    for b in range(n_batches):
        lay = loader.layout(b)
        out += [int(lay.doc[j]) for j in range(len(lay.pack)) if int(lay.pack[j]) == i and int(lay.off[j]) == 0]
    return out


def _phase1(tmp_path):
    """Phase 1 runs until about half of PACK's documents are read; returns (corpus, batches, docs read, passes)."""
    c = Corpus(tmp_path / "c")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p1 = ml.MixtureLoader(c.config(rows=8, seq_len=64))
    ndocs, n = p1.tables[PACK].docs, 1
    while len(set(_docs_started(p1, n, PACK))) < ndocs // 2:
        n += 1
    return c, p1, n, set(_docs_started(p1, n, PACK))


def _phase2(c, p1, n):
    cfg = c.config(rows=8, seq_len=64, lanes=PHASE2_LANES,
                   caps={"max_dataset_epochs": 4, "prior_epochs": {p1.sources[PACK]: p1.passes(n)[PACK]}})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ml.MixtureLoader(cfg)


def test_row28a_the_setup_reads_about_half_the_pack_in_phase1(tmp_path):
    """Guards the fixture the phase-2 re-read test below relies on."""
    c, p1, n, seen = _phase1(tmp_path)
    ndocs = p1.tables[PACK].docs
    assert ndocs // 2 <= len(seen) < ndocs
    assert 0.3 < p1.passes(n)[PACK] < 0.8
    p2 = _phase2(c, p1, n)
    assert p2.prior_epochs[p1.sources[PACK]] == pytest.approx(p1.passes(n)[PACK], abs=1e-6)


def test_row28a_phase2_rereads_phase1_documents_first_and_unseen_ones_wait(tmp_path):
    """Today's behaviour: phase 2's first documents of PACK are almost all ones phase 1 already read.

    The stream restarts at epoch 0, so phase 2 works through the same documents. The order they start in is not
    phase 1's order, because where a document lands in a batch depends on the lane weights, so this test checks the
    share, not the sequence. Measured on this fixture, on CPU: 41 of the first 43 documents phase 2 starts were read
    in phase 1; the other 2 are unseen ones that happen to be placed early. A phase that preferred unseen documents
    would give far fewer than the full overlap.
    """
    c, p1, n, seen = _phase1(tmp_path)
    ndocs = p1.tables[PACK].docs
    started1 = _docs_started(p1, n, PACK)                   # phase 1's documents of PACK, in reading order
    assert len(started1) == len(seen)                       # no repeats yet: phase 1 stopped before one full pass
    p2 = _phase2(c, p1, n)
    m = 1
    while len(_docs_started(p2, m, PACK)) < len(started1):
        m += 1
    first = _docs_started(p2, m, PACK)[:len(started1)]
    reread = len(set(first) & seen)
    assert reread >= 0.9 * len(first), f"only {reread} of phase 2's first {len(first)} {PACK} documents are re-reads"
    waiting = set(range(ndocs)) - seen - set(first)
    assert len(waiting) > (ndocs - len(seen)) // 2          # most documents phase 1 never reached are still waiting
    src_epochs = p2.composition(m - 1, hashes=False)["source_epochs"][p2.sources[PACK]]
    distinct_share = len(seen | set(first)) / ndocs
    assert src_epochs >= 0.9, f"expected source_epochs near 1 epoch, got {src_epochs}"
    assert distinct_share < 0.65, f"expected distinct coverage near half, got {distinct_share:.3f}"
    assert src_epochs > distinct_share + 0.3
