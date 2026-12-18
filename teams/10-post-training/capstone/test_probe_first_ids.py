"""keep_weights.team5_probe on a head that holds first_ids (#2294, #2055): the seeded batch is written with first ids.

Team 5's head (#2285) gives every repeated id the logit -inf. The probe drew its ids uniformly over the whole vocabulary and used the
same ids as targets, so any repeated id among the targets made the loss inf, and a saved probe that is inf cannot tell one weight from
another. Team 5's checkpoint_probe already writes the batch with first ids; this pins that team5_probe and Team 9's probe_loss do too,
and give the same value. A head without first_ids (a dense head, p1536) must give the value it gave before.

    python -m pytest capstone/test_probe_first_ids.py -q

Not covered: a real KAS head at the final dictionary (the stand-in has 50 ids, 10 of them repeated), a CUDA run.
"""
from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
F = torch.nn.functional
HERE = Path(__file__).resolve().parent
TEAMS = HERE.parents[1]
sys.path.insert(0, str(HERE))
import keep_weights as kw  # noqa: E402

VOCAB, FIRST_REPEATED = 50, 40       # ids 40..49 repeat ids 0..9


class _Head(torch.nn.Linear):
    def __init__(self, dim, vocab, first):
        super().__init__(dim, vocab, bias=False)
        self.register_buffer("first_ids", first, persistent=False)


class _LM(torch.nn.Module):
    """A language model whose head works as Team 5's does: a repeated id has the logit -inf. `first` None: no repeated id."""

    def __init__(self, with_first_ids=True, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        first = torch.arange(VOCAB)
        first[FIRST_REPEATED:] = torch.arange(VOCAB - FIRST_REPEATED)
        self.emb = torch.nn.Embedding(VOCAB, 8)
        self.head = _Head(8, VOCAB, first if with_first_ids else None)

    def forward(self, ids, mask):
        logits = self.head(self.emb(ids))
        first = self.head.first_ids
        if first is not None:
            logits = logits.masked_fill((first != torch.arange(len(first)))[None, None, :], float("-inf"))
        return logits


class _Dense(torch.nn.Module):
    """A dense head: a plain Linear, no first_ids attribute at all."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(1)
        self.emb = torch.nn.Embedding(VOCAB, 8)
        self.head = torch.nn.Linear(8, VOCAB, bias=False)

    def forward(self, ids, mask):
        return self.head(self.emb(ids))


def _loss(model, map_first_ids):
    """The probe as written before #2294 (map_first_ids False) and as Team 5's checkpoint_probe writes it (True)."""
    ids = torch.randint(0, VOCAB, kw.PROBE_SHAPE, generator=torch.Generator().manual_seed(kw.PROBE_SEED))
    if map_first_ids:
        ids = model.head.first_ids[ids]
    model.eval()
    with torch.no_grad():
        logits = model(ids, torch.ones_like(ids, dtype=torch.bool))
    return F.cross_entropy(logits[:, :-1].reshape(-1, VOCAB).float(), ids[:, 1:].reshape(-1)).item()


def _team9():
    pytest.importorskip("lm_eval", reason="Team 9's lm_eval_lab.py imports lm_eval (Team 9's harness dependency)")
    spec = importlib.util.spec_from_file_location("lm_eval_lab_for_probe", TEAMS / "09-evaluation" / "harness_lab" / "lm_eval_lab.py")
    lab = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lab)
    return lab


def test_the_old_probe_was_infinite_on_this_head():
    # the premise of the fix: without the mapping the seeded batch holds a repeated id as a target, and the loss is inf
    assert math.isinf(_loss(_LM(), map_first_ids=False))


def test_with_first_ids_the_batch_is_written_with_first_ids_and_the_loss_is_finite():
    model = _LM()
    got = kw.team5_probe(model)
    assert math.isfinite(got) and got == _loss(model, map_first_ids=True)


def test_a_head_without_first_ids_gives_the_value_it_gave_before():
    for model in (_LM(with_first_ids=False), _Dense()):
        assert kw.team5_probe(model) == _loss(model, map_first_ids=False)


def test_the_probe_still_sees_the_weights_through_the_mapped_batch():
    # an inf probe cannot tell weights apart; the mapped one must change when a weight changes
    model = _LM()
    before = kw.team5_probe(model)
    with torch.no_grad():
        model.emb.weight[3] += 0.5
    assert kw.team5_probe(model) != before


def test_team5_probe_equals_team9_probe_loss_bit_for_bit():
    lab = _team9()
    for model in (_LM(), _LM(with_first_ids=False), _Dense()):
        assert kw.team5_probe(model) == lab.probe_loss(model)


def test_team5_probe_equals_team5_checkpoint_probe_once_that_maps_too():
    sys.path.append(str(TEAMS / "05-architecture" / "harness"))      # at the end: Team 5 has a train.py that must not shadow another
    kas = pytest.importorskip("week2.kas_v2")
    model = _LM()
    theirs = kas.checkpoint_probe(model)
    if not math.isfinite(theirs):
        pytest.skip("Team 5's checkpoint_probe does not map the batch to first ids yet (#2285 is not on main)")
    assert kw.team5_probe(model) == theirs
