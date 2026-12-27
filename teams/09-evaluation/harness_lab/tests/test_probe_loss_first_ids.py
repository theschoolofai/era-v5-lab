"""lm_eval_lab.probe_loss on a head that holds first_ids (#2294, #2055): the seeded batch is written with first ids.

run_lab_ckpt.py stops with "probe loss bits ... differ from the saved" when probe_loss(model) is not the value the trainer saved.
Team 5's checkpoint_probe (#2285) writes the batch with first ids because its head gives every repeated id the logit -inf; probe_loss
drew the ids uniformly and used them as targets too, so on that head it was inf where the saved value was finite, and no checkpoint
could be scored. This pins that probe_loss writes the batch with first ids and is finite, and is unchanged for a head without first_ids.

    python -m pytest teams/09-evaluation/harness_lab/tests/test_probe_loss_first_ids.py -q

Needs torch and lm-eval (lm_eval_lab.py imports it); skipped otherwise. Not covered: a real KAS head at the final dictionary, CUDA.
"""
import importlib.util
import math
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("lm_eval")
F = torch.nn.functional
LAB = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("lm_eval_lab_for_probe", LAB / "lm_eval_lab.py")
lab = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lab)

VOCAB, FIRST_REPEATED = 50, 40       # ids 40..49 repeat ids 0..9


class _Head(torch.nn.Linear):
    def __init__(self, dim, vocab, first):
        super().__init__(dim, vocab, bias=False)
        self.register_buffer("first_ids", first, persistent=False)


class _LM(torch.nn.Module):
    """A language model whose head works as Team 5's does: a repeated id has the logit -inf."""

    def __init__(self, with_first_ids=True):
        super().__init__()
        torch.manual_seed(0)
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
    def __init__(self):
        super().__init__()
        torch.manual_seed(1)
        self.emb = torch.nn.Embedding(VOCAB, 8)
        self.head = torch.nn.Linear(8, VOCAB, bias=False)

    def forward(self, ids, mask):
        return self.head(self.emb(ids))


def _loss(model, map_first_ids):
    """probe_loss as written before #2294 (map_first_ids False) and as Team 5's checkpoint_probe writes it (True)."""
    ids = torch.randint(0, VOCAB, lab.PROBE_SHAPE, generator=torch.Generator().manual_seed(lab.PROBE_SEED))
    if map_first_ids:
        ids = model.head.first_ids[ids]
    model.eval()
    with torch.no_grad():
        logits = model(ids, torch.ones_like(ids, dtype=torch.bool))
    return F.cross_entropy(logits[:, :-1].reshape(-1, VOCAB).float(), ids[:, 1:].reshape(-1)).item()


def test_the_old_probe_was_infinite_on_this_head():
    assert math.isinf(_loss(_LM(), map_first_ids=False))


def test_with_first_ids_probe_loss_is_finite_and_uses_the_mapped_batch():
    model = _LM()
    got = lab.probe_loss(model)
    assert math.isfinite(got) and got == _loss(model, map_first_ids=True)


def test_a_head_without_first_ids_gives_the_value_it_gave_before():
    for model in (_LM(with_first_ids=False), _Dense()):
        assert lab.probe_loss(model) == _loss(model, map_first_ids=False)


def test_the_probe_still_sees_the_weights_through_the_mapped_batch():
    model = _LM()
    before = lab.probe_loss(model)
    with torch.no_grad():
        model.emb.weight[3] += 0.5
    assert lab.probe_loss(model) != before


def test_the_probe_does_not_consume_the_global_random_state():
    # the saved probe and the reader's probe are made at different points of a run; neither may depend on it
    model = _LM()
    torch.manual_seed(5)
    a = lab.probe_loss(model)
    torch.manual_seed(99)
    assert lab.probe_loss(model) == a


def test_probe_loss_equals_team5_checkpoint_probe_once_that_maps_too():
    sys.path.append(str(LAB.parents[1] / "05-architecture" / "harness"))      # at the end: Team 5 has a train.py that must not shadow another
    kas = pytest.importorskip("week2.kas_v2")
    model = _LM()
    theirs = kas.checkpoint_probe(model)
    if not math.isfinite(theirs):
        pytest.skip("Team 5's checkpoint_probe does not map the batch to first ids yet (#2285 is not on main)")
    assert lab.probe_loss(model) == theirs
