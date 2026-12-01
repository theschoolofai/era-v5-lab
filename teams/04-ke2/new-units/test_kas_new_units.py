"""Checks for kas_new_units.py on a small KAS model (Team 5's smoke arm, random weights, CPU).

1. Extending the vocabulary leaves every existing id's input row and logit unchanged.
2. A new unit with the same bytes as an existing token gets the same input row and the same score
   as that token once the learned per-unit values (unigram, correction) are 0.
3. A new unit's score equals the KAS formula computed independently from the codec.
4. The batched probe gives the same ranks as one prompt at a time.

    python -m pytest teams/04-ke2/new-units/test_kas_new_units.py -q
"""
from pathlib import Path

import numpy as np
import torch

import kas_new_units as K

TEAMS = Path(__file__).resolve().parents[2]
ARM = TEAMS / "05-architecture" / "configs" / "arms" / "kas_v2_smoke.yaml"
TABLE = TEAMS / "04-ke2" / "results" / "tables" / "p1536-s0" / "raw_table_P32.npz"


def small_model():
    torch.manual_seed(0)
    rows, lengths, _ = K.load_table(TABLE)
    cfg = K.load_config(ARM)
    model = K.LanguageModel(cfg["model"], rows, lengths).eval()
    with torch.no_grad():  # random but non-trivial learned values
        model.head.beta.uniform_(0.5, 1.5)
        model.head.unigram.normal_()
        model.head.tok_u.normal_()
    return model, rows, lengths


def token_bytes(rows, lengths, i):
    return rows[i, :int(lengths[i])].tobytes()


def test_existing_ids_unchanged_and_duplicate_matches():
    model, rows, lengths = small_model()
    ids = torch.tensor([[5, 300, 7000, 130000, 42, 99]])
    valid = torch.ones_like(ids, dtype=torch.bool)
    with torch.no_grad():
        before = model(ids, valid)
        emb_before = model.embedding(ids)
    dup = [token_bytes(rows, lengths, i) for i in (300, 7000)]
    new = K.extend_vocab(model, dup + [b" zqxjv_unseen"])
    with torch.no_grad():
        after = model(ids, valid)
        emb_after = model.embedding(ids)
    v0 = len(rows)
    assert torch.equal(emb_before, emb_after)
    assert torch.equal(before, after[..., :v0])
    with torch.no_grad():
        model.head.unigram.zero_()
        model.head.tok_u.zero_()
        logits = model(ids, valid)[0, -1]
        e = model.embedding(torch.tensor([[300, new[0], 7000, new[1]]]))[0]
    assert torch.equal(e[0], e[1]) and torch.equal(e[2], e[3])
    assert torch.allclose(logits[new[0]], logits[300], rtol=0, atol=1e-6)
    assert torch.allclose(logits[new[1]], logits[7000], rtol=0, atol=1e-6)


def test_new_score_matches_codec_formula():
    model, rows, lengths = small_model()
    units = [b" desalination", "ಕನ್ನಡ".encode(), b" getUserName"]
    new = K.extend_vocab(model, units)
    ids = torch.tensor([[11, 12, 13]])
    with torch.no_grad():
        h = model.hidden(ids, torch.ones_like(ids, dtype=torch.bool))[0, -1].double()
        logits = model(ids, torch.ones_like(ids, dtype=torch.bool))[0, -1].double()
        head = model.head
        r, l = K.unit_rows(units)
        pos = head.codec.positions(torch.from_numpy(r), torch.from_numpy(l))  # [n, 64, 32]
        position_scores = (h.to(head.W_out.dtype) @ head.W_out).double().reshape(64, 32)
        expected = (pos * position_scores).sum((1, 2)) * head.beta[torch.from_numpy(l)].double()
    assert torch.allclose(logits[new], expected, rtol=1e-5, atol=1e-5)


def test_batched_probe_equals_one_at_a_time():
    model, rows, lengths = small_model()
    units = [b" alpha_unit_one", b" beta_unit_two", b" gamma_unit_three", b" delta_unit_four", b" epsilon_unit_5"]
    new = K.extend_vocab(model, units)
    prefix, suffix = [40, 41, 42], [43]
    batched, _ = K.probe(model, new, None, prefix, suffix, "cpu", batch=3)
    single, _ = K.probe(model, new, None, prefix, suffix, "cpu", batch=1)
    assert batched == single


def test_loads_units_checkpoint_with_tok_keep(tmp_path):
    model, rows, lengths = small_model()
    state = model.state_dict()
    keep = (torch.arange(len(rows)) % 3 != 0).float()[:, None]
    plain = dict(state, **{"head.tok_u": state["head.tok_u"] * keep})
    torch.save({"model": plain}, tmp_path / "plain.pt")
    torch.save({"model": dict(state, **{"head.tok_keep": keep})}, tmp_path / "units.pt")
    cfg = K.load_config(ARM)
    a, _ = K.build(cfg, rows, lengths, tmp_path / "plain.pt", "cpu")
    b, report = K.build(cfg, rows, lengths, tmp_path / "units.pt", "cpu")
    ids = torch.tensor([[5, 300, 7000, 42]])
    valid = torch.ones_like(ids, dtype=torch.bool)
    with torch.no_grad():
        assert torch.equal(a(ids, valid), b(ids, valid))
    assert report["tok_keep_folded"]["rows"] == len(rows)


def test_rejects_long_units():
    model, _, _ = small_model()
    try:
        K.extend_vocab(model, [b"x" * 33])
    except ValueError:
        return
    raise AssertionError("a 33-byte unit must be rejected")
