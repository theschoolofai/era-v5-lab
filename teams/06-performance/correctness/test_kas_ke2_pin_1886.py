"""Issue #1886: refuse embedding=ke2 + head_mode=kas_v2 when default tokenizer pins differ."""
from __future__ import annotations

import pytest
import torch

from dataio.tokenizer import SHA256 as KE2_DEFAULT_PIN
from models.config import ModelConfig
from models.gpt import GPT
from models.kas_v2 import TOKENIZER_SHA as KAS_PIN


SMALL = dict(n_layer=1, n_embd=32, n_head=2, block_size=8, vocab_size=64, ke_max_pos=32,
             embedding="ke2", head_mode="kas_v2", kas_prior=False, tie_embeddings=False)


def _table(vocab=64, width=32, seed=1886):
    g = torch.Generator().manual_seed(seed)
    rows = torch.randint(0, 256, (vocab, width), dtype=torch.uint8, generator=g)
    lengths = torch.randint(1, width + 1, (vocab,), generator=g)
    return rows, lengths


def test_default_ke2_and_kas_pins_differ():
    """Document the pins Avnish measured; the gate depends on this mismatch."""
    assert KE2_DEFAULT_PIN != KAS_PIN
    assert KE2_DEFAULT_PIN.startswith("01d968a7")
    assert KAS_PIN.startswith("e6b93a93")


def test_default_ke2_plus_kas_v2_is_refused():
    cfg = ModelConfig(**SMALL)
    with pytest.raises(ValueError, match=r"shared tokenizer/byte-table pin"):
        GPT(cfg)


def test_only_one_custom_table_is_refused():
    rows, lengths = _table()
    cfg = ModelConfig(**SMALL)
    with pytest.raises(ValueError, match=r"both token_bytes and head_bytes"):
        GPT(cfg, token_bytes=(rows, lengths), head_bytes=None)
    with pytest.raises(ValueError, match=r"both token_bytes and head_bytes"):
        GPT(cfg, token_bytes=None, head_bytes=(rows, lengths))


def test_matching_custom_tables_construct():
    rows, lengths = _table()
    cfg = ModelConfig(**SMALL)
    model = GPT(cfg, token_bytes=(rows, lengths), head_bytes=(rows, lengths))
    assert model.cfg.embedding == "ke2"
    assert model.cfg.head_mode == "kas_v2"


def test_legacy_kas_only_and_ke2_only_still_ok():
    rows, lengths = _table()
    kas = GPT(ModelConfig(**{**SMALL, "embedding": "table", "head_mode": "kas_v2"}),
              head_bytes=(rows, lengths))
    assert kas.cfg.head_mode == "kas_v2"
    ke2 = GPT(ModelConfig(**{**SMALL, "embedding": "ke2", "head_mode": "dense"}),
              token_bytes=(rows, lengths))
    assert ke2.cfg.embedding == "ke2"


def test_two_different_custom_tables_are_refused():
    cfg = ModelConfig(**SMALL)
    rows, lengths = _table()
    other, other_lengths = _table(seed=1887)
    with pytest.raises(ValueError, match=r"different byte tables"):
        GPT(cfg, token_bytes=(rows, lengths), head_bytes=(other, other_lengths))
    changed = rows.clone()
    changed[5, 0] ^= 1      # one byte of one token
    with pytest.raises(ValueError, match=r"different byte tables"):
        GPT(cfg, token_bytes=(rows, lengths), head_bytes=(changed, lengths))


def test_same_table_with_other_padding_or_width_constructs():
    rows, lengths = _table()
    lengths = lengths.clamp(max=16)
    padded = torch.where(torch.arange(32) < lengths.unsqueeze(1), rows, 0).to(torch.uint8)
    GPT(ModelConfig(**SMALL), token_bytes=(rows, lengths), head_bytes=(padded, lengths.int()))
    GPT(ModelConfig(**{**SMALL, "ke_max_pos": 16}), token_bytes=(rows[:, :16], lengths), head_bytes=(padded, lengths))
