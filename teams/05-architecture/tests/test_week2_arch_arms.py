"""Design task 4 arms (Team 4, Lab 5): n-gram memory, depth mix, shared MTP block, KAS dropout key.
Every arm is off unless configured; with the key absent the model equals today's baseline."""

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

TEAM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TEAM / "harness"))
sys.path.insert(0, str(TEAM / "tests"))
from week2.config import validate  # noqa: E402
from week2.model import LanguageModel  # noqa: E402
from week2.optim import uses_muon  # noqa: E402
from test_week2_model import fixture  # noqa: E402


def dense_model(seed=1234, **model_updates):
    """Team 5's tiny dense-head fixture (vocab 31, width 16, 2 layers) with extra model keys."""
    cfg, rows, lengths = fixture(mtp=bool(model_updates.get("mtp", False)))
    cfg["model"].update(model_updates)
    torch.manual_seed(seed)
    return cfg, rows, lengths, LanguageModel(cfg["model"], rows, lengths)


def kas_model(tmp, seed=1234, **model_updates):
    """The same fixture with the KAS v2 input and head (rows padded to 32 positions), as test_week2_kas_v2 does."""
    cfg, rows, lengths = fixture(mtp=bool(model_updates.get("mtp", False)))
    rows = np.pad(rows, ((0, 0), (0, 28)))
    count = len(rows)
    path = Path(tmp) / "counts.json"
    spec = {"tokenizer_sha256": "a" * 64, "vocab_size": count,
            "total": [1] * count, "special_ids": [0, 1], "eos_id": 0,
            "summary": {"tokens": count, "ids_seen": count, "ids_zero": 0, "special_ids_seen": 2, "docs": 1},
            "sources": {"fixture": {"sha256": "b" * 64, "bytes": count, "tokens": count, "docs": 1}}}
    path.write_text(json.dumps(spec))
    cfg["model"].update(head_mode="kas_v2", ke_max_pos=32, kas_prior={
        "path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "tokenizer_sha256": "a" * 64, "add_eos_per_document": False})
    cfg["optim"].update(name="muon", muon_lr=0.006)
    cfg["model"].update(model_updates)
    torch.manual_seed(seed)
    return cfg, rows, lengths, LanguageModel(cfg["model"], rows, lengths)


def ids_and_valid(batch=2, length=8, vocab=31, seed=0):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, vocab, (batch, length), generator=g)
    return ids, torch.ones_like(ids, dtype=torch.bool)


def copy_shared_state(src, dst):
    """Load every tensor of src into dst (strict=False: dst may have extra modules). Returns the missing keys."""
    result = dst.load_state_dict(src.state_dict(), strict=False)
    assert not result.unexpected_keys, result.unexpected_keys
    return result.missing_keys


class KasDropoutKeyTests(unittest.TestCase):
    def test_default_is_today_s_value(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, _, _, model = kas_model(tmp)
        self.assertEqual(model.head.tok_dropout, 0.05)

    def test_key_sets_the_head_rate(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, _, _, model = kas_model(tmp, kas_tok_dropout=0.1)
        self.assertEqual(model.head.tok_dropout, 0.1)

    def test_zero_rate_draws_no_mask_and_matches_eval(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, _, _, model = kas_model(tmp, kas_tok_dropout=0.0)
        ids, valid = ids_and_valid()
        model.eval()
        expected = model(ids, valid)
        model.train()
        before = torch.random.get_rng_state()
        actual = model(ids, valid)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()), "p = 0 must consume no RNG")
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_validate_accepts_rates_and_rejects_bad_ones(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg, _, _, _ = kas_model(tmp)
        for rate in (0, 0.05, 0.1):
            cfg["model"]["kas_tok_dropout"] = rate
            self.assertFalse(any("kas_tok_dropout" in e for e in validate(cfg)), rate)
        for bad in (-0.1, 1.0, "5%"):
            cfg["model"]["kas_tok_dropout"] = bad
            self.assertTrue(any("kas_tok_dropout" in e for e in validate(cfg)), bad)
        dense, _, _, _ = dense_model()
        dense["model"]["kas_tok_dropout"] = 0.05
        self.assertTrue(any("kas_tok_dropout" in e for e in validate(dense)))


if __name__ == "__main__":
    unittest.main()
