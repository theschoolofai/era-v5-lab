"""CPU tests of measure_gguf_gap.py's scoring (no GGUF, no llama-cpp-python): python -m pytest teams/12-quantization/scripts/test_measure_gguf_gap.py -v"""
import math, sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import measure_gguf_gap as mg  # noqa: E402


def logits(seed, T=6, V=11):
    return torch.randn(T, V, generator=torch.Generator().manual_seed(seed))


def test_a_model_against_itself_has_no_gap_and_full_agreement():
    a, y = logits(0), torch.arange(6) % 11
    s = mg.score_window(a, a.clone(), y)
    assert s['nll_native'] == pytest.approx(s['nll_other']) and s['same_top1'] == 6 and s['kl'] == pytest.approx(0, abs=1e-5) and s['n'] == 6


def test_nll_is_the_log_loss_of_the_next_token():
    a = torch.log(torch.tensor([[0.5, 0.25, 0.25]]))
    s = mg.score_window(a, a, torch.tensor([1]))
    assert s['nll_native'] == pytest.approx(-math.log(0.25))


def test_a_different_model_costs_nats_and_kl_and_can_flip_top1():
    a = torch.tensor([[3.0, 0.0, 0.0]] * 4); b = torch.tensor([[0.0, 3.0, 0.0]] * 4)
    s = mg.score_window(a, b, torch.zeros(4, dtype=torch.long))
    assert s['nll_other'] > s['nll_native'] and s['same_top1'] == 0 and s['kl'] > 0


def test_bits_per_byte_converts_nats_per_byte_to_bits():
    assert mg.bits_per_byte(math.log(2) * 8, 4) == pytest.approx(2.0)


def test_a_constant_shift_of_all_logits_changes_nothing():
    a, y = logits(1), torch.arange(6) % 11
    s = mg.score_window(a, a + 7.5, y)
    assert s['nll_native'] == pytest.approx(s['nll_other'], abs=1e-4) and s['same_top1'] == 6


def test_a_bias_shift_is_what_the_gap_is_made_of():
    a, y = logits(2, T=40), torch.randint(0, 11, (40,), generator=torch.Generator().manual_seed(3))
    b = torch.linspace(-2, 2, 11)
    full = mg.score_window(a + b, a + b, y); dropped = mg.score_window(a + b, a, y)
    assert full['nll_other'] == pytest.approx(full['nll_native']) and dropped['kl'] > 0
