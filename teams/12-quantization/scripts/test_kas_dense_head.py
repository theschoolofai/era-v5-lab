"""The dense export of Team 6's production KAS head is exact in eval mode (CPU, small head; needs torch).

Run from teams/12-quantization:  python -m pytest -q scripts/test_kas_dense_head.py
"""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "06-performance")]
from kas_dense_head import dense_head, size_table  # noqa: E402
from head_v5.embedding_head import KASCodec, KASHead  # noqa: E402

V, WIDTH, CAP = 3000, 64, 15.0


def trained_like_head(seed=0):
    """A KAS head with random rows and non-trivial parameters (beta, unigram, tok_u away from their init)."""
    g = torch.Generator().manual_seed(seed)
    rows = torch.randint(0, 256, (V, 32), dtype=torch.uint8, generator=g)
    lengths = torch.randint(1, 33, (V,), generator=g)
    head = KASHead(rows, lengths, WIDTH, KASCodec.onehot8192(), tok_dropout=0.05)
    with torch.no_grad():
        head.beta.copy_(torch.rand(head.beta.shape, generator=g) + 0.5)
        head.unigram.copy_(torch.randn(V, generator=g))
        head.tok_u.copy_(torch.randn(head.tok_u.shape, generator=g) * 0.1)
    return head


def test_dense_head_gives_the_heads_logits():
    head = trained_like_head()
    W, b = dense_head(head, chunk=16)
    assert W.shape == (V, WIDTH) and b.shape == (V,)
    h = torch.randn(40, WIDTH, generator=torch.Generator().manual_seed(1))
    head.eval()
    with torch.no_grad():
        want = head(h)
    got = h @ W.t() + b
    assert torch.allclose(got, want, atol=1e-4, rtol=1e-5), (got - want).abs().max()
    capped = lambda z: CAP * torch.tanh(z / CAP)                       # the softcap of training and eval
    assert (capped(got) - capped(want)).abs().max() < 1e-4
    assert torch.equal(got.argmax(-1), want.argmax(-1))


def test_export_restores_the_training_mode_and_ignores_row_dropout():
    head = trained_like_head().train()
    W1, b1 = dense_head(head)
    assert head.training                                               # mode restored
    with head.step(torch.Generator().manual_seed(3)):                  # a dropout mask exists in training only
        pass
    W2, b2 = dense_head(head)
    assert torch.equal(W1, W2) and torch.equal(b1, b2)                 # the export is the eval-mode head


def test_bias_is_the_unigram():
    head = trained_like_head()
    _, b = dense_head(head)
    assert torch.allclose(b, head.unigram.detach().float(), atol=1e-6)


def test_size_of_the_indic3_dense_head():
    t = size_table(1288064, 4096)
    assert t["parameters"] == 5_275_910_144
    assert t["BF16"] == pytest.approx(9.83, abs=0.01) and t["Q8_0"] == pytest.approx(5.22, abs=0.01)
