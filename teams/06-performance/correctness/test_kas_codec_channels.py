"""TSAI's follow-up to #1167: the Q table takes the codec's channel count from the head, not a fixed 64.

kernels/kas_head (_common.cell_scores_t for kas_v10, stream.build_table for kas_stream) read C from the head's codec
(G is [256, C]; W_out is [d, C * 32]). Checked here, in float64 against a dense float64 reference that also takes C
from the codec (loss and the six gradients: h, W_out, beta, unigram, tok_u, tok_c):

  C = 64   the V2 codec itself (the reference is first checked against KASHead.forward)
  C = 48   a random G
  C = 256  the identity G (Q[256 p + b] = W_out[:, 32 b + p])

for kas_stream (fp64 path) and kas_v10 (fp64 path), softcap 15 and none, with ignored targets. A W_out whose width
is not C * 32 raises ValueError. The fp64 checks hold to 1e-12 (loss) and 1e-10 (gradients): kas_stream's per-token
weight used to be divided in fp32, which left about 3e-8 relative on the fp64 path (TSAI's float64 test).
CUDA only (kas_v10 needs Triton; both run on the same device here).
"""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

if not torch.cuda.is_available():
    pytest.skip("CUDA needed", allow_module_level=True)

from kernels.kas_head import stream                              # noqa: E402
from models.kas_v2 import KASCodec, KASHead                      # noqa: E402

PARAMS = ("W_out", "beta", "unigram", "tok_u", "tok_c")
V, D, MAXLEN = 301, 24, 32


def _head(C, seed=0):
    """A float64 KAS head whose codec has C channels: the V2 codec at C = 64, a random G at 48, the identity at 256."""
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    lengths = torch.randint(1, MAXLEN + 1, (V,), generator=g)
    lengths[:MAXLEN] = torch.arange(1, MAXLEN + 1)                # every length present
    rows = torch.randint(0, 256, (V, MAXLEN), generator=g, dtype=torch.int64).to(torch.uint8)
    head = KASHead(rows, lengths, D, KASCodec().cuda()).cuda().double().eval()
    with torch.no_grad():
        if C != 64:
            G = (torch.eye(256, dtype=torch.float64) if C == 256
                 else torch.randn(256, C, generator=g, dtype=torch.float64))
            head.codec.G = G.cuda()
            head.W_out = torch.nn.Parameter(torch.randn(D, C * 32, generator=g, dtype=torch.float64).cuda() * 0.2)
        else:
            head.W_out.mul_(4.0)                                  # logits large enough that the softcap bends
        head.beta.copy_(1.0 + 0.1 * torch.randn(33, generator=g, dtype=torch.float64))
        head.unigram.copy_(0.5 * torch.randn(V, generator=g, dtype=torch.float64))
        head.tok_u.copy_(0.3 * torch.randn(V, 64, generator=g, dtype=torch.float64))
    return head


def _inputs(n, seed):
    g = torch.Generator().manual_seed(seed)
    h = torch.randn(n, D, generator=g, dtype=torch.float64).cuda()
    y = torch.randint(0, V, (n,), generator=g)
    y[::5] = -100
    return h.requires_grad_(True), y.cuda()


def _dense_logits(head, h):
    """KASHead.forward with C taken from the codec (KASHead.forward itself fixes 64): eval mode, float64."""
    C = head.codec.G.shape[1]
    pos = (h @ head.W_out).reshape(-1, C, 32)
    byte = torch.einsum("ncp,bc->npb", pos, head.codec.G.to(h.dtype))
    scores = F.embedding_bag(head.indices, byte.flatten(1).t().contiguous(), head.offsets, mode="sum",
                             per_sample_weights=head.scales.to(h.dtype), include_last_offset=True).t()
    return scores * head.beta[head.lengths] + head.unigram + (h @ head.tok_c.t()) @ head.tok_u.t()


def _reference(head, pairs, softcap):
    total = 0.0
    for h, y, w in pairs:
        z = _dense_logits(head, h)
        z = softcap * torch.tanh(z / softcap) if softcap else z
        total = total + w * F.cross_entropy(z, y, ignore_index=-100, reduction="sum") / (y != -100).sum().clamp_min(1)
    return total


def _grads(head, hs, loss):
    for h in hs:
        h.grad = None
    head.zero_grad(set_to_none=True)
    loss.backward()
    return float(loss.detach()), {**{f"h{k}": h.grad.clone() for k, h in enumerate(hs)},
                                  **{p: getattr(head, p).grad.clone() for p in PARAMS}}


def _rel(a, b):
    return float((a - b).abs().max() / b.abs().max().clamp_min(1e-300))


def test_dense_reference_is_kashead_forward_at_64_channels():
    head = _head(64)
    h, _ = _inputs(37, 1)
    with torch.no_grad():
        assert _rel(_dense_logits(head, h), head(h)) <= 1e-13


def _run(version, softcap):
    if version == "v10":
        pytest.importorskip("triton")
        from kernels.kas_head import v10
        cfg = v10.Config(softcap=softcap, cell_dtype=torch.float64, chunk_n=16, seg=4, block_c=16)
        return lambda head, pairs: v10.kas_head_ce_multi(head, pairs, cfg=cfg)
    cfg = stream.Config(softcap=softcap, compute_dtype=torch.float64, vocab_chunk=97, compiled=False)
    return lambda head, pairs: stream.kas_head_ce_multi(head, pairs, cfg=cfg)


@pytest.mark.parametrize("softcap", [15.0, None])
@pytest.mark.parametrize("C", [64, 48, 256])
@pytest.mark.parametrize("version", ["stream", "v10"])
def test_channel_count_from_the_codec_fp64(version, C, softcap):
    """Main head + one MTP head (weights 1, 0.3), float64: the kernel's loss and six gradients equal the dense float64
    reference (loss 1e-12, gradients 1e-10) at every channel count."""
    head = _head(C)
    data = [_inputs(37, 1), _inputs(23, 2)]
    hs = [h for h, _ in data]
    pairs = [(h, y, w) for (h, y), w in zip(data, (1.0, 0.3))]
    ref_loss, ref = _grads(head, hs, _reference(head, pairs, softcap))
    loss, got = _grads(head, hs, _run(version, softcap)(head, pairs))
    assert abs(loss - ref_loss) <= 1e-12 * max(1.0, abs(ref_loss)), (loss, ref_loss)
    for k in ref:
        assert got[k].dtype == torch.float64, k
        assert _rel(got[k], ref[k]) <= 1e-10, (k, _rel(got[k], ref[k]))


@pytest.mark.parametrize("version", ["stream", "v10"])
def test_w_out_width_must_match_the_codec(version):
    head = _head(48)
    with torch.no_grad():
        head.W_out = torch.nn.Parameter(torch.randn(D, 64 * 32, dtype=torch.float64).cuda())   # 64 channels, codec 48
    h, y = _inputs(16, 3)
    with pytest.raises(ValueError, match="expected \\[d, 48 \\* 32\\]"):
        _run(version, 15.0)(head, [(h, y, 1.0)])
