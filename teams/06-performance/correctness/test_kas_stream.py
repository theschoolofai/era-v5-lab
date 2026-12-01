"""kernels/kas_head/stream.py (K2 + K3): the streamed KAS head + softcapped CE against the head's own forward and a plain
CE, in fp32 on CPU: loss and every head and input gradient; one table build for the main head + 3 MTP heads; equal to
the sum of the four single-head losses; ignored labels; the vocabulary-dropout mask passed in; bit-equal on a rerun.
TSAI's kernel checklist on #1167: fp64 gradcheck on small odd shapes with the softcap active (and a broken backward it
must catch), edge cases, bad targets rejected (F1), and bit-equal loss and gradients across two separate processes."""
import hashlib
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

PERF = Path(__file__).resolve().parents[1]
for p in (PERF, PERF.parent / "04-ke2/handoff/kas_v2_fold"):
    sys.path.insert(0, str(p))
from kernels.kas_head import stream  # noqa: E402
from kas_fold import fold_kas_head  # noqa: E402
from models.kas_v2 import KASCodec, KASHead, load_kas_table  # noqa: E402

PARAMS = ("W_out", "beta", "unigram", "tok_u", "tok_c")
D, N = 16, 40


@pytest.fixture(scope="module")
def head():
    torch.manual_seed(0)
    rows, lengths = load_kas_table(131072)
    hd = KASHead(rows, lengths, D, KASCodec())
    with torch.no_grad():                      # non-trivial beta and unigram so their gradients are checked
        hd.beta.uniform_(0.5, 1.5)
        hd.unigram.normal_(0, 0.5)
    return hd


def reference(head, items, cap, keep=None):
    total = 0
    for h, y, wt in items:
        if keep is not None:                   # Team 4's fold with the same mask (#1069)
            W, b = fold_kas_head(head, keep)
            z = h @ W.t() + b
        else:
            z = head(h)
        if cap:
            z = cap * torch.tanh(z / cap)
        total = total + wt * F.cross_entropy(z, y, ignore_index=-100)
    return total


def grads(loss, head, hs):
    names = [*PARAMS]
    ts = [getattr(head, k) for k in names] + list(hs)
    return torch.autograd.grad(loss, ts)


def inputs(seed, n=N, depths=1):
    g = torch.Generator().manual_seed(seed)
    return [(torch.randn(n, D, generator=g).requires_grad_(True), torch.randint(0, 131072, (n,), generator=g), w)
            for w in [1.0] + [0.3] * (depths - 1)]


def close(a, b):
    """max|g - g_ref| / max|g_ref| (the bench's grad_rel) per tensor, against a limit set by the dtype: 256 ulp
    (3.1e-5 in fp32). Summation order alone gives ~3e-6 in fp32 on CUDA and 1.08e-5 on CPU (torch 2.9.1)."""
    for x, r in zip(a, b):
        rel = float((x - r).abs().max() / r.abs().max())
        assert rel <= 256 * torch.finfo(r.dtype).eps, (rel, r.dtype)


@pytest.mark.parametrize("cap", [15.0, None])
def test_single_head_matches_reference(head, cap):
    head.eval()
    items = inputs(1)
    cfg = stream.Config(softcap=cap, compute_dtype=torch.float32, vocab_chunk=10000)   # uneven last chunk
    loss = stream.kas_head_ce(head, items[0][0], items[0][1], cfg)
    ref = reference(head, items, cap)
    assert float(loss.detach()) == pytest.approx(float(ref), rel=1e-6)
    close(grads(loss, head, [items[0][0]]), grads(ref, head, [items[0][0]]))


def test_main_plus_three_mtp_heads_share_one_table_build(head):
    head.eval()
    items = inputs(2, depths=4)
    items[2][1][:5] = -100                     # ignored labels in one MTP depth
    cfg = stream.Config(softcap=15.0, compute_dtype=torch.float32, vocab_chunk=32768)
    before = stream.TABLE_BUILDS
    loss = stream.kas_head_ce_multi(head, items, cfg)
    assert stream.TABLE_BUILDS - before == 1
    single = sum(wt * float(stream.kas_head_ce(head, h, y, cfg)) for h, y, wt in items)
    assert float(loss.detach()) == pytest.approx(single, rel=1e-6)
    ref = reference(head, items, 15.0)
    assert float(loss.detach()) == pytest.approx(float(ref), rel=1e-6)
    hs = [h for h, _, _ in items]
    close(grads(loss, head, hs), grads(ref, head, hs))


def test_dropout_mask_passed_in_matches_the_head(head):
    head.train()
    items = inputs(3)
    keep = torch.rand(131072, 1, generator=torch.Generator().manual_seed(7)) >= head.tok_dropout
    cfg = stream.Config(softcap=15.0, compute_dtype=torch.float32, vocab_chunk=65536)
    loss = stream.kas_head_ce(head, items[0][0], items[0][1], cfg, keep=keep)
    ref = reference(head, items, 15.0, keep=keep)
    head.eval()
    assert float(loss.detach()) == pytest.approx(float(ref), rel=1e-6)
    close(grads(loss, head, [items[0][0]]), grads(ref, head, [items[0][0]]))


def test_rerun_is_bit_equal(head):
    head.eval()
    items = inputs(4)
    cfg = stream.Config(softcap=15.0, compute_dtype=torch.float32, vocab_chunk=20000)
    out = []
    for _ in range(2):
        loss = stream.kas_head_ce(head, items[0][0], items[0][1], cfg)
        out.append([loss.detach()] + list(grads(loss, head, [items[0][0]])))
    assert all(torch.equal(a, b) for a, b in zip(*out))


def test_gradient_coverage_every_head_parameter(head):
    """Lab rule 6: after one forward + backward every trainable head parameter has a non-zero gradient, streamed or
    not (the reference path is the head's own forward); the two lists are equal (empty)."""
    head.eval()
    items = inputs(5)
    cfg = stream.Config(softcap=15.0, compute_dtype=torch.float32)
    missing = {}
    for name, loss in (("stream", stream.kas_head_ce(head, items[0][0], items[0][1], cfg)),
                       ("reference", reference(head, items, 15.0))):
        g = torch.autograd.grad(loss, [p for p in head.parameters() if p.requires_grad], allow_unused=True)
        names = [n for n, p in head.named_parameters() if p.requires_grad]
        missing[name] = [n for n, x in zip(names, g) if x is None or not bool(x.abs().sum())]
    assert missing == {"stream": [], "reference": []}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the compiled bf16 path runs on CUDA")
def test_compiled_bf16_on_cuda_meets_tsai_gates():
    """The bench path (bf16 GEMMs, torch.compile tails) against the fp32 eager stream: loss 1e-4, grads 3e-2 rel."""
    torch.manual_seed(0)
    rows, lengths = load_kas_table(131072)
    hd = KASHead(rows, lengths, 256, KASCodec()).cuda().eval()
    codec = hd.codec.cuda()
    object.__setattr__(hd, "codec", codec)
    g = torch.Generator().manual_seed(9)
    h = torch.randn(1024, 256, generator=g).cuda().requires_grad_(True)
    y = torch.randint(0, 131072, (1024,), generator=g).cuda()
    out = {}
    for name, cfg in (("bf16", stream.Config()), ("fp32", stream.Config(compute_dtype=torch.float32, compiled=False))):
        loss = stream.kas_head_ce(hd, h, y, cfg)
        out[name] = [loss.detach()] + list(torch.autograd.grad(loss, [getattr(hd, k) for k in PARAMS] + [h]))
    assert abs(float(out["bf16"][0] - out["fp32"][0])) <= 1e-4
    for a, r in zip(out["bf16"][1:], out["fp32"][1:]):
        assert float((a - r).abs().max() / r.abs().max()) <= 3e-2


def _small_odd_fp64_head(V=37, d=19, seed=11):
    """Tiny odd-shaped KASHead in fp64 for finite-difference torch.autograd.gradcheck."""
    g = torch.Generator().manual_seed(seed)
    rows = torch.randint(0, 256, (V, 32), generator=g, dtype=torch.uint8)
    lengths = torch.randint(1, 33, (V,), generator=g, dtype=torch.int64)
    torch.manual_seed(seed)
    hd = KASHead(rows, lengths, d, KASCodec()).double().eval()
    with torch.no_grad():
        hd.W_out.mul_(30.0)                    # logits up to |z| ~ 10, so the softcap (15) is far from linear
        hd.beta.uniform_(0.5, 1.5)
        hd.unigram.normal_(0, 0.5)
    return hd


def _gradcheck_stream(cap, **tol):
    """fp64 gradcheck of stream.kas_head_ce on V=23, N=11, d=5, chunk=7 (partial last chunk, one ignored target),
    over h and all five head parameters."""
    V, n, d = 23, 11, 5
    hd = _small_odd_fp64_head(V=V, d=d)
    g = torch.Generator().manual_seed(13)
    h = torch.randn(n, d, generator=g, dtype=torch.float64, requires_grad=True)
    y = torch.randint(0, V, (n,), generator=g)
    y[0] = -100                                # include an ignored token inside the odd batch
    cfg = stream.Config(softcap=cap, compute_dtype=torch.float64, vocab_chunk=7, compiled=False)

    def fn(h_in, W_out, beta, unigram, tok_u, tok_c):
        # Rebind parameters functionally for gradcheck without mutating leaf history
        old = {k: getattr(hd, k) for k in PARAMS}
        try:
            for k, val in zip(PARAMS, (W_out, beta, unigram, tok_u, tok_c)):
                object.__setattr__(hd, k, val)
            return stream.kas_head_ce(hd, h_in, y, cfg)
        finally:
            for k, val in old.items():
                object.__setattr__(hd, k, val)

    inputs_fp64 = (h, hd.W_out.detach().requires_grad_(True), hd.beta.detach().requires_grad_(True),
                   hd.unigram.detach().requires_grad_(True), hd.tok_u.detach().requires_grad_(True),
                   hd.tok_c.detach().requires_grad_(True))
    with torch.no_grad():
        assert float(hd(h).abs().max()) > 5.0   # the softcap's derivative 1 - tanh^2 is well below 1 here
    return torch.autograd.gradcheck(fn, inputs_fp64, raise_exception=False, **tol)


@pytest.mark.parametrize("cap,fast", [(15.0, False), (None, True)])
def test_gradcheck_fp64_small_odd_shapes(cap, fast):
    """TSAI checklist #2: finite-difference torch.autograd.gradcheck in fp64, tolerances tighter than gradcheck's
    defaults; the full Jacobian with the softcap on, the fast (random projection) check without it."""
    assert _gradcheck_stream(cap, atol=1e-8, rtol=1e-6, fast_mode=fast)


def test_gradcheck_catches_a_missing_softcap_derivative(monkeypatch):
    """The gradcheck above must fail on a backward that drops softcap' = 1 - tanh^2 (it passed at |z| ~ 1)."""
    def broken(z, unigram, lse, y_local, inside, gw, cap, out_dtype):
        z = z + unigram
        p = torch.exp(torch.tanh(z / cap) * cap - lse[:, None])
        onehot = (torch.arange(z.shape[1], device=z.device)[None, :] == y_local[:, None]) & inside[:, None]
        p = (p - onehot.to(p.dtype)) * gw[:, None]
        return p.to(out_dtype), p.sum(0)
    monkeypatch.setattr(stream, "_bwd_tail", broken)
    monkeypatch.setattr(stream, "_TAILS", {})
    assert not _gradcheck_stream(15.0, atol=1e-8, rtol=1e-6, fast_mode=True)


@pytest.mark.parametrize("bad", [-1, -2, 131072, 500000])
def test_bad_targets_are_rejected(head, bad):
    """TSAI F1: a target that is neither ignore_index nor in [0, V) raises, not counted as a target-less token."""
    y = torch.randint(0, 131072, (9,), generator=torch.Generator().manual_seed(25))
    y[4] = bad
    with pytest.raises(ValueError, match="targets must be"):
        stream.kas_head_ce(head, torch.randn(9, D), y, stream.Config(compute_dtype=torch.float32, compiled=False))
    y[4] = -100                                # ignore_index stays allowed
    stream.kas_head_ce(head, torch.randn(9, D), y, stream.Config(compute_dtype=torch.float32, compiled=False))


def test_edge_all_targets_ignored(head):
    """TSAI checklist #3a: all targets = -100 -> exact zero loss, exact zero finite grads (no NaN/Inf)."""
    head.eval()
    h = torch.randn(17, D, generator=torch.Generator().manual_seed(21)).requires_grad_(True)
    y = torch.full((17,), -100, dtype=torch.long)
    cfg = stream.Config(softcap=15.0, compute_dtype=torch.float32, vocab_chunk=10000)
    loss = stream.kas_head_ce(head, h, y, cfg)
    assert float(loss.detach()) == 0.0
    gs = grads(loss, head, [h])
    for t in gs:
        assert torch.isfinite(t).all() and float(t.abs().max()) == 0.0


def test_edge_n_below_one_tile(head):
    """TSAI checklist #3b: N below one tile (N=7 < 64) matches reference loss and all grads."""
    head.eval()
    items = inputs(22, n=7)
    cfg = stream.Config(softcap=15.0, compute_dtype=torch.float32, vocab_chunk=10000)
    loss = stream.kas_head_ce(head, items[0][0], items[0][1], cfg)
    ref = reference(head, items, 15.0)
    assert float(loss.detach()) == pytest.approx(float(ref), rel=1e-6)
    close(grads(loss, head, [items[0][0]]), grads(ref, head, [items[0][0]]))


def test_edge_whole_dropped_tile(head):
    """TSAI checklist #3c: (a) a whole 64-token tile ignored (-100), and (b) a whole vocab chunk dropped by keep."""
    # (a) Whole token tile [0:64] ignored, [64:128] valid
    head.eval()
    items = inputs(23, n=128)
    items[0][1][:64] = -100
    cfg = stream.Config(softcap=15.0, compute_dtype=torch.float32, vocab_chunk=10000)
    loss = stream.kas_head_ce(head, items[0][0], items[0][1], cfg)
    ref = reference(head, items, 15.0)
    assert float(loss.detach()) == pytest.approx(float(ref), rel=1e-6)
    close(grads(loss, head, [items[0][0]]), grads(ref, head, [items[0][0]]))

    # (b) Whole vocab chunk [10000:20000] dropped by keep mask under train()
    head.train()
    items2 = inputs(24, n=32)
    keep = torch.ones(131072, 1, dtype=torch.bool)
    keep[10000:20000] = False
    loss2 = stream.kas_head_ce(head, items2[0][0], items2[0][1], cfg, keep=keep)
    ref2 = reference(head, items2, 15.0, keep=keep)
    head.eval()
    assert float(loss2.detach()) == pytest.approx(float(ref2), rel=1e-6)
    close(grads(loss2, head, [items2[0][0]]), grads(ref2, head, [items2[0][0]]))


def test_determinism_across_two_processes():
    """TSAI checklist #4: two separate Python processes produce bit-identical loss and all 6 gradients."""
    snippet = f"""
import hashlib, sys, torch
sys.path.insert(0, {str(PERF)!r})
from kernels.kas_head import stream
from models.kas_v2 import KASCodec, KASHead, load_kas_table

dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)
rows, lengths = load_kas_table(131072)
hd = KASHead(rows, lengths, 32, KASCodec()).to(dev).eval()
if dev == "cuda":
    object.__setattr__(hd, "codec", hd.codec.cuda())
with torch.no_grad():
    hd.beta.uniform_(0.5, 1.5)
    hd.unigram.normal_(0, 0.5)
g = torch.Generator().manual_seed(31)
h = torch.randn(64, 32, generator=g).to(dev).requires_grad_(True)
y = torch.randint(0, 131072, (64,), generator=g).to(dev)
cfg = stream.Config(softcap=15.0, compute_dtype=torch.bfloat16 if dev == "cuda" else torch.float32,
                    vocab_chunk=16384, compiled=(dev == "cuda"))
loss = stream.kas_head_ce(hd, h, y, cfg)
names = ("W_out", "beta", "unigram", "tok_u", "tok_c")
gs = torch.autograd.grad(loss, [getattr(hd, k) for k in names] + [h])
digests = [hashlib.sha256(t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()
           for t in (loss, *gs)]
print(dev, " ".join(digests))
"""
    outs = [subprocess.check_output([sys.executable, "-c", snippet], text=True).strip() for _ in range(2)]
    assert outs[0] == outs[1], f"Cross-process mismatch:\n  proc1: {outs[0]}\n  proc2: {outs[1]}"
