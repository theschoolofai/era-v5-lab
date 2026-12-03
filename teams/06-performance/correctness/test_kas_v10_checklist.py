"""TSAI's kernel checklist (#1167 review) for kas_v10 (kernels/kas_head/v10.py). kas_stream's are in test_kas_stream.py.

  2  fp64         torch.autograd.gradcheck in float64 on small odd shapes (V 301, d 24, N 37 and 23: partial vocab and
                  token tiles, several token chunks, cells split into items; ignored targets; row lengths 1-32, so
                  every beta and position is used; one head and two in one pass). h is scaled so the pre-cap logits
                  reach |a| >= 10 at softcap 15 (phi' = 1 - tanh^2(a / 15) down to ~0.66) and |a| >= 35 at softcap 50
                  (the online path; phi' down to ~0.64); also no softcap. Fast mode (a random projection v^T J u)
                  over every input; the full Jacobian over h, beta and unigram at softcap 15; train mode with a keep
                  mask; and a check that a 1e-4 error in one gradient makes gradcheck fail. Plus the float64 loss and
                  gradients against float64 autograd of the gather head.
  3  edge cases   every target ignored (loss 0, every gradient exactly 0); N below one tile (1, 5, 37); a whole dropped
                  vocab tile (keep mask); a whole token tile of ignored targets; against the fp32 reference.
  4  determinism  two separate Python processes give the same sha256 for the loss and every gradient.
  F1 targets      -1 and V (not ignore_index): ValueError with Config(check_targets=True); a device-side assert by
                  default (in a subprocess, which must exit non-zero).
  F7 cache        the metadata cached on the head is rebuilt after the byte table is written in place.
  review          no NaN from masked token columns (no softcap, unigram 100, a partial token tile); N = 0 gives loss 0
                  and zero gradients; a negative softcap is rejected.
  5  hashes       the sha256 of the files under test, printed for the CUDA run log.
CUDA + Triton only. jobs/kas_head_checklist.py repeats 4 and F1 at TSAI's shape (V 131,072, d 4096, N 8191 / 8193).
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("triton")
if not torch.cuda.is_available():
    pytest.skip("CUDA needed", allow_module_level=True)

from kernels.kas_head import v10                                 # noqa: E402
from kernels.kas_head._common import reference_ce, vocab_meta    # noqa: E402
from models.kas_v2 import KASCodec, KASHead                      # noqa: E402

PERF = Path(__file__).resolve().parents[1]
PARAMS = ("W_out", "beta", "unigram", "tok_u", "tok_c")
DTYPES = {"fp64": torch.float64, "fp32": torch.float32, "bf16": torch.bfloat16}


def _head(V, D, seed=0, dtype=torch.float32, maxlen=32):
    """A small KAS head with row lengths 1..maxlen (32: every beta_L and every byte position is used)."""
    torch.manual_seed(seed)                      # KASHead draws W_out and tok_c from the global RNG
    g = torch.Generator().manual_seed(seed)
    lengths = torch.randint(1, maxlen + 1, (V,), generator=g)
    lengths[:maxlen] = torch.arange(1, maxlen + 1)           # every length present
    rows = torch.randint(0, 256, (V, maxlen), generator=g, dtype=torch.int64).to(torch.uint8)
    head = KASHead(rows, lengths, D, KASCodec().cuda()).cuda()
    with torch.no_grad():
        head.beta.copy_(1.0 + 0.1 * torch.randn(33, generator=g))
        head.unigram.copy_(0.5 * torch.randn(V, generator=g))
        head.tok_u.copy_(0.3 * torch.randn(V, 64, generator=g))
    return head.to(dtype).eval()


def _inputs(V, D, N, seed=1, dtype=torch.float32, ignore_every=5, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    h = (scale * torch.randn(N, D, generator=g, dtype=torch.float64)).to(dtype).cuda()
    y = torch.randint(0, V, (N,), generator=g)
    if ignore_every:
        y[::ignore_every] = -100
    return h, y.cuda()


def _cfg(softcap, precision, **kw):
    small = dict(chunk_n=16, seg=4, block_c=16) if precision == "fp64" else {}   # several chunks, split cells
    return v10.Config(softcap=softcap, cell_dtype=DTYPES[precision], **{**small, **kw})


def _loss(head, pairs, cfg, keep=None):
    return v10.kas_head_ce_multi(head, pairs, cfg=cfg, keep=keep)


def _rel(a, b):
    return float((a.double() - b.double()).abs().max() / b.double().abs().max().clamp_min(1e-30))


# ------------------------------------------------------------------------------ 2: fp64 gradcheck and exact values

V64, D64 = 301, 24
# softcap -> the pre-cap logit size h is scaled to, and the size the test asserts it reaches
A_TARGET = {15.0: (12.0, 10.0), 50.0: (40.0, 35.0), None: (12.0, 10.0)}


def _scaled(head, h, target):
    """h scaled so the largest pre-cap logit |a| (KASHead.forward, no softcap) is about `target`."""
    with torch.no_grad():
        lin = (head(h) - head.unigram).abs().max()
    return h * (target / lin)


def _max_a(head, h):
    with torch.no_grad():
        return float(head(h).abs().max())


def _functional(head):
    """The head's parameters as plain attributes, so gradcheck can pass them in as inputs."""
    for p in PARAMS:
        head.__dict__[p] = head._parameters.pop(p).detach()
    return head


def _gradcheck_setup(softcap, heads, train=False, params=PARAMS):
    """(f, inputs): f(*hs, *head params) -> the kernel's loss, every input a float64 leaf. h scaled per A_TARGET."""
    head = _functional(_head(V64, D64, dtype=torch.float64))
    target, least = A_TARGET[softcap]
    data = [_inputs(V64, D64, n, seed=1 + k, dtype=torch.float64) for k, n in enumerate((37, 23)[:heads])]
    data = [(_scaled(head, h, target), y) for h, y in data]           # scaled in eval mode (no dropout draw)
    assert _max_a(head, data[0][0]) >= least, (_max_a(head, data[0][0]), least)
    keep = None
    if train:                                    # row dropout with a fixed keep mask (dropped rows included)
        head.train()
        keep = (torch.rand(V64, generator=torch.Generator().manual_seed(9)) < 0.8).cuda()
    wts = (1.0, 0.3)[:heads]
    cfg = _cfg(softcap, "fp64")

    def f(*xs):
        hs, ps = xs[:heads], xs[heads:]
        for name, t in zip(params, ps):
            head.__dict__[name] = t
        return _loss(head, [(h, y, w) for h, (_, y), w in zip(hs, data, wts)], cfg, keep=keep)

    xs = [h.clone().requires_grad_(True) for h, _ in data]
    xs += [head.__dict__[p].clone().requires_grad_(True) for p in params]
    return f, xs


GC = dict(eps=1e-6, atol=1e-8, rtol=1e-6, nondet_tol=0.0)


@pytest.mark.parametrize("heads", [1, 2])
@pytest.mark.parametrize("softcap", [15.0, 50.0, None])
def test_gradcheck_fp64(softcap, heads):
    """gradcheck in fast mode (a random projection v^T J u, finite differences against the analytic backward) over
    h of every head and all five head parameters."""
    f, xs = _gradcheck_setup(softcap, heads)
    assert torch.autograd.gradcheck(f, xs, fast_mode=True, **GC)


def test_gradcheck_fp64_full_jacobian():
    """The full Jacobian (every input element, finite differences) over h, beta and unigram at softcap 15."""
    f, xs = _gradcheck_setup(15.0, 1, params=("beta", "unigram"))
    assert sum(x.numel() for x in xs) > 1000
    assert torch.autograd.gradcheck(f, xs, fast_mode=False, **GC)


@pytest.mark.parametrize("softcap", [15.0, None])
def test_gradcheck_fp64_train_mode_keep_mask(softcap):
    """Train mode with a fixed keep mask (20% of rows dropped): the dropout chain rule passes gradcheck too."""
    f, xs = _gradcheck_setup(softcap, 2, train=True)
    assert torch.autograd.gradcheck(f, xs, fast_mode=True, **GC)


def test_gradcheck_detects_a_small_gradient_error(monkeypatch):
    """The check has teeth: dbeta off by 1e-4 relative makes the (full-Jacobian) gradcheck over h and beta fail."""
    f, xs = _gradcheck_setup(15.0, 1, params=("beta",))
    real = v10._backward

    def wrong(ctx, grad_out):
        out = list(real(ctx, grad_out))
        out[4] = out[4] * (1 + 1e-4)
        return tuple(out)

    monkeypatch.setattr(v10, "_backward", wrong)
    assert not torch.autograd.gradcheck(f, xs, fast_mode=False, raise_exception=False, **GC)


def _reference_fp64(head, pairs, softcap):
    """float64 autograd of the gather head (KASHead.forward) + softcap + mean CE per head, weighted."""
    total = 0.0
    for h, y, w in pairs:
        z = head(h)
        z = softcap * torch.tanh(z / softcap) if softcap else z
        total = total + w * F.cross_entropy(z, y, ignore_index=-100, reduction="sum") / (y != -100).sum().clamp_min(1)
    return total


@pytest.mark.parametrize("softcap", [15.0, 50.0, None])
def test_fp64_matches_fp64_autograd_of_the_gather_head(softcap):
    """In float64 the kernel's loss and every gradient equal float64 autograd of the gather head (loss 1e-12,
    gradients 1e-10 relative): the kernel computes the head's maths, not an approximation of it. Two heads in one
    pass, weights 1 and 0.3."""
    head = _head(V64, D64, dtype=torch.float64)
    data = [_inputs(V64, D64, n, seed=1 + k, dtype=torch.float64) for k, n in enumerate((37, 23))]
    hs = [_scaled(head, h, A_TARGET[softcap][0]).requires_grad_(True) for h, _ in data]
    pairs = [(h, y, w) for h, (_, y), w in zip(hs, data, (1.0, 0.3))]

    def grads(loss):
        for h in hs:
            h.grad = None
        head.zero_grad(set_to_none=True)
        loss.backward()
        return float(loss), {**{f"h{k}": h.grad.clone() for k, h in enumerate(hs)},
                             **{p: getattr(head, p).grad.clone() for p in PARAMS}}

    ref_loss, ref = grads(_reference_fp64(head, pairs, softcap))
    loss, got = grads(_loss(head, pairs, _cfg(softcap, "fp64")))
    assert abs(loss - ref_loss) <= 1e-12 * max(1.0, abs(ref_loss)), (loss, ref_loss)
    for k in ref:
        assert got[k].dtype == torch.float64, k
        assert _rel(got[k], ref[k]) <= 1e-10, (k, _rel(got[k], ref[k]))


# ------------------------------------------------------------------------------ 3: edge cases

V, D = 1000, 64


def _check_against_reference(head, h, y, precision, softcap=15.0, keep=None, ref_head=None, tol_loss=None):
    h = h.clone().requires_grad_(True)
    ref_head = ref_head or head
    ref_loss = reference_ce(ref_head, h, y, softcap=softcap)
    ref_loss.backward()
    ref = {"h": h.grad.clone(), **{p: getattr(ref_head, p).grad.clone() for p in PARAMS}}
    h.grad = None
    head.zero_grad(set_to_none=True)
    loss = _loss(head, [(h, y, 1.0)], _cfg(softcap, precision), keep=keep)
    loss.backward()
    got = {"h": h.grad, **{p: getattr(head, p).grad for p in PARAMS}}
    tl, tol_grad = (1e-5, 1e-4) if precision == "fp32" else (5e-3, 3e-2)
    tol_loss = tol_loss or tl
    assert abs(float(loss) - float(ref_loss)) <= tol_loss, (float(loss), float(ref_loss))
    return got, ref, tol_grad


@pytest.mark.parametrize("softcap", [15.0, None])
@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_all_targets_ignored(precision, softcap):
    """Every target ignored: loss exactly 0 and every gradient exactly 0 (none NaN), one head and two heads."""
    head = _head(V, D)
    h, _ = _inputs(V, D, 200)
    h.requires_grad_(True)
    y = torch.full((200,), -100, device="cuda")
    h2, y2 = _inputs(V, D, 50, seed=2)
    for pairs in ([(h, y, 1.0)], [(h, y, 1.0), (h2, torch.full_like(y2, -100), 0.3)]):
        h.grad = None
        head.zero_grad(set_to_none=True)
        loss = _loss(head, pairs, _cfg(softcap, precision))
        loss.backward()
        assert float(loss) == 0.0
        assert torch.count_nonzero(h.grad) == 0
        for p in PARAMS:
            g = getattr(head, p).grad
            assert g is None or (torch.isfinite(g).all() and torch.count_nonzero(g) == 0), p


@pytest.mark.parametrize("softcap", [15.0, None])
@pytest.mark.parametrize("N", [1, 5, 37])
@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_tokens_below_one_tile(precision, N, softcap):
    head = _head(V, D)
    h, y = _inputs(V, D, N, ignore_every=0)
    # bf16 at N 1: the loss is one token's CE, so it carries the bf16 rounding of that token's own logits (S^T and
    # hc in bf16; measured 6e-3 at |z| ~ 10), with nothing to average it over. fp32 at N 1 is held to 1e-5.
    tol_loss = 2e-2 if precision == "bf16" and N == 1 else None
    got, ref, tol = _check_against_reference(head, h, y, precision, softcap=softcap, tol_loss=tol_loss)
    for k in ref:
        assert _rel(got[k], ref[k]) <= tol, (k, _rel(got[k], ref[k]))


@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_whole_vocab_tile_dropped(precision):
    """Train mode, keep mask dropping every row of one kernel vocab tile (and 5% elsewhere): those rows' tok_u
    gradients are exactly 0, and loss and gradients match the reference head with the masked tok_u."""
    head = _head(V, D).train()
    meta = vocab_meta(head, block_v=128)
    keep = torch.rand(V, generator=torch.Generator().manual_seed(5)) < 0.95
    keep[meta.perm[128:256].cpu()] = False        # the second vocab tile in kernel order
    keep = keep.cuda()
    ref = _head(V, D)
    with torch.no_grad():
        ref.tok_u.copy_(head.tok_u * keep.reshape(-1, 1).float() / (1.0 - head.tok_dropout))
    h, y = _inputs(V, D, 200)
    got, want, tol = _check_against_reference(head, h, y, precision, keep=keep, ref_head=ref)
    assert torch.count_nonzero(got["tok_u"][~keep]) == 0
    want["tok_u"] = want["tok_u"] * keep.reshape(-1, 1).float() / (1.0 - head.tok_dropout)
    for k in want:
        assert _rel(got[k], want[k]) <= tol, (k, _rel(got[k], want[k]))


@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_whole_token_tile_ignored(precision):
    """The first 128 tokens (one whole token tile) ignored, the rest live: matches the reference; those h rows get
    exactly 0 gradient."""
    head = _head(V, D)
    h, y = _inputs(V, D, 200, ignore_every=0)
    y[:128] = -100
    got, ref, tol = _check_against_reference(head, h, y, precision)
    assert torch.count_nonzero(got["h"][:128]) == 0
    for k in ref:
        assert _rel(got[k], ref[k]) <= tol, (k, _rel(got[k], ref[k]))


# ------------------------------------------------------------------------------ F1: bad targets

@pytest.mark.parametrize("bad", [-1, -2, "V", 500000])
def test_bad_target_raises_in_debug_mode(bad):
    head = _head(V, D)
    h, y = _inputs(V, D, 64)
    y[3] = V if bad == "V" else bad
    with pytest.raises(ValueError, match="not ignore_index"):
        _loss(head, [(h, y, 1.0)], _cfg(15.0, "bf16", check_targets=True))


_CHILD = """
import sys, torch
sys.path.insert(0, {perf!r})
sys.path.insert(0, {here!r})
from test_kas_v10_checklist import _head, _inputs, _cfg, _loss
head = _head(1000, 64)
h, y = _inputs(1000, 64, 64)
y[3] = {bad}
loss = _loss(head, [(h, y, 1.0)], _cfg(15.0, "bf16"))
loss.backward()
torch.cuda.synchronize()
print("NO ERROR", float(loss))
"""


def _python(code, timeout=900):
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=timeout,
                          env={**os.environ, "PYTHONPATH": str(PERF)})


@pytest.mark.parametrize("bad", [-1, 1000])
def test_bad_target_fails_a_device_assert_by_default(bad):
    """By default (no host sync) a bad target trips a device-side assert: the process fails instead of reading
    another row. In a subprocess, since a device assert ends the CUDA context."""
    p = _python(_CHILD.format(perf=str(PERF), here=str(Path(__file__).parent), bad=bad))
    assert p.returncode != 0 and "NO ERROR" not in p.stdout, (p.returncode, p.stdout[-500:], p.stderr[-1500:])
    assert "assert" in p.stderr.lower(), p.stderr[-1500:]


# ------------------------------------------------------------------------------ F7: cache follows the byte table

def test_metadata_rebuilt_after_the_byte_table_changes():
    """New bytes written into the head's table after a call cached its metadata: the next call rebuilds it and
    matches the reference of the changed head."""
    head = _head(V, D)
    h, y = _inputs(V, D, 200)
    m0 = vocab_meta(head)
    v10.kas_head_ce(head, h, y, cfg=_cfg(15.0, "fp32"))
    with torch.no_grad():
        idx = head.indices
        idx[:50] = idx[:50] - idx[:50] % 256 + (idx[:50] % 256 + 17) % 256      # same positions, other bytes
    assert vocab_meta(head) is not m0
    got, ref, tol = _check_against_reference(head, h, y, "fp32")
    for k in ref:
        assert _rel(got[k], ref[k]) <= tol, (k, _rel(got[k], ref[k]))


# ------------------------------------------------------------------------------ review: NaN, N = 0, softcap sign

@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_masked_token_columns_cannot_make_nan(precision):
    """No softcap and unigram 100 on some rows, N 200 (the last token tile is partial): a masked column's exp(zc)
    overflows in fp32, and must not reach the gradients (v10.py masks g by token as well). Matches the reference."""
    head = _head(V, D)
    with torch.no_grad():
        head.unigram[:10] = 100.0
    h, y = _inputs(V, D, 200)
    # the loss is ~100 here, so an absolute 1e-5 would be below fp32's spacing (7.6e-6 at 100): 5e-3 for both
    got, ref, tol = _check_against_reference(head, h, y, precision, softcap=None, tol_loss=5e-3)
    for k in ref:
        assert torch.isfinite(got[k]).all(), k
        assert _rel(got[k], ref[k]) <= tol, (k, _rel(got[k], ref[k]))


@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_no_tokens(precision):
    """N = 0: loss 0 and every gradient 0, no crash."""
    head = _head(V, D)
    h = torch.zeros(0, D, device="cuda", requires_grad=True)
    y = torch.zeros(0, dtype=torch.long, device="cuda")
    loss = _loss(head, [(h, y, 1.0)], _cfg(15.0, precision))
    loss.backward()
    assert float(loss) == 0.0 and h.grad.shape == (0, D)
    for p in PARAMS:
        g = getattr(head, p).grad
        assert g is None or torch.count_nonzero(g) == 0, p


def test_negative_softcap_is_rejected():
    head = _head(V, D)
    h, y = _inputs(V, D, 16)
    with pytest.raises(ValueError, match="softcap must be > 0"):
        _loss(head, [(h, y, 1.0)], _cfg(-15.0, "bf16"))


# ------------------------------------------------------------------------------ 4: determinism across processes

_DET = """
import hashlib, json, sys, torch
sys.path.insert(0, {perf!r})
sys.path.insert(0, {here!r})
from test_kas_v10_checklist import _head, _inputs, _cfg, _loss, PARAMS
head = _head(1000, 64).train()
head.tok_dropout = 0.0
data = [_inputs(1000, 64, n, seed=1 + k) for k, n in enumerate((200, 77, 131, 64)[:{heads}])]
hs = [h.requires_grad_(True) for h, _ in data]
loss = _loss(head, [(h, y, w) for h, (_, y), w in zip(hs, data, (1.0, 0.3, 0.3, 0.3))], _cfg(15.0, "bf16"))
loss.backward()
def sha(t):
    return hashlib.sha256(t.detach().reshape(-1).contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
out = {{"loss": sha(loss), **{{f"h{{k}}": sha(h.grad) for k, h in enumerate(hs)}},
       **{{p: sha(getattr(head, p).grad) for p in PARAMS}}}}
print("RESULT " + json.dumps(out))
"""


@pytest.mark.parametrize("heads", [1, 4])
def test_bit_equal_across_two_processes(heads):
    """The bf16 speed path in two separate Python processes: the sha256 of the loss and every gradient match."""
    code = _DET.format(perf=str(PERF), here=str(Path(__file__).parent), heads=heads)
    outs = []
    for _ in range(2):
        p = _python(code)
        assert p.returncode == 0, p.stderr[-2000:]
        outs.append(json.loads(next(ln[7:] for ln in p.stdout.splitlines() if ln.startswith("RESULT "))))
    print(f"\nkas_v10, {heads} head(s): {len(outs[0])} sha256 (loss + every gradient), equal across 2 processes: "
          f"{outs[0] == outs[1]}")
    for key, a in outs[0].items():
        print(f"  {key:8s} {a}  {'=' if a == outs[1][key] else '!='}  {outs[1][key]}")
    assert outs[0] == outs[1]


# ------------------------------------------------------------------------------ 5: hashes for the run log

def test_print_code_hashes():
    """The sha256 of the files this run tested, with the GPU and versions, for the CUDA run log."""
    for f in ("kernels/kas_head/v10.py", "kernels/kas_head/_common.py", "kernels/kas_head/stream.py",
              "jobs/bench_kas_head.py", "jobs/kas_head_checklist.py", "correctness/test_kas_v10.py",
              "correctness/test_kas_v10_checklist.py", "correctness/test_kas_stream.py"):
        print(f"\nsha256 {hashlib.sha256((PERF / f).read_bytes()).hexdigest()}  {f}", end="")
    print(f"\ntorch {torch.__version__}, triton {__import__('triton').__version__}, {torch.cuda.get_device_name()}")
