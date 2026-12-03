"""T05 R6: layer attention with the reversible (midpoint) stack, CPU.

WHAT THIS TEST COVERS
  * era-v5-review-team-04 v5/model/lattn.py (LayerAttention, rn), the production layer attention, at commit 402885f
    (sha256 of the file, LF endings: 7d32fb36...). It is loaded from $V5_REVIEW04, else from a clone beside the lab
    (../era-v5-review-team-04), else from the pinned copy in tests/r6_pin/lattn.py. Every source is hash-checked, and
    the run prints which one it used.
  * tests/r6_reference_stack.py: a midpoint stack with layer attention on, built to Team 6's tested stack
    (teams/06-performance/models/reversible.py). The production reversible stack is not public before TSAI's
    Sat 5 Dec code release; when it is, run_reversible / run_plain are pointed at it and these tests run unchanged.

THE QUESTION (TSAI, G5 3 Dec 23:10): with layer attention on, does the reversible stack stay exact?
  1. Gradients: the reversible backward (invert, recompute, local backward) gives the same gradients as plain
     autograd, within fp32 tolerance; float64 is also checked, to 1e-10.
  2. Bit for bit (D30 = A): recomputing a block from the same inputs gives the forward's update with identical bits,
     at every block; the top block, whose input is saved exactly, does so inside the backward itself. The states
     rebuilt by inversion are NOT bit-exact in fp32 ((a + b) - b is not always a), so their drift is measured,
     bounded and printed, not asserted equal.
  3. Edge cases inside the stack (D31 = A): the first block (no deltas) is unchanged by layer attention; one delta
     (block 1) takes it with weight 1; n_heads 1 and 4 (both norms) through the whole backward; a width that does
     not divide by the heads is refused. The module-level checks of lattn.py on its own are Team 4's #1321 and are
     not repeated here, except "no parameters", which the gradient test relies on.
  4. Cost: the stack keeps one delta per block from the forward (block k's inverse needs D_0 .. D_{k-1}); printed.

What "delta" is: D_k = f_k(curr_k), block k's own change before layer attention (the plain stack's
block(x) - x). What a delta is in production's 4-stream stack is for KE2's model change to define
(LATTN_INTERFACE.md, "Not in this file"); this file names its choice here.

    python -m pytest teams/05-architecture/tests/test_r6_lattn_reversible.py -v -s
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import os
from pathlib import Path
import sys

import pytest
import torch

TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS))
from r6_reference_stack import Block, reconstruction_error, run_plain, run_reversible, update  # noqa: E402

LATTN_SHA256 = "7d32fb36b94d88322ba0f2fe1678382205e7eee90f6b531d1099b511a26dbd14"   # 402885f, LF endings


def _load_lattn():
    """The production lattn.py: $V5_REVIEW04, else the clone beside the lab, else the pin. Hash-checked."""
    cands = []
    if os.environ.get("V5_REVIEW04"):
        cands.append(("$V5_REVIEW04", Path(os.environ["V5_REVIEW04"]) / "v5/model/lattn.py"))
    cands.append(("clone beside the lab", TESTS.parents[3] / "era-v5-review-team-04/v5/model/lattn.py"))
    cands.append(("pinned copy", TESTS / "r6_pin/lattn.py"))
    for label, path in cands:
        if path.is_file():
            data = path.read_bytes().replace(b"\r\n", b"\n")
            sha = hashlib.sha256(data).hexdigest()
            spec = importlib.util.spec_from_file_location("v5_lattn", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod, label, path, sha
    raise FileNotFoundError("lattn.py not found")


LATTN, SOURCE, SOURCE_PATH, SOURCE_SHA = _load_lattn()
LayerAttention, rn = LATTN.LayerAttention, LATTN.rn

D, HIDDEN, B, T = 64, 128, 2, 16
ATOL_FP32, RTOL_FP32 = 1e-5, 1e-4          # used where values are O(1) (the input gradient of a 2-block stack)
DRIFT_BOUND_FP32 = 1e-5                    # relative, ||x' - x|| / ||x|| after inverting every block
REPORT = {}


def make(n_layers, n_heads=1, per_slice_norm=False, dtype=torch.float32, seed=0, lattn_on=True):
    torch.manual_seed(seed)
    blocks = torch.nn.ModuleList(Block(D, HIDDEN) for _ in range(n_layers)).to(dtype)
    lattn = LayerAttention(n_layers, n_heads, per_slice_norm) if lattn_on else None
    x = torch.randn(B, T, D, dtype=dtype)
    w = torch.randn(B, T, D, dtype=dtype)                   # a fixed random loss: sum(out * w)
    return blocks, lattn, x, w


def grads(fn, blocks, lattn, x, w):
    """(input grad, [every block weight grad]) for loss = sum(fn(x) * w)."""
    blocks.zero_grad(set_to_none=True)
    xi = x.clone().requires_grad_(True)
    (fn(xi, blocks, lattn) * w).sum().backward()
    return xi.grad, [p.grad.clone() for p in blocks.parameters()]


def trace_run(blocks, lattn, x, w):
    trace = {}
    xi = x.clone().requires_grad_(True)
    (run_reversible(xi, blocks, lattn, trace) * w).sum().backward()
    return trace


def test_source_is_the_production_file():
    print(f"\n  lattn.py from {SOURCE} ({SOURCE_PATH.name}), sha256 {SOURCE_SHA[:8]}..., torch {torch.__version__}")
    assert SOURCE_SHA == LATTN_SHA256, f"lattn.py changed: {SOURCE_SHA} (pinned 402885f is {LATTN_SHA256})"


def test_no_parameters_added():
    """Layer attention adds nothing to train: the stack's parameters are the blocks' only (relied on by test 1)."""
    lat = LayerAttention(8, 4)
    assert list(lat.parameters()) == [] and list(lat.buffers()) == []
    assert abs(lat.alpha - 1 / (2 * 8) ** 0.5) < 1e-12


# 1. Gradients: reversible == plain autograd ------------------------------------------------------------------------

def _rel(a, r):
    return ((a.double() - r.double()).norm() / r.double().norm()).item()


@pytest.mark.parametrize("n_layers", [4, 8, 16])
@pytest.mark.parametrize("n_heads,per_slice_norm", [(1, False), (4, False), (4, True)])
def test_gradients_match_plain_fp32(n_layers, n_heads, per_slice_norm):
    """fp32 tolerance, stated two ways for every gradient (input and each block weight):
      (a) reversible vs plain: relative error < 1e-5, and no element further than 1e-5 x the tensor's largest value;
      (b) against the same model in float64: the reversible stack is no further from it than plain fp32 autograd is.
    (Element-wise rtol on tiny entries is not used: a weight gradient sums B*T terms, so its smallest entries carry
    absolute rounding of ~1e-6 in either stack.)"""
    blocks, lattn, x, w = make(n_layers, n_heads, per_slice_norm)
    gx_ref, gp_ref = grads(run_plain, blocks, lattn, x, w)
    gx, gp = grads(run_reversible, blocks, lattn, x, w)
    b64 = copy.deepcopy(blocks).double()
    gx64, gp64 = grads(run_plain, b64, lattn, x.double(), w.double())
    worst_rel, worst_scaled, err_plain, err_rev = 0.0, 0.0, 0.0, 0.0
    for a, r, t in zip([gx] + gp, [gx_ref] + gp_ref, [gx64] + gp64):
        worst_rel = max(worst_rel, _rel(a, r))
        worst_scaled = max(worst_scaled, ((a - r).abs().max() / r.abs().max()).item())
        err_plain, err_rev = max(err_plain, _rel(r, t)), max(err_rev, _rel(a, t))
    REPORT[f"grad fp32 L={n_layers} heads={n_heads} slice_norm={per_slice_norm}"] = (worst_rel, err_plain, err_rev)
    print(f"\n  fp32 L={n_layers} heads={n_heads} slice_norm={per_slice_norm}: reversible vs plain rel {worst_rel:.1e} "
          f"(elementwise {worst_scaled:.1e} of max); vs float64: plain {err_plain:.1e}, reversible {err_rev:.1e}")
    assert worst_rel < 1e-5 and worst_scaled < 1e-5
    assert err_rev <= 1.5 * err_plain + 1e-7


@pytest.mark.parametrize("n_heads,per_slice_norm", [(1, False), (4, True)])
def test_gradients_match_plain_float64(n_heads, per_slice_norm):
    """In float64 rounding is ~1e-16, so any real bookkeeping error would show far above 1e-10."""
    blocks, lattn, x, w = make(8, n_heads, per_slice_norm, dtype=torch.float64)
    gx_ref, gp_ref = grads(run_plain, blocks, lattn, x, w)
    gx, gp = grads(run_reversible, blocks, lattn, x, w)
    torch.testing.assert_close(gx, gx_ref, rtol=1e-10, atol=1e-12)
    for a, r in zip(gp, gp_ref):
        torch.testing.assert_close(a, r, rtol=1e-10, atol=1e-12)


def test_gradients_reach_every_delta_path():
    """Layer attention changes the gradients (so test 1 is not passing trivially), and the reversible stack follows."""
    blocks, lattn, x, w = make(4)
    g_on, _ = grads(run_reversible, blocks, lattn, x, w)
    g_off, _ = grads(run_reversible, blocks, None, x, w)
    assert (g_on - g_off).abs().max().item() > 1e-4


# 2. Bit for bit (D30 = A) ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("n_heads,per_slice_norm", [(1, False), (4, False), (4, True)])
def test_recompute_is_bit_exact_from_the_same_inputs(n_heads, per_slice_norm):
    """Every block, recomputed with grad on from the forward's own inputs, gives the forward's update bit for bit."""
    n = 8
    blocks, lattn, x, w = make(n, n_heads, per_slice_norm)
    tr = trace_run(blocks, lattn, x, w)
    for i in range(n):
        with torch.enable_grad():
            curr = tr["fwd_curr"][i].clone().requires_grad_(True)
            deltas = [tr["fwd_D_kept"][j] for j in range(i)]
            g, _ = update(blocks[i], lattn, curr, deltas)
        assert torch.equal(g.detach(), tr["fwd_g"][i]), f"block {i}: recompute differs from the forward"
    # Inside the backward: the top block's input is the saved state itself, so its recompute is bit-exact there too.
    assert torch.equal(tr["bwd_curr"][n - 1], tr["fwd_curr"][n - 1])
    assert torch.equal(tr["bwd_g"][n - 1], tr["fwd_g"][n - 1])
    assert torch.equal(tr["bwd_D"][n - 1], tr["fwd_D_kept"][n - 1])


@pytest.mark.parametrize("n_layers", [4, 8, 16])
def test_rebuilt_states_drift_is_small_and_reported(n_layers):
    """The states rebuilt by inversion are close, not bit-exact, in fp32: measured per block and bounded."""
    blocks, lattn, x, w = make(n_layers)
    tr = trace_run(blocks, lattn, x, w)
    per_block = []
    for i in range(n_layers):
        ref, got = tr["fwd_curr"][i].double(), tr["bwd_curr"][i].double()
        per_block.append(((got - ref).norm() / ref.norm()).item())
    rebuilt_x = ((tr["rebuilt_x"].double() - x.double()).norm() / x.double().norm()).item()
    alone = reconstruction_error(x, blocks, lattn)
    REPORT[f"drift L={n_layers}"] = (rebuilt_x, max(per_block))
    print(f"\n  fp32 L={n_layers}: rebuilt input drift {rebuilt_x:.2e} (stand-alone check {alone:.2e}); "
          f"worst block state {max(per_block):.2e}; bit-exact blocks {sum(e == 0 for e in per_block)}/{n_layers}")
    assert rebuilt_x < DRIFT_BOUND_FP32 and max(per_block) < DRIFT_BOUND_FP32 and alone < DRIFT_BOUND_FP32


def test_rebuilt_states_float64_are_near_exact():
    blocks, lattn, x, _ = make(16, dtype=torch.float64)
    assert reconstruction_error(x, blocks, lattn) < 1e-13


# 3. Edge cases inside the stack (D31 = A) ---------------------------------------------------------------------------

def test_first_block_is_unchanged_by_layer_attention():
    """Block 0 has no earlier delta: with layer attention on, a one-block stack is bit-identical to it off."""
    blocks, lattn, x, w = make(1)
    out_on = run_reversible(x, blocks, lattn)
    out_off = run_reversible(x, blocks, None)
    assert torch.equal(out_on, out_off)
    g_on, gp_on = grads(run_reversible, blocks, lattn, x, w)
    g_off, gp_off = grads(run_reversible, blocks, None, x, w)
    assert torch.equal(g_on, g_off) and all(torch.equal(a, b) for a, b in zip(gp_on, gp_off))
    tr = trace_run(blocks, lattn, x, w)
    assert torch.equal(tr["fwd_g"][0], tr["fwd_D_kept"][0])          # update = own change only


def test_one_delta_is_taken_whole():
    """Block 1 sees one delta: softmax over one is 1, so its update = own change + alpha * rn(D_0), bit for bit."""
    blocks, lattn, x, w = make(2)
    tr = trace_run(blocks, lattn, x, w)
    expected = tr["fwd_D_kept"][1] + lattn.alpha * rn(tr["fwd_D_kept"][0])
    assert torch.equal(tr["fwd_g"][1], expected)
    gx_ref, _ = grads(run_plain, blocks, lattn, x, w)
    gx, _ = grads(run_reversible, blocks, lattn, x, w)
    torch.testing.assert_close(gx, gx_ref, rtol=RTOL_FP32, atol=ATOL_FP32)


def test_heads_change_the_update_and_bad_width_is_refused():
    """Heads are not a no-op inside the stack (4 heads differ from 1), and a width the heads do not divide is refused."""
    b1, l1, x, _ = make(4, 1)
    _, l4, _, _ = make(4, 4)
    assert (run_reversible(x, b1, l1) - run_reversible(x, b1, l4)).abs().max().item() > 0
    _, l3, _, _ = make(4, 3)                                          # 64 is not divisible by 3
    with pytest.raises(ValueError):
        run_reversible(x, b1, l3)


# 4. Cost of keeping the deltas ---------------------------------------------------------------------------------------

def test_kept_deltas_cost_is_one_state_per_block():
    n = 8
    blocks, lattn, x, w = make(n)
    tr = trace_run(blocks, lattn, x, w)
    state = x.numel() * x.element_size()
    assert tr["kept_delta_bytes"] == n * state and tr["kept_pair_bytes"] == 2 * state
    tr_off = trace_run(blocks, None, x, w)
    assert tr_off["kept_delta_bytes"] == 0
    print(f"\n  kept for the backward, L={n}: the last pair {tr['kept_pair_bytes']:,} B + deltas "
          f"{tr['kept_delta_bytes']:,} B (= {n} states of [{B}, {T}, {D}]); without layer attention: the pair only")
