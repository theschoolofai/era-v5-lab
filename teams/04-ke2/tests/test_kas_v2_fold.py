"""The folded KAS v2 head (teams/04-ke2/handoff/kas_v2_fold/kas_fold.py) is exact: Lab 5 design task 5 (#856).

The check is teams/04-ke2/handoff/kas_v2_fold/check_fold.py. The quick checks run on CPU (and on CUDA when a GPU is
present); set KE2_KAS_FOLD_FULL=1 to add the all-ids checks. The fault tests show the check's references catch a wrong
fold. The check does not use kronecker_embeddings, so these tests are marked no_kronecker and run without it.
"""

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

CHECK = Path(__file__).resolve().parents[1] / "handoff" / "kas_v2_fold" / "check_fold.py"
FULL = os.environ.get("KE2_KAS_FOLD_FULL") == "1"
pytestmark = pytest.mark.no_kronecker


@pytest.fixture(scope="module")
def check():
    spec = importlib.util.spec_from_file_location("check_fold", CHECK)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["check_fold"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def ctx(check):
    return check.CHECK.load_context(check.REPO, "cpu")


def _failed(rep):
    return [name for name, v in rep["checks"].items() if v.get("pass") is False or v.get("stale")]


def test_fold_is_exact_cpu(check):
    rep = check.run(check.REPO, "cpu", table=FULL)
    assert rep["status"] == "PASS" and rep["pass"], _failed(rep)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
def test_fold_is_exact_cuda(check):
    rep = check.run(check.REPO, "cuda", table=FULL)
    assert rep["status"] == "PASS" and rep["pass"], _failed(rep)


def test_report_labels_derived_rows(check):
    rep = check.run(check.REPO, "cpu")
    for name, v in rep["checks"].items():
        assert v["reference"].startswith("derived") == name.startswith(("A4_", "D1_", "T3_")), name
    assert check.reference_of("T3_logits_all_ids_float64_abs").startswith("derived")


def test_one_mask_per_forward_whatever_the_chunks(check, ctx):
    """The fused path folds once, so it draws one mask; KASHead under chunked CE draws one per chunk."""
    head, folded = check.make_pair(ctx, torch.float32)
    head.train()
    folded.train()
    V = len(ctx.z["lengths"])
    h = torch.randn(64, ctx.z["h"].shape[1])
    y = torch.randint(0, V, (64,))
    lce = check.load_module(check.REPO / check.LINEAR_CE, "team6_linear_ce")
    for chunks in (1, 4, 8):
        _, _, fold_draws, chunk_draws = check.fused_vs_kashead(
            lce, head, folded, h, y, check.CHECK.derived_keep(V), chunks
        )
        assert (fold_draws, chunk_draws) == (1, chunks)


@pytest.mark.parametrize("form", ["bool_V", "bool_V1", "float_V", "float_V1"])
def test_passed_mask_equals_the_drawn_mask(check, ctx, form):
    """Both mask paths (Team 5, 30 Nov): fold(keep=...) gives the drawn path's logits and draws nothing."""
    keep = check.CHECK.derived_keep(len(ctx.z["lengths"]))
    mask = torch.from_numpy(keep if form.startswith("bool") else keep.astype(np.float64))
    mask = mask.view(-1, 1) if form.endswith("V1") else mask
    _, folded = check.make_pair(ctx, torch.float64)
    folded.train()
    h = torch.from_numpy(ctx.z["h"])
    with torch.no_grad():
        with check.CHECK.FixedKeep(keep):
            drawn = folded(h).numpy()
        with check.CHECK.FixedKeep(np.ones_like(keep)) as passing:
            passed = folded(h, keep=mask).numpy()
    assert passing.calls == []
    assert np.abs(passed - drawn).max() <= ctx.meta["tolerances"]["float64_abs"]


def test_the_passed_mask_is_used(check, ctx):
    """Negative control: a shifted mask changes the logits, so A6 would catch a fold that ignored the passed mask."""
    keep = check.CHECK.derived_keep(len(ctx.z["lengths"]))
    _, folded = check.make_pair(ctx, torch.float64)
    folded.train()
    h = torch.from_numpy(ctx.z["h"])
    with torch.no_grad():
        a = folded(h, keep=torch.from_numpy(keep)).numpy()
        b = folded(h, keep=torch.from_numpy(np.roll(keep, 1))).numpy()
    assert np.abs(a - b).max() > 1e3 * ctx.meta["tolerances"]["float64_abs"]


def test_fold_follows_the_parameters_through_optimizer_steps(check, ctx):
    """TSAI review of #1069: after an optimizer step the folded head still equals KASHead (nothing kept)."""
    tol = ctx.meta["tolerances"]["float64_abs"]
    keep = check.CHECK.derived_keep(len(ctx.z["lengths"]))
    r = check.after_optimizer_steps(ctx, keep)
    assert r["parameters_rel"] <= check.GRAD_TOL["float64"], r
    assert r["logits_eval_abs"] <= tol and r["logits_train_abs"] <= tol, r
    assert r["fold_logits_moved_by_each_step_abs"] > 1e3 * tol, r


def test_a_fold_kept_between_steps_fails_the_step_check(check, ctx):
    """Negative control: a fold built once and kept goes stale after a step, and the step check shows it."""
    base = check.FOLD.folded_class(ctx.t6.KASHead)

    class KeptFold(base):
        def fold(self, keep=None):
            if "_kept" not in self.__dict__:
                self.__dict__["_kept"] = super().fold(keep)
            return self.__dict__["_kept"]

    tol = ctx.meta["tolerances"]["float64_abs"]
    keep = check.CHECK.derived_keep(len(ctx.z["lengths"]))
    r = check.after_optimizer_steps(ctx, keep, folded_cls=KeptFold)
    assert r["logits_eval_abs"] > 1e3 * tol, r


def test_state_dict_round_trip_is_strict_and_exact(check, ctx):
    """TSAI review of #1069: each state_dict loads into the other head with strict=True, and every tensor matches."""
    r = check.state_dict_round_trip(ctx)
    assert r["fold_loads_kashead"] and r["kashead_loads_fold"], r
    assert r["logits_after_load_float64_abs"] <= ctx.meta["tolerances"]["float64_abs"], r


def test_an_extra_buffer_fails_the_strict_round_trip(check, ctx):
    """Negative control: a folded class with one more persistent buffer cannot load KASHead's state_dict, nor give it."""
    base = check.FOLD.folded_class(ctx.t6.KASHead)

    class WithBuffer(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.register_buffer("fold_cache", torch.zeros(1))

    r = check.state_dict_round_trip(ctx, folded_cls=WithBuffer)
    assert not r["fold_loads_kashead"] and not r["kashead_loads_fold"], r


def _faulty_fold(head, fault):
    """kas_fold.fold_kas_head with one mistake. It never applies a mask (the mask_ignored fault, in training)."""
    d, W = head.in_features, head.W_out
    G = head.codec.G.to(W.dtype)
    view = W.view(d, 32, 64).transpose(1, 2) if fault == "channels_positions_swapped" else W.view(d, 64, 32)
    Q = torch.einsum("dcp,bc->pbd", view, G).reshape(32 * 256, d)
    scales = torch.ones_like(head.scales) if fault == "length_scale_missing" else head.scales
    beta = torch.ones_like(head.beta) if fault == "beta_missing" else head.beta
    per_byte = scales.to(W.dtype) * beta[head.lengths.repeat_interleave(head.lengths)]
    byte_weight = F.embedding_bag(
        head.indices, Q, head.offsets, mode="sum", per_sample_weights=per_byte, include_last_offset=True
    )
    return byte_weight + head.tok_u @ head.tok_c, head.unigram


@pytest.mark.parametrize(
    "fault", ["channels_positions_swapped", "length_scale_missing", "beta_missing", "mask_ignored"]
)
def test_check_references_catch_a_wrong_fold(check, ctx, fault):
    z = ctx.z
    _, folded = check.make_pair(ctx, torch.float64)
    train = fault == "mask_ignored"
    folded.train(train)
    keep = check.CHECK.derived_keep(len(z["lengths"]))
    h = torch.from_numpy(z["h"])
    ref = check.CHECK.contract_logits(
        h,
        torch.from_numpy(z["M_pos"]),
        torch.from_numpy(z["lengths"]),
        *(torch.from_numpy(z[n]) for n in check.PARAMS),
        keep=torch.from_numpy(keep.astype(np.float64)) if train else None,
    ).numpy()
    with torch.no_grad():
        with check.CHECK.FixedKeep(keep):
            good = folded(h).numpy()
        weight, bias = _faulty_fold(folded, fault)
        bad = (h @ weight.T + bias).numpy()
    tol = ctx.meta["tolerances"]["float64_abs"]
    assert np.abs(good - ref).max() <= tol
    assert np.abs(bad - ref).max() > 1e3 * tol
