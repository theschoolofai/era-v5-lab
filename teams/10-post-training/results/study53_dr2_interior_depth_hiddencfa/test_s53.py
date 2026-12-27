"""CPU unit tests for Study 53 (depth_cfa_s53, study_s53 selector, verify_s53 hygiene & checks)."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import sys

import pytest
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from depth_cfa_s53 import (  # noqa: E402
    build_multidepth_cfa_cache,
    capture_block_hiddens,
    measure_layerwise_hidden_drift,
    multidepth_hidden_cfa_loss,
    summarize_layerwise_drift,
)
from study_s53 import BEST_INT_ARM_NAME, PLANS_PHASE1_53, select_best_interior_arm  # noqa: E402
from verify_s53 import (  # noqa: E402
    EXPECTED_SLICES,
    check_hardware_hygiene,
    find_forbidden_hardware_strings,
    verify,
)


class ToyBlock(nn.Module):
    def __init__(self, d: int, *, return_tuple: bool = False, resid_scale: float = 1.0, fail_on_call: bool = False):
        super().__init__()
        self.proj = nn.Linear(d, d, bias=False)
        self.return_tuple = return_tuple
        self.resid_scale = resid_scale
        self.fail_on_call = fail_on_call

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, None]:
        if self.fail_on_call:
            raise RuntimeError("injected block failure")
        out = x + self.resid_scale * torch.tanh(self.proj(x))
        if self.return_tuple:
            return (out, None)
        return out


class ToyLM(nn.Module):
    def __init__(
        self,
        vocab: int = 32,
        d: int = 16,
        n_blocks: int = 8,
        *,
        tuple_blocks: bool = False,
        block_scales: list[float] | None = None,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab, d)
        scales = block_scales if block_scales is not None else [1.0] * n_blocks
        self.blocks = nn.ModuleList(
            [ToyBlock(d, return_tuple=tuple_blocks, resid_scale=scales[i]) for i in range(n_blocks)]
        )
        self.norm = nn.RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, ids: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        x = self.embedding(ids)
        for blk in self.blocks:
            out = blk(x, valid)
            x = out[0] if isinstance(out, tuple) else out
        return self.head(self.norm(x))


def _make_model(seed: int = 53, *, tuple_blocks: bool = False, block_scales: list[float] | None = None) -> ToyLM:
    torch.manual_seed(seed)
    return ToyLM(vocab=32, d=16, n_blocks=8, tuple_blocks=tuple_blocks, block_scales=block_scales)


def _total_forward_hooks(model: nn.Module) -> int:
    return sum(len(blk._forward_hooks) for blk in model.blocks)


def test_hook_registration_tuple_and_exception_cleanup():
    lm = _make_model(tuple_blocks=True)
    ids = torch.randint(0, 32, (2, 6))
    captured = capture_block_hiddens(lm, ids, (0, 4, 5, 7), use_bf16=False, apply_final_norm_on_last=False)
    assert sorted(captured.keys()) == [0, 4, 5, 7]
    for h in captured.values():
        assert h.shape == (2, 6, 16)
    assert _total_forward_hooks(lm) == 0

    lm.blocks[3].fail_on_call = True
    with pytest.raises(RuntimeError, match="injected block failure"):
        capture_block_hiddens(lm, ids, (0, 3, 5, 7), use_bf16=False)
    assert _total_forward_hooks(lm) == 0

    lm.blocks[3].fail_on_call = False
    lm.blocks[5].fail_on_call = True
    with pytest.raises(RuntimeError, match="injected block failure"):
        build_multidepth_cfa_cache(lm, ids, (4, 5, 7), batch_size=2, use_bf16=False, store_all_raw_rows=2)
    assert _total_forward_hooks(lm) == 0


def test_loss_zero_at_base_positive_after_perturb_and_parity_with_s36():
    lm = _make_model(seed=101)
    ids = torch.randint(0, 32, (4, 8))
    cache = build_multidepth_cfa_cache(
        lm, ids, (4, 5, 7), batch_size=2, use_bf16=False, apply_final_norm_on_last=True, use_varentropy=True
    )
    assert _total_forward_hooks(lm) == 0
    assert abs(cache["scale_denom"][7] - 1.0) < 1e-6

    for tb in ((7,), (5,), (4,), (5, 7)):
        loss0 = multidepth_hidden_cfa_loss(lm, ids, cache, tb, use_bf16=False)
        assert float(loss0.item()) < 1e-5, (tb, loss0.item())

    # Perturb block 2 weights and verify positive loss + finite nonzero grads + exact parity on block 7 with cfa_s36.
    with torch.no_grad():
        lm.blocks[2].proj.weight.add_(0.25)

    loss_s53_l7 = multidepth_hidden_cfa_loss(lm, ids, cache, (7,), use_bf16=False)
    assert float(loss_s53_l7.item()) > 1e-4
    cfa_s36 = pytest.importorskip("cfa_s36")
    loss_s36 = cfa_s36.cfa_anchor_loss(
        lm,
        ids,
        E_norm=None,
        mu_star=None,
        h_star=cache["h_star"][7],
        w_tilde=cache["w_tilde"],
        mode="hidden",
        use_varentropy=True,
        use_bf16=False,
    )
    assert torch.allclose(loss_s53_l7, loss_s36, rtol=1e-4, atol=1e-6)

    # Check micro-batching with row_indices matches full batch.
    micro0 = multidepth_hidden_cfa_loss(lm, ids[:2], cache, (5, 7), row_indices=torch.tensor([0, 1]), use_bf16=False)
    micro1 = multidepth_hidden_cfa_loss(lm, ids[2:], cache, (5, 7), row_indices=torch.tensor([2, 3]), use_bf16=False)
    full = multidepth_hidden_cfa_loss(lm, ids, cache, (5, 7), use_bf16=False)
    assert torch.allclose(0.5 * (micro0 + micro1), full, rtol=1e-5, atol=1e-6)


def test_causal_isolation_target_block_5():
    lm = _make_model(seed=202)
    ids = torch.randint(0, 32, (3, 7))
    cache = build_multidepth_cfa_cache(lm, ids, (5, 7), batch_size=3, use_bf16=False)
    with torch.no_grad():
        lm.blocks[0].proj.weight.add_(0.15)
        lm.blocks[5].proj.weight.add_(0.15)
        lm.blocks[6].proj.weight.add_(0.15)
        lm.blocks[7].proj.weight.add_(0.15)

    lm.zero_grad(set_to_none=True)
    loss = multidepth_hidden_cfa_loss(lm, ids, cache, (5,), use_bf16=False)
    assert float(loss.item()) > 1e-4
    loss.backward()

    assert lm.embedding.weight.grad is not None and torch.isfinite(lm.embedding.weight.grad).all()
    for i in range(6):
        g = lm.blocks[i].proj.weight.grad
        assert g is not None and torch.isfinite(g).all() and float(g.abs().sum().item()) > 0.0, f"Block {i} missing grad"
    for i in (6, 7):
        g = lm.blocks[i].proj.weight.grad
        assert g is None or float(g.abs().sum().item()) == 0.0, f"Block {i} leaked grad!"
    assert lm.norm.weight.grad is None
    assert lm.head.weight.grad is None
    assert _total_forward_hooks(lm) == 0


def test_multidepth_equal_average_and_scale_matching():
    lm = _make_model(seed=303, block_scales=[1.0, 1.0, 1.0, 1.0, 2.0, 3.0, 1.0, 1.0])
    ids = torch.randint(0, 32, (4, 8))
    cache = build_multidepth_cfa_cache(lm, ids, (5, 7), batch_size=2, use_bf16=False)
    with torch.no_grad():
        lm.blocks[4].proj.weight.add_(0.2)

    l5 = multidepth_hidden_cfa_loss(lm, ids, cache, (5,), use_bf16=False)
    l7 = multidepth_hidden_cfa_loss(lm, ids, cache, (7,), use_bf16=False)
    l57 = multidepth_hidden_cfa_loss(lm, ids, cache, (5, 7), use_bf16=False)
    assert torch.allclose(l57, 0.5 * (l5 + l7), rtol=1e-5, atol=1e-6)
    assert cache["base_layer_ms"][5] > cache["base_layer_ms"][7]
    assert cache["scale_denom"][5] > 1.0
    assert abs(cache["scale_denom"][7] - 1.0) < 1e-6


def test_layerwise_hidden_drift_zero_and_localized():
    lm = _make_model(seed=404)
    ids = torch.randint(0, 32, (4, 6))
    cache = build_multidepth_cfa_cache(lm, ids, (7,), batch_size=2, use_bf16=False, store_all_raw_rows=4)
    base_raw = cache["base_all_raw"]
    assert sorted(base_raw.keys()) == list(range(8))

    d0 = measure_layerwise_hidden_drift(lm, ids, base_raw, batch_size=2, use_bf16=False)
    assert list(d0.keys()) == [f"block_{i}" for i in range(8)]
    for k, v in d0.items():
        assert v < 1e-3, (k, v)  # float16 storage rounding floor

    # Exact FP32 reference gives exact 0.0 drift at matched batch size (and <1e-6 across micro-batches).
    exact_ref = capture_block_hiddens(lm, ids, tuple(range(8)), use_bf16=False, apply_final_norm_on_last=False)
    d_exact = measure_layerwise_hidden_drift(lm, ids, exact_ref, batch_size=4, use_bf16=False)
    for k, v in d_exact.items():
        assert v == 0.0, (k, v)
    d_split = measure_layerwise_hidden_drift(lm, ids, exact_ref, batch_size=2, use_bf16=False)
    for k, v in d_split.items():
        assert v < 1e-6, (k, v)

    # Perturb ONLY block 5.
    with torch.no_grad():
        lm.blocks[5].proj.weight.add_(0.5)
    d1 = measure_layerwise_hidden_drift(lm, ids, exact_ref, batch_size=4, use_bf16=False)
    for i in range(5):
        assert d1[f"block_{i}"] == 0.0, (i, d1[f"block_{i}"])
    for i in (5, 6, 7):
        assert d1[f"block_{i}"] > 0.05, (i, d1[f"block_{i}"])
    summ = summarize_layerwise_drift(d1)
    assert summ["peak_block"] in (5, 6, 7)
    assert summ["max_interior_drift"] > 0.05


def test_deterministic_best_int_selector():
    def _arm(max_slice: float, nll: float, cl45_frac: float) -> dict:
        return {
            "status": "COMPLETE",
            "checkpoints": [{
                "step": 243,
                "eval_nll": nll,
                "closed": 30,
                "max_slice": max_slice,
                "cluster_mean_closure": cl45_frac,
            }],
        }

    # Disqualified low-max_slice arm (cl45 < 0.75) must lose to qualified arm.
    arms = {
        "HCFA_IntL6_lam10_s1234": _arm(0.048, 5.18, 0.80),
        "HCFA_IntL5_lam10_s1234": _arm(0.030, 5.15, 0.70),  # disqualified
        "HCFA_MultiL6L8_lam10_s1234": _arm(0.048, 5.17, 0.85),  # tie max_slice, lower NLL wins
    }
    sel = select_best_interior_arm(arms)
    assert sel["selected_best_int_source"] == "HCFA_MultiL6L8_lam10_s1234"
    assert sel["selected_best_int_reason"] == "cl45_ge_0.75_min_max_slice"
    assert sel["selected_best_int_config"]["target_blocks"] == [5, 7]

    # Fallback when no candidate meets cl45 >= 0.75.
    arms_fb = {
        "HCFA_IntL6_lam10_s1234": _arm(0.060, 5.20, 0.60),
        "HCFA_IntL5_lam10_s1234": _arm(0.042, 5.25, 0.55),
        "HCFA_MultiL6L8_lam10_s1234": _arm(0.055, 5.19, 0.74),
    }
    sel_fb = select_best_interior_arm(arms_fb)
    assert sel_fb["selected_best_int_source"] == "HCFA_IntL5_lam10_s1234"
    assert sel_fb["selected_best_int_reason"] == "fallback_min_max_slice"

    # Empty arms.
    assert select_best_interior_arm({})["selected_best_int_source"] is None


def test_hardware_hygiene_and_verify_synthetic_out(tmp_path: Path):
    clean = {
        "hardware": "one cloud GPU",
        "layerwise_hidden_drift": {f"block_{i}": 0.01 * i for i in range(8)},
        "note": "block_4 interior anchor at 62.5% depth",
    }
    check_hardware_hygiene(clean, label="clean")
    assert find_forbidden_hardware_strings(clean) == []

    bad_samples = [
        {"hardware": "NVIDIA L4"},
        {"hardware": "one cloud GPU", "msg": "ran on H100"},
        {"hardware": "one cloud GPU", "msg": "A100 run"},
        {"hardware": "one cloud GPU", "msg": "T4 fallback"},
        {"hardware": "one cloud GPU", "msg": "80 GB VRAM"},
        {"hardware": "one cloud GPU", "msg": "141GB HBM"},
        {"hardware": "one cloud GPU", "msg": "layer L4 peak"},
        {"hardware": "one cloud GPU", "msg": "RTX 4090 test"},
    ]
    for sample in bad_samples:
        with pytest.raises(AssertionError, match="Hardware hygiene violation"):
            check_hardware_hygiene(sample, label="bad")

    # Build a synthetic valid Study 53 output dir and verify SHA256SUMS + hygiene + selector replay.
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    base_doc = {"status": "COMPLETE", "checkpoints": [{"step": 0, "eval_nll": 5.73, "closed": 0, "bpb_all": 2.05}]}
    arms = {"Base": base_doc}
    (out_dir / "Base.json").write_text(json.dumps(base_doc))
    slices = {s: 0.01 for s in sorted(EXPECTED_SLICES)}
    drift = {f"block_{i}": 0.02 + 0.01 * i for i in range(8)}
    max_by_arm = {
        "HCFA_FinalL8_lam10_s1234": 0.072,
        "HCFA_IntL6_lam10_s1234": 0.049,
        "HCFA_IntL5_lam10_s1234": 0.058,
        "HCFA_MultiL6L8_lam10_s1234": 0.053,
        "HCFA_FinalL8_lam10_s4242": 0.069,
        BEST_INT_ARM_NAME: 0.047,
    }
    for name, ms in max_by_arm.items():
        doc = {
            "status": "COMPLETE",
            "frozen_sha256": {"pass": True},
            "router_checksum": {"pass": True},
            "router_bias_checksum": {"pass": True},
            "checkpoints": [{
                "step": 243,
                "eval_nll": 5.17,
                "closed": 31,
                "max_slice": ms,
                "clusters_any_closed": 42,
                "cluster_mean_closure": 42 / 45,
                "cluster_rep_rate": 0.05,
                "compass_applied_steps": 183,
                "delta_bpb_by_slice": slices,
                "layerwise_hidden_drift": drift,
            }],
        }
        arms[name] = doc
        (out_dir / f"{name}.json").write_text(json.dumps(doc))

    sel = select_best_interior_arm(arms)
    assert sel["selected_best_int_source"] == "HCFA_IntL6_lam10_s1234"
    summary = {
        "study": "study53_dr2_interior_depth_hiddencfa",
        "status": "DONE",
        "hardware": "one cloud GPU",
        "arms": arms,
        **sel,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary))
    files = sorted(p for p in out_dir.iterdir() if p.name != "SHA256SUMS.txt")
    (out_dir / "SHA256SUMS.txt").write_text(
        "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in files)
    )
    verify(out_dir)

    # Confirm verify catches corrupted hardware string in arm JSON.
    bad_arm = copy.deepcopy(arms[BEST_INT_ARM_NAME])
    bad_arm["note"] = "NVIDIA H100"
    (out_dir / f"{BEST_INT_ARM_NAME}.json").write_text(json.dumps(bad_arm))
    (out_dir / "SHA256SUMS.txt").write_text(
        "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in files)
    )
    with pytest.raises(AssertionError, match="Hardware hygiene violation"):
        verify(out_dir)


def test_plans_match_prereg():
    names = [p.name for p in PLANS_PHASE1_53] + [BEST_INT_ARM_NAME]
    assert names == [
        "HCFA_FinalL8_lam10_s1234",
        "HCFA_IntL6_lam10_s1234",
        "HCFA_IntL5_lam10_s1234",
        "HCFA_MultiL6L8_lam10_s1234",
        "HCFA_FinalL8_lam10_s4242",
        "HCFA_BestInt_s4242",
    ]
    blocks = {p.name: p.target_blocks for p in PLANS_PHASE1_53}
    assert blocks == {
        "HCFA_FinalL8_lam10_s1234": (7,),
        "HCFA_IntL6_lam10_s1234": (5,),
        "HCFA_IntL5_lam10_s1234": (4,),
        "HCFA_MultiL6L8_lam10_s1234": (5, 7),
        "HCFA_FinalL8_lam10_s4242": (7,),
    }
    for p in PLANS_PHASE1_53:
        assert p.anchor_lambda == 10.0
        assert p.muon_lr == 0.0055
        assert p.shared_lr == 0.00055
        assert p.compass_start_step == 61
        assert p.replay_frac == 0.0


def test_make_arm53_class_and_runner_imports():
    import importlib
    import study_s53

    for mod_name in (
        "modal_s12",
        "modal_s16",
        "study_s18",
        "study_s26",
        "study_s29",
        "cfa_s36",
        "study_s36",
        "compass_s39",
        "study_s39",
    ):
        assert importlib.import_module(mod_name) is not None
    Arm53 = study_s53._make_arm53_class()
    assert issubclass(Arm53, object) and hasattr(Arm53, "before_clip") and hasattr(Arm53, "evaluate")
