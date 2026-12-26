"""Standalone offline CPU verification & unit tests for Study 64."""

from __future__ import annotations

import json
import math
import shutil
import sys
import time
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import OlmoeConfig, OlmoeForCausalLM

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import data_s64 as data
import rlsd_s64 as rlsd
import study_s64 as study
from verify_s64 import verify


@pytest.fixture(scope="module", autouse=True)
def single_thread() -> None:
    torch.set_num_threads(1)


def _tiny_olmoe() -> OlmoeForCausalLM:
    torch.manual_seed(64)
    cfg = OlmoeConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        num_experts=4,
        num_experts_per_tok=2,
        max_position_embeddings=256,
        eos_token_id=1,
        pad_token_id=0,
    )
    model = OlmoeForCausalLM(cfg).bfloat16()
    study.configure_olmoe_model(model)
    return model


class _StubTokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def batch_decode(self, rows, skip_special_tokens=True):
        return [r"\boxed{" + str((int(r[0]) if len(r) else 0) % 2) + "}" for r in rows]


def test_committed_receipts_verify_and_mechanism_partition() -> None:
    out_dir = HERE / "out"
    res = verify(out_dir)
    assert res["status"] == "complete"
    assert res["promote"] is False
    assert abs(res["contrasts"]["S-U"]["mean"] - 9.049479166666666) < 1e-9
    assert abs(res["contrasts"]["S-G"]["mean"] - 0.26041666666666663) < 1e-9
    assert abs(res["contrasts"]["S-D"]["mean"] - 2.5390625) < 1e-9
    assert abs(res["contrasts"]["S-P"]["mean"] - (-2.4739583333333335)) < 1e-9

    # Verify exact paired mechanism decomposition across all 1,536 draws.
    evals = json.loads((out_dir / "results.json").read_text())["evals"]

    def decompose(a: str, b: str) -> tuple[int, int, int, int]:
        both_fmt = fmt_diff = one_cap = total = 0
        for seed in (6411, 6412):
            ea, eb = evals[f"{a}{seed}"], evals[f"{b}{seed}"]
            ha, hb = np.asarray(ea["hits"]), np.asarray(eb["hits"])
            fa, fb = np.asarray(ea["formatted"]), np.asarray(eb["formatted"])
            ca, cb = np.asarray(ea["capped"]), np.asarray(eb["capped"])
            diff = ha - hb
            total += int(diff.sum())
            both_fmt += int(diff[(fa == 1) & (fb == 1)].sum())
            fmt_diff += int(diff[(ca == 0) & (cb == 0) & (fa != fb)].sum())
            one_cap += int(diff[ca != cb].sum())
        return both_fmt, fmt_diff, one_cap, total

    assert decompose("P", "G") == (4, -2, 40, 42)
    assert decompose("P", "S") == (-12, 39, 11, 38)
    assert decompose("S", "G") == (4, -21, 21, 4)
    assert decompose("D", "G") == (4, -6, -33, -35)


def test_verifier_rejects_tampered_receipt(tmp_path: Path) -> None:
    copy_dir = tmp_path / "out"
    shutil.copytree(HERE / "out", copy_dir)
    p = copy_dir / "run_summary.json"
    p.write_text(p.read_text().replace('"complete"', '"inconclusive"'))
    with pytest.raises(ValueError):
        verify(copy_dir)


@pytest.mark.parametrize(
    ("text", "gold", "eos", "expected"),
    [
        (r"Steps.\n\boxed{42}", 42, True, (1, 1, 1)),
        (r"Steps.\n\boxed{1,234}.", 1234, True, (1, 1, 1)),
        (r"Steps.\n\boxed{42}$", 42, True, (1, 1, 1)),
        (r"Steps.\n\boxed{42}", 42, False, (0, 0, 1)),
        (r"\boxed{1}\n\boxed{42}", 42, True, (0, 0, 1)),
        (r"#### 42\n\boxed{42}", 42, True, (0, 0, 1)),
        (r"Answer is 42.5", 42, True, (0, 0, 0)),
        (r"Answer is 42", 42, True, (0, 0, 1)),
    ],
)
def test_strict_and_last_int_scoring(
    text: str, gold: int, eos: bool, expected: tuple[int, int, int]
) -> None:
    assert data.score(text, gold, eos) == expected


@pytest.mark.parametrize(
    ("literal", "expected"),
    [
        ("7x + 1,000 = 1007", {Decimal("7"), Decimal("1000"), Decimal("1007")}),
        ("x_7 = 0.5", {Decimal("7"), Decimal("0.5")}),
    ],
)
def test_numeric_exclusion_tokens(literal: str, expected: set[Decimal]) -> None:
    assert data.numeric_tokens(literal) >= expected


def test_rlsd_multiplier_invariants_and_p_shift() -> None:
    torch.manual_seed(6401)
    mask = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 0, 0]], dtype=torch.bool)
    adv = torch.tensor([1.0, -1.0], dtype=torch.float32)
    delta = 0.3 * torch.randn(2, 5)

    q_s = rlsd.compute_rlsd_multipliers(delta, mask, adv, step=1, arm="S", seed=6411)
    q_p = rlsd.compute_rlsd_multipliers(delta, mask, adv, step=1, arm="P", seed=6411)
    q_g = rlsd.compute_rlsd_multipliers(delta, mask, adv, step=1, arm="G", seed=6411)

    assert torch.allclose(q_g[mask], torch.ones_like(q_g[mask]))
    for i in range(2):
        n = int(mask[i].sum().item())
        assert abs(float(q_s[i, :n].mean().item()) - 1.0) < 1e-6
        assert abs(float(q_p[i, :n].mean().item()) - 1.0) < 1e-6
        assert torch.allclose(q_s[i, :n].sort().values, q_p[i, :n].sort().values, atol=1e-6)
        assert not torch.equal(q_s[i, :n], q_p[i, :n])
        assert torch.all(q_s[i, n:] == 0.0)
        assert torch.all(q_p[i, n:] == 0.0)


def test_independent_scalar_philox_sr_parity() -> None:
    def scalar_philox_u16(k0: int, k1: int, step: int, flat_idx: int) -> int:
        c0, c1 = step & 0xFFFFFFFF, (step >> 32) & 0xFFFFFFFF
        c2, c3 = flat_idx & 0xFFFFFFFF, (flat_idx >> 32) & 0xFFFFFFFF
        rk0, rk1 = k0 & 0xFFFFFFFF, k1 & 0xFFFFFFFF
        for _ in range(10):
            p0 = c0 * 0xD2511F53
            p1 = c2 * 0xCD9E8D57
            hi0, lo0 = (p0 >> 32) & 0xFFFFFFFF, p0 & 0xFFFFFFFF
            hi1, lo1 = (p1 >> 32) & 0xFFFFFFFF, p1 & 0xFFFFFFFF
            c0 = (hi1 ^ c1 ^ rk0) & 0xFFFFFFFF
            c1 = lo1
            c2 = (hi0 ^ c3 ^ rk1) & 0xFFFFFFFF
            c3 = lo0
            rk0 = (rk0 + 0x9E3779B9) & 0xFFFFFFFF
            rk1 = (rk1 + 0xBB67AE85) & 0xFFFFFFFF
        return (c0 >> 16) & 0xFFFF

    k0, k1 = rlsd.philox_key_u32(6411, 7)
    got_u16 = rlsd.philox4x32_10_batched_u16(
        torch.tensor([k0], dtype=torch.int64),
        torch.tensor([k1], dtype=torch.int64),
        step=13,
        n_elems=64,
    )[0]
    expected_u16 = torch.tensor(
        [scalar_philox_u16(k0, k1, 13, i) for i in range(64)], dtype=torch.int32
    )
    assert torch.equal(got_u16, expected_u16)

    torch.manual_seed(6402)
    v = torch.randn(64, dtype=torch.float32)
    got_bf16 = rlsd.sr_bf16_from_u16(v, got_u16)
    bits = v.view(torch.int32)
    exp_bf16 = (((bits >> 16) + (expected_u16 < (bits & 0xFFFF)).to(torch.int32)) << 16).view(
        torch.float32
    ).to(torch.bfloat16)
    assert torch.equal(got_bf16.view(torch.uint16), exp_bf16.view(torch.uint16))


def test_fp32_head_cache_parity_and_tiny_olmoe_arms() -> None:
    model = _tiny_olmoe()
    x = torch.randn(2, 4, 16, dtype=torch.bfloat16)
    ref_logits = torch.nn.functional.linear(x.float(), model.lm_head.weight.detach().float())
    got_logits = model.lm_head(x)
    assert torch.equal(ref_logits, got_logits)

    tok = _StubTokenizer()
    items = [
        data.Item(str(i), i % 2, (3, i % 8 + 4), (3, 4, 5, 6), (3, 7, 8, 6))
        for i in range(8)
    ]
    wd = study.Watchdog(time.time(), time.time() + 1000.0, 3.66, 0)
    rec = study.evaluate(model, tok, items, "pilot", wd, max_tokens=4)
    assert np.shape(rec["hits"]) == (8, 8)

    opt = rlsd.StrictMuonOnlyBF16SR(model, seed=6411)
    assert len(opt.entries) == 16  # 1 layer x (4 attn + 4 experts x 3)
    frozen_before = opt.frozen_sha256()
    for p in model.parameters():
        if p.requires_grad:
            p.grad = torch.randn_like(p) * 0.01
    opt.step()
    assert opt.frozen_sha256() == frozen_before


def test_fp32_head_gradient_coverage_parity() -> None:
    """Lab Rule 6: verify identical non-zero gradient lists with FP32Head cache OFF vs ON."""
    def run_pass(use_cached: bool) -> tuple[list[str], dict[str, torch.Tensor]]:
        model = _tiny_olmoe()
        opt = rlsd.StrictMuonOnlyBF16SR(model, seed=6411)
        assert opt.entries
        g = torch.Generator().manual_seed(6405)
        input_ids = torch.randint(2, 30, (2, 6), generator=g)
        labels = torch.randint(2, 30, (2, 6), generator=g)
        out = model.model(input_ids=input_ids, use_cache=False)
        hidden = out.last_hidden_state
        if use_cached:
            lp = study.token_logprobs(model.lm_head, hidden, labels)
        else:
            def uncached_head(h: torch.Tensor) -> torch.Tensor:
                return torch.nn.functional.linear(h.float(), model.lm_head.weight.float())
            lp = study.token_logprobs(uncached_head, hidden, labels)
        (-lp.mean()).backward()
        assert model.lm_head.weight.grad is None
        nonzero = sorted(
            name
            for name, p in model.named_parameters()
            if p.grad is not None and float(p.grad.abs().sum().item()) > 0.0
        )
        grads = {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None}
        return nonzero, grads

    off_names, off_grads = run_pass(use_cached=False)
    on_names, on_grads = run_pass(use_cached=True)
    assert off_names == on_names and len(on_names) == 6
    for name in on_names:
        assert torch.equal(off_grads[name], on_grads[name])
