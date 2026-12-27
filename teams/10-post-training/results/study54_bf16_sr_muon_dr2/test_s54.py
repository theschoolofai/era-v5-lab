"""Numerical and integration checks for Study 54 Phase A."""
from __future__ import annotations

import copy
from pathlib import Path
import subprocess
import sys

import pytest
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from bf16_sr_muon import BF16SRMuon, MODES, prepare_muon_weights, to_bf16_stochastic
from study_s54 import Journal, plan_for, smoke
from verify_s54 import ARMS, check_manifest

REPO = HERE.parents[3]


@pytest.fixture(scope="module")
def native():
    sys.path.insert(0, str(REPO / "teams/10-post-training/capstone"))
    import hybrid_optim
    torch.set_num_threads(1)
    return hybrid_optim


def test_stochastic_means_and_reproducibility():
    source = torch.tensor([1.001953125, -1.001953125, 0.1771240234375, -0.1771240234375])
    values = source.expand(262144, -1)
    first = to_bf16_stochastic(values, torch.Generator().manual_seed(54))
    second = to_bf16_stochastic(values, torch.Generator().manual_seed(54))
    assert torch.equal(first, second)
    assert torch.equal(first.float().sign(), values.sign())
    err = (first.float().mean(dim=0) - source).abs()
    assert torch.all(err < torch.tensor([2e-5, 2e-5, 4e-6, 4e-6]))


def test_exact_signed_zero_subnormals_nan_and_infinity():
    words = torch.arange(-32768, 32768, dtype=torch.int32).to(torch.int16)
    bf16 = words.view(torch.bfloat16)
    finite = torch.isfinite(bf16)
    result = to_bf16_stochastic(bf16[finite].float(), torch.Generator().manual_seed(81))
    assert torch.equal(result.view(torch.int16), words[finite])
    infinity = torch.tensor([float("inf"), -float("inf")])
    assert torch.equal(to_bf16_stochastic(infinity).float(), infinity)
    low_payload = torch.tensor([0x7f800001, -0x007fffff, 0x7fc00000], dtype=torch.int32)
    nan_result = to_bf16_stochastic(low_payload.view(torch.float32))
    assert torch.isnan(nan_result).all()
    assert torch.equal(nan_result.view(torch.int16) < 0, low_payload < 0)
    with pytest.raises(TypeError, match="FP32"):
        to_bf16_stochastic(bf16)


def make_param(initial, mode):
    return torch.nn.Parameter(initial.to(MODES[mode]).clone())


def test_low_lr_survival_and_20_step_direction(native):
    rng = torch.Generator().manual_seed(5432)
    initial = torch.rand((256, 256), generator=rng).mul_(0.75).add_(0.005).bfloat16().float()
    target = torch.randn(initial.shape, generator=rng)
    grads = [target + 0.05 * torch.randn(initial.shape, generator=rng) for _ in range(20)]
    actual, stats = {}, {}
    for mode in MODES:
        p = make_param(initial, mode)
        opt = BF16SRMuon.build(native, [p], lr=2e-4, weight_decay=0.1,
                               rounding_mode=mode, arm_seed=1234, compass_start_step=61,
                               diagnostic_steps=range(1, 21))
        for grad in grads:
            p.grad = grad.to(p.dtype)
            opt.step()
        stats[mode] = opt.telemetry()
        actual[mode] = p.detach().float().sub(initial).flatten()
        assert p.dtype == opt.state[p]["buf"].dtype == MODES[mode]
        assert set(opt.state[p]) == {"buf"}
    def cosine(candidate):
        return torch.nn.functional.cosine_similarity(actual[candidate], actual["fp32_master"], dim=0).item()
    sr, rtn = [stats[mode]["mean_delta_survival_ratio"] for mode in ("bf16_sr", "bf16_rtn")]
    print(f"CPU low LR survival SR={sr:.6f} RTN={rtn:.6f}, 20-step cosine SR={cosine('bf16_sr'):.6f} RTN={cosine('bf16_rtn'):.6f}")
    assert 0.90 <= sr <= 1.10 and 0 < rtn < 0.30
    assert cosine("bf16_sr") > 1.3 * cosine("bf16_rtn")


@pytest.mark.parametrize("mode", ["fp32_master", "bf16_rtn"])
def test_pinned_writeback_parity(native, mode):
    from compass_s39 import make_compass_muon_cls
    from muonh_s26 import make_study26_muon

    rng = torch.Generator().manual_seed(16)
    names = ("blocks.5.moe.experts.0.up.weight", "blocks.5.moe.experts.1.up.weight",
             "blocks.5.moe.experts.2.gate.weight", "blocks.5.moe.shared.0.up.weight")
    initial = [torch.rand((31, 17), generator=rng) for _ in names]
    p = [make_param(data, mode) for data in initial]
    q = [make_param(data, mode) for data in initial]
    options = {"lr": 2e-4, "weight_decay": 0.1}
    native_opt = make_compass_muon_cls(make_study26_muon(native))(
        q, param_names=dict(zip(map(id, q), names)), compass_start_step=2, **options)
    study_opt = BF16SRMuon.build(
        native, p, param_names=dict(zip(map(id, p), names)), compass_start_step=2,
        rounding_mode=mode, arm_seed=16, diagnostic_steps=(1, 2, 4), **options)
    for step in range(1, 6):
        for index, (a, b) in enumerate(zip(p, q)):
            grad = torch.randn(a.shape, generator=rng) if (step + index) % 5 else torch.zeros_like(a)
            a.grad = grad.to(a.dtype)
            b.grad = a.grad.clone()
        study_opt.step()
        native_opt.step()
        assert all(torch.equal(a, b) for a, b in zip(p, q))
        assert all(torch.equal(study_opt.state[a]["buf"], native_opt.state[b]["buf"]) for a, b in zip(p, q))
    assert study_opt.compass_applied_steps == native_opt.compass_applied_steps == 4


def test_sr_optimizer_resume(native):
    rng = torch.Generator().manual_seed(2)
    p = make_param(torch.randn((117, 71), generator=rng), "bf16_sr")
    def build(p):
        return BF16SRMuon.build(native, [p], lr=2e-4, rounding_mode="bf16_sr",
                                arm_seed=4242, compass_start_step=2, diagnostic_steps=(1, 2, 3))
    opt = build(p)
    p.grad = torch.randn(p.shape, generator=rng).bfloat16()
    opt.step()
    opt.training_metrics = {"anchor_steps": 1}
    state = copy.deepcopy(opt.state_dict())
    q = make_param(p.detach(), "bf16_sr")
    resumed = build(q)
    resumed.load_state_dict(state)
    assert resumed.training_metrics == {"anchor_steps": 1}
    for _ in range(2):
        p.grad = torch.randn(p.shape, generator=rng).bfloat16()
        q.grad = p.grad.clone()
        opt.step()
        resumed.step()
    assert torch.equal(p, q)
    assert torch.equal(opt.state[p]["buf"], resumed.state[q]["buf"])
    for a, b in zip(opt.diagnostics(), resumed.diagnostics()):
        assert {k: v for k, v in a.items() if k != "optim_step_ms"} == {
            k: v for k, v in b.items() if k != "optim_step_ms"}


def test_bfloat16_storage_preserves_eval_math_and_unselected_weights():
    model = torch.nn.Linear(16, 8)
    expected_bias = model.bias.detach().clone()
    prepare_muon_weights(model, [model.weight], "bf16_sr")
    x = torch.randn(3, 16)
    assert torch.equal(model(x), torch.nn.functional.linear(x, model.weight.float(), expected_bias))
    assert model.bias.dtype == torch.float32 and torch.equal(model.bias, expected_bias)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert model(x).dtype == torch.bfloat16


def test_arm_matrix():
    assert len(ARMS) == 9
    for name, (seed, lr, mode) in tuple(ARMS.items())[1:]:
        plan = plan_for(name)
        assert (plan.seed, plan.muon_lr, plan.rounding_mode) == (seed, lr, mode)
        assert plan.shared_lr == lr / 10
        assert (plan.steps, plan.compass_start_step, plan.target_blocks, plan.anchor_lambda) == (243, 61, (5, 7), 10.0)


def test_manifest_rejects_tampering(tmp_path):
    journal = Journal(tmp_path, "CPU", "0" * 64, {})
    journal.save(status="STOPPED")
    assert check_manifest(tmp_path) == {"run.json"}
    with (tmp_path / "run.json").open("a") as out:
        out.write(" ")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        check_manifest(tmp_path)


def test_cli_smoke():
    result = subprocess.run(
        [sys.executable, str(HERE / "study_s54.py"), "--repo", str(REPO), "--smoke"],
        capture_output=True, text=True, check=True,
    )
    assert "STUDY54_SMOKE_PASS" in result.stdout
