"""The float64 spots of the RL loop on the Apple GPU (mps has no float64): the CPU and CUDA paths are unchanged, and an
mps tensor is computed on the CPU, so the objective's trust-region mask and the loop's statistics match the CPU's."""
import sys
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import grpo  # noqa: E402
import rollout  # noqa: E402
import train  # noqa: E402

MPS = torch.backends.mps.is_available()
needs_mps = pytest.mark.skipif(not MPS, reason="needs the Apple GPU")


def test_helpers_leave_cpu_tensors_alone():
    t = torch.randn(3, 4)
    assert grpo.f64(t).dtype == torch.float64 and grpo.f64(t).device == t.device
    assert grpo.home(t) is t and grpo.sum_dtype(t) == torch.float64
    assert torch.equal(grpo.f64(t), t.double())


def _inputs(seed=0, k=4, T=12):
    g = torch.Generator().manual_seed(seed)
    new_lp = -torch.rand(k, T, generator=g) * 3
    sampler_lp = new_lp + 1.0 * (torch.rand(k, T, generator=g) - 0.5)  # some tokens outside 1 +- 0.2
    cmask = (torch.rand(k, T, generator=g) > 0.2).float()
    adv = torch.tensor([1.0, -1.0, 0.5, -0.5])
    return new_lp, sampler_lp, adv, cmask


@needs_mps
def test_objective_terms_on_mps_match_the_cpu():
    want_num, want = grpo.objective_v1_terms(*_inputs())
    got_num, got = grpo.objective_v1_terms(*[t.to("mps") for t in _inputs()])
    assert abs(float(got_num) - float(want_num)) < 1e-5
    for key in want:
        assert int(got[key]) == int(want[key]), key  # the mask and every count agree exactly
    assert int(got["tokens"]) - int(got["inside"]) > 0  # the case exercises masked tokens


@needs_mps
def test_the_mask_entry_by_entry_and_nonfinite_inputs_on_mps():
    # the gradient of the numerator is -A * m on every real token, so it shows the mask entry by entry
    def grad(device):
        new_lp, sampler_lp, adv, cmask = [t.to(device) for t in _inputs()]
        new_lp = new_lp.clone().requires_grad_(True)
        num, _ = grpo.objective_v1_terms(new_lp, sampler_lp, adv, cmask)
        num.backward()
        return new_lp.grad.cpu()
    assert torch.equal(grad("mps"), grad("cpu")) and (grad("cpu") == 0).any()
    new_lp, sampler_lp, adv, cmask = _inputs()
    cmask[:, -1] = 0.0                      # a padding slot may hold anything
    new_lp[0, -1] = float("nan")
    sampler_lp[1, 0] = -800.0               # a real token whose ratio overflows to inf
    for device in ("cpu", "mps"):
        _, st = grpo.objective_v1_terms(*[t.to(device) for t in (new_lp, sampler_lp, adv, cmask)])
        assert int(st["nonfinite"]) == 1, device


@needs_mps
def test_soft_hard_terms_on_mps_match_the_cpu():
    g = torch.Generator().manual_seed(2)
    soft, hard = -torch.rand(3, 9, generator=g) * 2, -torch.rand(3, 9, generator=g) * 2
    cmask = (torch.rand(3, 9, generator=g) > 0.3).float()
    want = train.soft_hard_terms(soft, hard, cmask, 0.2)
    got = train.soft_hard_terms(soft.to("mps"), hard.to("mps"), cmask.to("mps"), 0.2)
    assert int(got["sh_outside"]) == int(want["sh_outside"]) and int(want["sh_outside"]) > 0
    for key in ("sh_k3_sum", "sh_abs_sum"):
        assert abs(float(got[key]) - float(want[key])) < 1e-5, key


@needs_mps
def test_advantages_and_length_stats_on_mps_match_the_cpu():
    rewards = torch.tensor([0.0, 1.0, 1.0, 0.0, 1.0])
    want = grpo.advantages(rewards, grpo.OBJECTIVE_V1)
    got = grpo.advantages(rewards.to("mps"), grpo.OBJECTIVE_V1)
    assert got.device.type == "mps" and torch.allclose(got.cpu(), want, atol=1e-7)
    g = torch.Generator().manual_seed(1)
    seq = torch.randint(0, 9, (6, 14), generator=g)  # 4 prompt tokens, then 10 completion tokens
    cmask = (torch.arange(10)[None, :] < torch.tensor([10, 4, 7, 10, 2, 9])[:, None]).float()
    want_stats = rollout.completion_length_stats([rollout.Rollout(seq, cmask)], 10, 3)
    got_stats = rollout.completion_length_stats([rollout.Rollout(seq.to("mps"), cmask.to("mps"))], 10, 3)
    assert got_stats == want_stats and want_stats["n"] == 6
