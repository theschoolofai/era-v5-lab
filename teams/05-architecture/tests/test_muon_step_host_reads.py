"""One Muon step reads the host a fixed number of times, not once per matrix (TSAI's speed rule).

TSAI's speed rule (14 Nov) returns code with avoidable host-device syncs. Muon.step checks every matrix with
p.grad.count_nonzero() == 0 inside an if (week2/optim.py:119), and with optim.skip_zero_grad on checks it again
(week2/optim.py:129, never true after line 119). On a GPU each check waits for the device and copies one number back,
so a step syncs once or twice per Muon matrix. Each MoE layer alone has 52 (16 experts with three matrices each, the
router, one shared expert with three), and dry run 2's T2 shape has 8 layers. Team 10 replaced the same per-matrix
checks with one batched read per device in its own copy (#1716, capstone/hybrid_optim.py); Team 5's optimizer has them.

The test counts host reads in one Muon step: aten._local_scalar_dense (the op behind .item() and a tensor in an if),
aten.equal (torch.equal returns a Python bool), and calls of Tensor.tolist, .numpy and .cpu, which run no aten op on a
CPU tensor but copy to the host on a GPU. It does not see .to("cpu") or a copy into a host buffer. It counts with dry
run 2's optimizer settings and with the A4b+A7 arm's (skip_zero_grad on), on one and on two of Team 5's MoE layers, and
expects the count not to grow with the number of matrices. The control counts each kind of read at one, and the MoE
forward, TSAI's no-sync path (#521), at zero, so the counter sees reads where they happen. The marked tests' counts and
their setup check (two layers have twice one layer's Muon matrices) are in setUpClass, so a broken setup is reported as
an error, not as the expected failure.

Expected to fail on main 3d7c3f8f: one Muon step reads the host once per matrix with dry run 2's settings (52 reads for
one layer, 104 for two) and twice per matrix with the A4b+A7 arm's (104, 208). The control passes on main and is not
marked. Remove @unittest.expectedFailure with the fix; until then a pass is an unexpected success.

  cd teams/05-architecture/tests && python -m pytest test_muon_step_host_reads.py -q
"""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

TEAM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TEAM / "harness"))
from week2.config import load_runtime  # noqa: E402
from week2.model import MoE  # noqa: E402
from week2.optim import build_optimizer  # noqa: E402

ARMS = TEAM / "configs" / "arms"
CANDIDATES = ("dryrun2.yaml", "router_balance/sample_window_bias_guard_mask.yaml")
WIDTH, HIDDEN, TOKENS = 64, 96, 64


class HostReads(TorchDispatchMode):
    """Counts host reads: aten._local_scalar_dense (every .item(), float(t), int(t) and tensor in an if), aten.equal,
    and calls of Tensor.tolist, .numpy and .cpu, which run no aten op on a CPU tensor."""

    READ_OPS = (torch.ops.aten._local_scalar_dense.default, torch.ops.aten.equal.default)
    HOST_COPIES = ("tolist", "numpy", "cpu")

    def __init__(self):
        super().__init__()
        self.count = 0
        self.patches = []

    def counted(self, method):
        def call(tensor, *args, **kwargs):
            self.count += 1
            return method(tensor, *args, **kwargs)
        return call

    def __enter__(self):
        for name in self.HOST_COPIES:
            self.patches.append(patch.object(torch.Tensor, name, self.counted(getattr(torch.Tensor, name))))
            self.patches[-1].start()
        return super().__enter__()

    def __exit__(self, *exc):
        try:
            return super().__exit__(*exc)
        finally:
            while self.patches:
                self.patches.pop().stop()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func in self.READ_OPS:
            self.count += 1
        return func(*args, **(kwargs or {}))


class Layer(nn.Module):
    def __init__(self, moe_settings):
        super().__init__()
        self.gain = nn.Parameter(torch.ones(WIDTH))
        self.moe = MoE({"n_embd": WIDTH, "moe": {**moe_settings, "ffn_hidden": HIDDEN}})


class Stack(nn.Module):
    """Team 5's MoE layers, each behind a 1D gain, so build_optimizer has Muon matrices and AdamW parameters."""

    def __init__(self, moe_settings, layers):
        super().__init__()
        self.layers = nn.ModuleList(Layer(moe_settings) for _ in range(layers))

    def forward(self, x, valid):
        for layer in self.layers:
            x = x + layer.moe(x * layer.gain, valid)
        return x


def batch():
    x, target = torch.randn(1, TOKENS, WIDTH), torch.randn(1, TOKENS, WIDTH)
    return x, target, torch.ones(1, TOKENS, dtype=torch.bool)


def muon_step_reads(arm, layers):
    """Host reads in one Muon step, and the number of Muon matrices with a gradient."""
    config = load_runtime(ARMS / arm)
    torch.manual_seed(0)
    model = Stack(dict(config["model"]["moe"]), layers)
    optimizer = build_optimizer(model, config["optim"])
    muon = dict(optimizer.named)["muon"]
    x, target, valid = batch()
    F.mse_loss(model(x, valid), target).backward()
    matrices = sum(p.grad is not None for g in muon.param_groups for p in g["params"])
    with HostReads() as reads:
        muon.step()
    return reads.count, matrices


class MuonStepHostReadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reads = {}
        for arm in CANDIDATES:
            (one, m1), (two, m2) = muon_step_reads(arm, 1), muon_step_reads(arm, 2)
            if not m1 or m2 != 2 * m1:
                raise AssertionError(
                    f"setup with {arm}: two MoE layers should have twice one layer's Muon matrices; {m1} and {m2}"
                )
            cls.reads[arm] = (one, m1, two, m2)

    def test_control_the_counter_sees_reads_and_the_moe_forward_makes_none(self):
        reads_of = {
            ".item()": lambda: torch.ones(1).item(),
            "a tensor in an if": lambda: bool(torch.ones(1)),
            "torch.equal": lambda: torch.equal(torch.ones(2), torch.ones(2)),
            ".tolist()": lambda: torch.ones(2).tolist(),
            ".numpy()": lambda: torch.ones(2).numpy(),
            ".cpu()": lambda: torch.ones(2).cpu(),
        }
        for name, read in reads_of.items():
            with HostReads() as reads:
                read()
            self.assertEqual(reads.count, 1, f"{name} should count as one host read")
        config = load_runtime(ARMS / "dryrun2.yaml")
        torch.manual_seed(0)
        model = Stack(dict(config["model"]["moe"]), 1).train()
        x, _, valid = batch()
        with HostReads() as reads:
            model(x, valid)
        self.assertEqual(reads.count, 0)

    def check_fixed_reads(self, arm):
        one, m1, two, m2 = self.reads[arm]
        self.assertEqual(
            two,
            one,
            f"with {arm}'s optimizer settings one Muon step reads the host {one} times for one MoE layer "
            f"({m1} matrices) and {two} times for two ({m2} matrices); dry run 2's T2 shape has 8 layers",
        )

    @unittest.expectedFailure
    def test_dry_run_2s_muon_step_reads_the_host_a_fixed_number_of_times(self):
        self.check_fixed_reads(CANDIDATES[0])

    @unittest.expectedFailure
    def test_the_main_run_candidates_muon_step_reads_the_host_a_fixed_number_of_times(self):
        self.check_fixed_reads(CANDIDATES[1])


if __name__ == "__main__":
    unittest.main()
