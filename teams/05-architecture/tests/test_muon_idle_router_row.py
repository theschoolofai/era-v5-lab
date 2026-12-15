"""An expert that no token chose keeps its MoE router row still under Muon, with the main-run optimizer settings.

configs/config_v1.yaml keeps the router on Muon (TSAI, 23 Nov, #712), with the loss-free bias balancer and no aux loss,
and dry run 2's arm (configs/arms/dryrun2.yaml) leaves model.moe.gate_over_chosen and optim.mask_idle_rows off. When no
token chooses an expert, its router row's gradient is rounding noise (week2/optim.py:23-25: about 1e-8 of the largest
row), but Muon's unmasked path (week2/optim.py:144-147) still updates the row from the momentum it built while the
expert had tokens. Newton-Schulz normalises the whole router matrix, so the stale row takes a step of the same order as
a live row's. Team 5's arm A7x (configs/arms/router_balance/guard_row_mask_exact.yaml, #892) keeps such a row and its
momentum still; only the router-balance arms turn it on.

The test builds one MoE layer from the resolved model.moe settings of the arm under test (ARM) at a small width, and its
optimizer with build_optimizer from that arm's optim settings. ARM is dry run 2's arm until the main run has its own arm
in configs/arms/; then set ARM to it. Step 1 gives every expert tokens. Before step 2 the balancer bias of one expert is
set so low that no token chooses it. The test expects that expert's router row to move by at most 1% of the median live
row's step. Either fix passes: A7's or A7x's optimizer settings in the arm under test, or a Muon change that keeps such
a row still. The control runs the same steps with arm A7x's settings and expects the row to stay put.

The marked test's run and its setup checks (the arm has the bias balancer; the expert had tokens in step 1 and none in
step 2) are in setUpClass, so a broken setup is reported as an error, not as the expected failure.

Expected to fail on main 3d7c3f8f: the idle row moves 5.226e-03 in one Muon step, 1.00 times the median live row's step.
The control passes on main and is not marked. Remove @unittest.expectedFailure with the fix; until then a pass is an
unexpected success.

  cd teams/05-architecture/tests && python -m pytest test_muon_idle_router_row.py -q
"""

from pathlib import Path
import sys
import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

TEAM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TEAM / "harness"))
from week2.config import load_runtime  # noqa: E402
from week2.model import MoE  # noqa: E402
from week2.optim import IDLE_ROW_REL, build_optimizer  # noqa: E402

ARMS = TEAM / "configs" / "arms"
ARM = "dryrun2.yaml"  # the arm under test: dry run 2's until the main run has its own arm in configs/arms/
WIDTH, HIDDEN, TOKENS, IDLE = 64, 96, 256, 5
SHARE = 0.01


class Layer(nn.Module):
    """One MoE layer and a 1D gain, so build_optimizer has both Muon matrices and AdamW parameters."""

    def __init__(self, moe_settings):
        super().__init__()
        self.gain = nn.Parameter(torch.ones(WIDTH))
        self.moe = MoE({"n_embd": WIDTH, "moe": {**moe_settings, "ffn_hidden": HIDDEN}})

    def forward(self, x, valid):
        return self.moe(x * self.gain, valid)


def router_row_steps(arm):
    """Router-row gradient norms and step sizes: step 1 with every expert, step 2 with no token choosing IDLE."""
    config = load_runtime(ARMS / arm)
    torch.manual_seed(0)
    layer = Layer(dict(config["model"]["moe"]))
    optimizer = build_optimizer(layer, config["optim"])
    router = layer.moe.router.weight
    x, target = torch.randn(1, TOKENS, WIDTH), torch.randn(1, TOKENS, WIDTH)
    valid = torch.ones(1, TOKENS, dtype=torch.bool)
    steps = []
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        F.mse_loss(layer(x, valid), target).backward()
        before = router.detach().clone()
        grad = router.grad.norm(dim=1)
        optimizer.step()
        steps.append((grad, (router.detach() - before).norm(dim=1)))
        with torch.no_grad():
            layer.moe.router_bias[IDLE] = -1e4
    return config, steps


def setup_problems(config, steps):
    """What keeps the two steps from testing an idle router row; empty when the setup holds."""
    (grad1, _), (grad2, _) = steps
    problems = []
    if not (config["model"]["moe"].get("bias_gamma") or 0.0) > 0.0:
        problems.append("the arm has no bias balancer (model.moe.bias_gamma), so the bias cannot idle an expert")
    if not grad1[IDLE] > IDLE_ROW_REL * grad1.max():
        problems.append("expert IDLE had no tokens in step 1")
    if not grad2[IDLE] <= IDLE_ROW_REL * grad2.max():
        problems.append("a token chose expert IDLE in step 2")
    return problems


class MuonIdleRouterRowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config, cls.steps = router_row_steps(ARM)
        problems = setup_problems(cls.config, cls.steps)
        if problems:
            raise AssertionError(f"setup with {ARM}: " + "; ".join(problems))

    def test_control_arm_a7x_keeps_the_idle_router_row_still(self):
        config, steps = router_row_steps("router_balance/guard_row_mask_exact.yaml")
        self.assertEqual(setup_problems(config, steps), [])
        self.assertEqual(steps[1][1][IDLE].item(), 0.0)

    @unittest.expectedFailure
    def test_dry_run_2s_settings_keep_the_idle_router_row_still(self):
        moved = self.steps[1][1]
        live = torch.cat([moved[:IDLE], moved[IDLE + 1:]]).median()
        self.assertLessEqual(
            moved[IDLE].item(),
            SHARE * live.item(),
            f"with {ARM}'s settings, the router row of an expert no token chose moves {moved[IDLE].item():.3e} in "
            f"one Muon step, {moved[IDLE].item() / live.item():.2f} times the median live row's {live.item():.3e}",
        )


if __name__ == "__main__":
    unittest.main()
