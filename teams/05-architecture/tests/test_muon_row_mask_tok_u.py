"""Muon's idle-row mask leaves a KAS tok_u row with a real gradient free to update, in the main-run candidate arm.

Arm A7 (optim.mask_idle_rows: true) freezes, weights and momentum, every row whose gradient is at most 1e-6 of its
matrix's largest row (week2/optim.py:15-17, :20-35). build_optimizer passes no row list for it (week2/optim.py:306-307),
so the mask covers every Muon matrix, not only the routers its comment is about ("Rows matter only in the router",
week2/optim.py:95). One of those matrices is the KAS head's tok_u, one 64-wide row per vocabulary entry
(week2/kas_v2.py:118). The head scores the whole vocabulary, so a token the model gives a very low probability has a
real gradient on its row, proportional to that probability, far under the threshold. The arm with A7 in it,
configs/arms/router_balance/sample_window_bias_guard_mask.yaml, calls itself "the candidate for the main run" (29 Nov).
Arm A7x (guard_row_mask_exact.yaml, #892) masks only the routers (week2/optim.py:307).

The test builds the KAS head's correction term, logits = unigram + (h tok_c^T) tok_u^T, at a small size, and its
optimizer with build_optimizer from the arm's resolved optim settings. In step 1 token RARE is a target, so its tok_u
row builds momentum. Before step 2 its unigram logit is set to -30 and it is no longer a target, so its row's gradient
is real but under 1e-6 of the largest row. The test expects the row and its momentum to change in step 2. The control
runs the same steps with arm A7x's settings.

Expected to fail on main 3d7c3f8f: the row's gradient is 9.4e-16 of the largest row, and the row and its momentum move
0. The control passes on main and is not marked. Remove @unittest.expectedFailure with the fix; until then a pass is an
unexpected success.

  cd teams/05-architecture/tests && python -m pytest test_muon_row_mask_tok_u.py -q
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
from week2.optim import IDLE_ROW_REL, build_optimizer  # noqa: E402

ARMS = TEAM / "configs" / "arms" / "router_balance"
WIDTH, VOCAB, TOKENS, RARE = 64, 512, 256, 7


class Head(nn.Module):
    """The KAS head's learned correction and prior (week2/kas_v2.py:117-119, :146), without the byte scores."""

    def __init__(self):
        super().__init__()
        self.unigram = nn.Parameter(torch.zeros(VOCAB))
        self.tok_u = nn.Parameter(torch.randn(VOCAB, 64) * (0.02 * 64 ** -0.5))
        self.tok_c = nn.Parameter(torch.randn(64, WIDTH) * WIDTH ** -0.5)

    def forward(self, h):
        return self.unigram + (h @ self.tok_c.t()) @ self.tok_u.t()


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = Head()


def tok_u_rare_row(arm):
    """Per step: tok_u row gradient norms, and how far token RARE's row and its Muon momentum moved."""
    config = load_runtime(ARMS / arm)
    torch.manual_seed(0)
    model = Model()
    optimizer = build_optimizer(model, config["optim"])
    muon = dict(optimizer.named)["muon"]
    tok_u = model.head.tok_u
    h = torch.randn(TOKENS, WIDTH)
    targets = torch.randint(0, VOCAB, (TOKENS,))
    targets[:8] = RARE
    steps = []
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        F.cross_entropy(model.head(h), targets).backward()
        grad = tok_u.grad.norm(dim=1)
        row = tok_u.detach()[RARE].clone()
        buf = muon.state[tok_u]["buf"][RARE].clone() if "buf" in muon.state[tok_u] else torch.zeros(64)
        optimizer.step()
        steps.append((grad, (tok_u.detach()[RARE] - row).norm(), (muon.state[tok_u]["buf"][RARE] - buf).norm()))
        with torch.no_grad():
            model.head.unigram[RARE] = -30.0
        targets[targets == RARE] = RARE + 1
    return config, steps


class TokURowMaskTests(unittest.TestCase):
    def check_setup(self, steps):
        (grad1, _, _), (grad2, _, _) = steps
        self.assertGreater(grad1[RARE], IDLE_ROW_REL * grad1.max(), "token RARE was a target in step 1")
        self.assertGreater(grad2[RARE], 0.0, "token RARE's row has a real gradient in step 2")
        self.assertLessEqual(grad2[RARE], IDLE_ROW_REL * grad2.max(), "and it is under the A7 threshold")

    def test_control_arm_a7x_updates_the_tok_u_row(self):
        config, steps = tok_u_rare_row("guard_row_mask_exact.yaml")
        self.check_setup(steps)
        _, moved, momentum = steps[1]
        self.assertGreater(moved.item(), 0.0)
        self.assertGreater(momentum.item(), 0.0)

    @unittest.expectedFailure
    def test_the_main_run_candidate_updates_the_tok_u_row(self):
        config, steps = tok_u_rare_row("sample_window_bias_guard_mask.yaml")
        self.assertIs(config["optim"]["mask_idle_rows"], True)
        self.check_setup(steps)
        grad, moved, momentum = steps[1]
        self.assertGreater(
            moved.item() * momentum.item(),
            0.0,
            f"with arm A4b+A7's settings, a tok_u row whose gradient is real ({grad[RARE].item():.2e}, "
            f"{(grad[RARE] / grad.max()).item():.1e} of the largest row) is frozen: the row moved "
            f"{moved.item():.3e} and its momentum {momentum.item():.3e} in one Muon step",
        )


if __name__ == "__main__":
    unittest.main()
