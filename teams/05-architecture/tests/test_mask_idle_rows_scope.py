"""#1903: optim.mask_idle_rows_scope says which Muon matrices arm A7's idle-row mask acts on.

all, or no setting: every Muon matrix, as A7 does today. routers: the MoE routers only, with the same 1e-6 threshold.
The tests build a small model with a router and a KAS-style tok_u matrix, one row per token.
"""
from pathlib import Path
import sys
import unittest

import torch

TEAM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TEAM / "harness"))
from week2.config import load_runtime, validate  # noqa: E402
from week2.optim import build_optimizer  # noqa: E402

ARMS = TEAM / "configs/arms/router_balance"
OPT = {"name": "muon", "lr": 1e-3, "betas": [0.9, 0.95], "eps": 1e-8, "weight_decay": 0.0, "muon_lr": 0.02,
       "skip_zero_grad": True, "mask_idle_rows": True}
IDLE = 3            # the row whose gradient is far under the threshold


def net():
    torch.manual_seed(0)
    m = torch.nn.Module()
    block, block.moe = torch.nn.Module(), torch.nn.Module()
    block.moe.router = torch.nn.Linear(16, 8, bias=False)
    m.blocks = torch.nn.ModuleList([block])
    m.head = torch.nn.Module()
    m.head.tok_u = torch.nn.Parameter(torch.randn(32, 8))
    m.gain = torch.nn.Parameter(torch.ones(4))             # AdamW's 1D group
    return m


def two_steps(scope, mask=True):
    """Two steps, the second with a tiny gradient on one row of each matrix. Returns the model, its Muon optimizer, and
    whether that row of the router and of tok_u moved in the second step."""
    m = net()
    o = {**OPT, "mask_idle_rows": mask, **({} if scope is None else {"mask_idle_rows_scope": scope})}
    muon = dict(build_optimizer(m, o).named)["muon"]
    router, tok_u = m.blocks[0].moe.router.weight, m.head.tok_u
    g = torch.Generator().manual_seed(1)
    for step in range(2):
        for p in (router, tok_u):
            p.grad = torch.randn(p.shape, generator=g)
            if step:
                p.grad[IDLE] *= 1e-9
        before = [p.detach().clone() for p in (router, tok_u)]
        muon.step()
    moved = [not torch.equal(p[IDLE], b[IDLE]) for p, b in zip((router, tok_u), before)]
    return m, muon, moved


class ScopeTests(unittest.TestCase):
    def test_default_and_all_freeze_the_row_of_every_matrix(self):
        (a, muon_a, moved_a), (b, muon_b, moved_b) = two_steps(None), two_steps("all")
        self.assertEqual((moved_a, moved_b), ([False, False], [False, False]))
        self.assertIsNone(muon_a._row_mask_ids)
        self.assertIsNone(muon_b._row_mask_ids)
        for p, q in zip(a.parameters(), b.parameters()):
            self.assertTrue(torch.equal(p, q))

    def test_routers_freezes_only_the_router_row(self):
        m, muon, moved = two_steps("routers")
        self.assertEqual(moved, [False, True])
        self.assertEqual(muon._row_mask_ids, {id(m.blocks[0].moe.router.weight)})

    def test_routers_gives_the_router_a7s_update_and_tok_u_the_plain_one(self):
        m, muon, _ = two_steps("routers")
        a7, muon_a7, _ = two_steps(None)
        plain, muon_plain, _ = two_steps(None, mask=False)
        for (p, opt), (q, ref) in (
            ((m.blocks[0].moe.router.weight, muon), (a7.blocks[0].moe.router.weight, muon_a7)),
            ((m.head.tok_u, muon), (plain.head.tok_u, muon_plain)),
        ):
            self.assertTrue(torch.equal(p, q))
            self.assertTrue(torch.equal(opt.state[p]["buf"], ref.state[q]["buf"]))


class ConfigTests(unittest.TestCase):
    def arm(self, name="sample_window_bias_guard_mask", **optim):
        c = load_runtime(ARMS / f"{name}.yaml")
        c["optim"].update(optim)
        return [e for e in validate(c) if "mask_idle_rows_scope" in e]

    def test_values_and_combinations(self):
        self.assertEqual(self.arm(), [])
        for scope in ("all", "routers"):
            self.assertEqual(self.arm(mask_idle_rows_scope=scope), [])
        for bad in ("router", True, ["routers"]):
            self.assertIn("must be all or routers", self.arm(mask_idle_rows_scope=bad)[0])
        self.assertIn("would be ignored", self.arm(mask_idle_rows_scope="routers", mask_idle_rows=False)[0])
        exact = "sample_window_bias_guard_mask_exact"
        self.assertIn("would be ignored", self.arm(exact, mask_idle_rows_scope="all")[0])
        self.assertIn("router on Muon", self.arm(mask_idle_rows_scope="routers", router_adamw_ablation=True)[0])

    def test_no_existing_arm_sets_it(self):
        arms = {p.stem: load_runtime(p)["optim"] for p in ARMS.glob("*.yaml")}
        with_it = [name for name, o in arms.items() if "mask_idle_rows_scope" in o]
        self.assertEqual(with_it, ["sample_window_bias_guard_mask_routers"])

    def test_the_new_arm_is_a4b_a7_with_one_setting_changed(self):
        new, a7 = (load_runtime(ARMS / f"sample_window_bias_guard_mask{s}.yaml") for s in ("_routers", ""))
        self.assertEqual(validate(new), [])
        self.assertEqual(new["optim"].pop("mask_idle_rows_scope"), "routers")
        for part in ("model", "optim", "run"):
            self.assertEqual(new[part], a7[part], part)


if __name__ == "__main__":
    unittest.main()
